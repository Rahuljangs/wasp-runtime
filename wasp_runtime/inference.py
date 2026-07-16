"""WASP Inference Layer: runs forward pass through converted WASP FFN.

Takes the decomposed parameters (shared soma + expert signatures + router keys)
and performs the actual WASP computation: route -> gate -> modulate -> aggregate.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WASPInferenceFFN(nn.Module):
    """Drop-in replacement for a dense FFN using WASP parameters."""

    def __init__(self, wasp_params, top_k: int = 8, epsilon: float = 0.15):
        super().__init__()
        self.rank = wasp_params.W_down.shape[1]
        self.top_k = top_k
        self.epsilon = epsilon
        self.grid_cols = wasp_params.router_keys_row.shape[0]

        self.W_down = nn.Parameter(wasp_params.W_down, requires_grad=False)
        self.W_up = nn.Parameter(wasp_params.W_up, requires_grad=False)
        self.D = nn.Parameter(wasp_params.D, requires_grad=False)
        self.U = nn.Parameter(wasp_params.U, requires_grad=False)
        self.C_row = nn.Parameter(wasp_params.router_keys_row, requires_grad=False)
        self.C_col = nn.Parameter(wasp_params.router_keys_col, requires_grad=False)
        self.W_route_row = nn.Parameter(wasp_params.W_route_row, requires_grad=False)
        self.W_route_col = nn.Parameter(wasp_params.W_route_col, requires_grad=False)

        self.bias = None
        if wasp_params.bias is not None:
            self.bias = nn.Parameter(wasp_params.bias, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, d_model] or [B, T, d_model]
        Returns:
            output: same shape as x
        """
        orig_shape = x.shape
        if x.dim() == 3:
            B, T, D = x.shape
            x = x.reshape(B * T, D)
        else:
            B_flat = x.shape[0]

        # --- Product Key Routing ---
        q_row = x @ self.W_route_row  # [N, d_key]
        q_col = x @ self.W_route_col  # [N, d_key]

        s_row = q_row @ self.C_row.t()  # [N, grid]
        s_col = q_col @ self.C_col.t()  # [N, grid]

        k = self.top_k
        top_row_s, top_row_i = torch.topk(s_row, k, dim=-1)
        top_col_s, top_col_i = torch.topk(s_col, k, dim=-1)

        scores = (top_row_s.unsqueeze(-1) + top_col_s.unsqueeze(-2)).reshape(x.size(0), k * k)
        indices = (top_row_i.unsqueeze(-1) * self.grid_cols + top_col_i.unsqueeze(-2)).reshape(x.size(0), k * k)

        # --- Epsilon%-max Gating ---
        s_max = scores.max(dim=-1, keepdim=True).values
        threshold = (1.0 - self.epsilon) * s_max
        mask = torch.sigmoid((scores - threshold) / 0.1)
        raw_weights = F.softmax(scores, dim=-1)
        gate = mask * raw_weights
        gate = gate / (gate.sum(dim=-1, keepdim=True) + 1e-8)

        # --- Anucleate Expert Synthesis ---
        h = x @ self.W_down  # [N, rank]

        d = self.D[indices]   # [N, k*k, rank]
        u = self.U[indices]   # [N, k*k, rank]

        h_mod = F.gelu(h.unsqueeze(1) * d)  # [N, k*k, rank]
        h_gated = gate.unsqueeze(-1) * h_mod * u  # [N, k*k, rank]
        h_agg = h_gated.sum(dim=1)  # [N, rank]

        output = h_agg @ self.W_up  # [N, d_model]

        if self.bias is not None:
            output = output + self.bias

        if len(orig_shape) == 3:
            output = output.reshape(orig_shape)
        return output


class WASPConvertedGPT2(nn.Module):
    """GPT-2 with FFN layers replaced by WASP inference layers."""

    def __init__(self, original_model, wasp_layers, device):
        super().__init__()
        self.device = device
        self.model = original_model.to(device)

        # Replace each FFN with WASP version
        self.wasp_ffns = nn.ModuleList()
        for wl in wasp_layers:
            # Move all params to device
            wl.W_down = wl.W_down.to(device)
            wl.W_up = wl.W_up.to(device)
            wl.D = wl.D.to(device)
            wl.U = wl.U.to(device)
            wl.router_keys_row = wl.router_keys_row.to(device)
            wl.router_keys_col = wl.router_keys_col.to(device)
            wl.W_route_row = wl.W_route_row.to(device)
            wl.W_route_col = wl.W_route_col.to(device)
            if wl.bias is not None:
                wl.bias = wl.bias.to(device)

            ffn = WASPInferenceFFN(wl).to(device)
            self.wasp_ffns.append(ffn)

        # Hook: intercept MLP forward calls and redirect to WASP
        self._hooks = []
        for i, ffn in enumerate(self.wasp_ffns):
            block = self.model.transformer.h[i]
            # Replace the MLP module entirely
            block.mlp = WASPMLPWrapper(ffn, block.mlp)

    def forward(self, input_ids, **kwargs):
        return self.model(input_ids, **kwargs)

    @property
    def config(self):
        return self.model.config


class WASPMLPWrapper(nn.Module):
    """Wraps WASP FFN to match GPT-2 MLP interface."""

    def __init__(self, wasp_ffn: WASPInferenceFFN, original_mlp: nn.Module):
        super().__init__()
        self.wasp_ffn = wasp_ffn
        # Keep original for shape reference
        self.c_fc = original_mlp.c_fc
        self.c_proj = original_mlp.c_proj

    def forward(self, x):
        return self.wasp_ffn(x)
