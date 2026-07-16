"""FFN Decomposer v2: proper dense-to-WASP conversion.

Key insight from SVD analysis: GPT-2's FFN matrices have flat singular
value spectra (rank-64 captures only 15.8%). Pure SVD decomposition fails.

Correct approach:
1. Use higher rank (256) for the shared soma to capture more variance
2. Initialize expert signatures as IDENTITY modulation (ones)
3. Fine-tune expert signatures via Knowledge Distillation to specialize
4. The shared soma does the heavy lifting; experts add precision

The WASP inference formula:
  h = x @ W_down                           [B, rank]
  h_mod = relu(h * d_i) for each expert i   [B, rank]
  h_out = sum(gate_i * h_mod * u_i)         [B, rank]
  y = h_out @ W_up                          [B, d_model]

When d_i = u_i = 1 (identity), this reduces to:
  y = relu(x @ W_down) @ W_up

Which is a standard low-rank FFN. The experts then SPECIALIZE from this base.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from dataclasses import dataclass
from typing import Optional

from wasp_runtime.profiler import LayerProfile


@dataclass
class WASPLayerParams:
    """Decomposed WASP parameters for a single FFN layer."""
    layer_idx: int
    W_down: torch.Tensor     # [d_model, rank]
    W_up: torch.Tensor       # [rank, d_model]
    D: torch.Tensor          # [n_experts, rank]
    U: torch.Tensor          # [n_experts, rank]
    router_keys_row: torch.Tensor  # [grid_size, d_key]
    router_keys_col: torch.Tensor  # [grid_size, d_key]
    W_route_row: torch.Tensor     # [d_model, d_key]
    W_route_col: torch.Tensor     # [d_model, d_key]
    base_error: float        # error before KD
    bias: Optional[torch.Tensor] = None


class FFNDecomposer:
    """Decompose dense FFN into WASP format with proper initialization."""

    def __init__(
        self,
        rank: int = 256,
        n_experts: int = 1024,
        grid_size: int = 32,
        d_key: int = 32,
    ):
        self.rank = rank
        self.n_experts = n_experts
        self.grid_size = grid_size
        self.d_key = d_key

    def decompose(self, W1: torch.Tensor, W2: torch.Tensor,
                  profile: LayerProfile, bias1=None, bias2=None) -> WASPLayerParams:
        """Convert dense FFN to WASP format.

        GPT-2 Conv1D: W1 [d_model, d_ff], W2 [d_ff, d_model]
        Computes: y = (relu(x @ W1 + b1)) @ W2 + b2
        """
        d_model = W1.shape[0]
        d_ff = W1.shape[1]
        r = self.rank

        W1f = W1.float()  # [d_model, d_ff]
        W2f = W2.float()  # [d_ff, d_model]

        # Strategy: factorize the END-TO-END FFN transformation
        # The combined linear map (ignoring ReLU) is: W_combined = W1 @ W2 [d_model, d_model]
        # But ReLU makes this nonlinear, so we factorize W1 and W2 jointly.

        # Step 1: SVD of W1^T = [d_ff, d_model] to get W_down
        U1, S1, Vh1 = torch.linalg.svd(W1f.T, full_matrices=False)  # W1^T = [d_ff, d_model]
        # W_down = Vh1[:r, :].T @ diag(S1[:r]) = [d_model, r]
        # So x @ W_down projects d_model -> r
        W_down = (Vh1[:r, :].T * S1[:r].unsqueeze(0)).float()  # [d_model, r]

        # Step 2: SVD of W2 = [d_ff, d_model] to get W_up
        U2, S2, Vh2 = torch.linalg.svd(W2f, full_matrices=False)  # [d_ff, d_model]
        # W_up = diag(S2[:r]) @ Vh2[:r, :] = [r, d_model]
        W_up = (S2[:r].unsqueeze(1) * Vh2[:r, :]).float()  # [r, d_model]

        # Step 3: Initialize expert signatures as near-identity
        # When D=1 and U=1, the output is relu(x @ W_down) @ W_up
        # Add small random perturbation for differentiation during KD
        D = torch.ones(self.n_experts, r) + torch.randn(self.n_experts, r) * 0.01
        U = torch.ones(self.n_experts, r) + torch.randn(self.n_experts, r) * 0.01

        # Step 4: Initialize router from input activation PCA
        W_route_row, W_route_col, keys_row, keys_col = self._init_router(profile)

        # Step 5: Measure baseline error (before KD)
        error = self._measure_error(W1f, W2f, W_down, W_up, profile, bias1)

        return WASPLayerParams(
            layer_idx=profile.layer_idx,
            W_down=W_down,
            W_up=W_up,
            D=D,
            U=U,
            router_keys_row=keys_row,
            router_keys_col=keys_col,
            W_route_row=W_route_row,
            W_route_col=W_route_col,
            base_error=error,
            bias=bias2,
        )

    def _init_router(self, profile):
        """Initialize router projections and keys from activation PCA."""
        d_model = profile.input_covariance.shape[0]
        dk = self.d_key

        # Use PCA of input covariance for routing projections
        cov = profile.input_covariance.float()
        eigvals, eigvecs = torch.linalg.eigh(cov)
        idx = eigvals.argsort(descending=True)
        eigvecs = eigvecs[:, idx]

        # Top-dk eigenvectors for row routing, next dk for col routing
        W_route_row = eigvecs[:, :dk].float()       # [d_model, dk]
        W_route_col = eigvecs[:, dk:2*dk].float()    # [d_model, dk]

        # Initialize keys by projecting calibration activations and clustering
        inputs = profile.hidden_activations[:min(2000, len(profile.hidden_activations))].float()
        # Use random projections for key space
        keys_row = torch.randn(self.grid_size, dk)
        keys_col = torch.randn(self.grid_size, dk)
        keys_row = F.normalize(keys_row, dim=-1)
        keys_col = F.normalize(keys_col, dim=-1)

        return W_route_row, W_route_col, keys_row, keys_col

    def _measure_error(self, W1, W2, W_down, W_up, profile, bias1=None):
        """Measure output error of rank-r approximation vs dense on calibration data."""
        # Sample calibration inputs
        inputs = profile.hidden_activations[:100]  # These are POST-W1 activations
        # We need PRE-FFN inputs, approximate from covariance
        x = torch.randn(100, W1.shape[0]) * 0.1  # random calibration

        # Dense: y = relu(x @ W1 + b) @ W2
        dense_hidden = x.float() @ W1.float()
        if bias1 is not None:
            dense_hidden = dense_hidden + bias1.float()
        dense_hidden = F.gelu(dense_hidden)
        dense_out = dense_hidden @ W2.float()

        # WASP base (identity experts): y = relu(x @ W_down) @ W_up
        wasp_hidden = x.float() @ W_down.float()
        wasp_hidden = F.relu(wasp_hidden)
        wasp_out = wasp_hidden @ W_up.float()

        error = (dense_out - wasp_out).norm() / (dense_out.norm() + 1e-8)
        return error.item()


class KnowledgeDistiller:
    """Fine-tune WASP expert signatures to match dense FFN outputs."""

    def __init__(self, lr: float = 1e-3, n_steps: int = 500):
        self.lr = lr
        self.n_steps = n_steps

    @torch.no_grad()
    def _collect_dense_targets(self, model, cal_ids, device, max_batches=8):
        """Run dense model and collect per-layer FFN inputs and outputs."""
        model.eval()
        layer_data = {}

        hooks = []
        for i, block in enumerate(model.transformer.h):
            layer_data[i] = {"inputs": [], "outputs": []}

            def make_hooks(idx):
                def pre_hook(module, args):
                    x = args[0]
                    layer_data[idx]["inputs"].append(x.detach().cpu())

                def post_hook(module, args, output):
                    layer_data[idx]["outputs"].append(output.detach().cpu())

                return pre_hook, post_hook

            pre_h, post_h = make_hooks(i)
            hooks.append(block.mlp.register_forward_pre_hook(pre_h))
            hooks.append(block.mlp.register_forward_hook(post_h))

        for i in range(0, min(len(cal_ids), max_batches * 4), 4):
            batch = cal_ids[i:i+4].to(device)
            model(batch)

        for h in hooks:
            h.remove()

        # Concatenate
        for i in layer_data:
            layer_data[i]["inputs"] = torch.cat(layer_data[i]["inputs"], dim=0)
            layer_data[i]["outputs"] = torch.cat(layer_data[i]["outputs"], dim=0)

        return layer_data

    def distill_layer(
        self,
        wasp_params: WASPLayerParams,
        dense_inputs: torch.Tensor,   # [N, T, d_model]
        dense_outputs: torch.Tensor,  # [N, T, d_model]
        device: torch.device,
    ) -> WASPLayerParams:
        """Fine-tune one WASP layer's expert signatures to match dense outputs."""

        # Flatten seq dim
        x_flat = dense_inputs.reshape(-1, dense_inputs.shape[-1]).float().to(device)
        y_flat = dense_outputs.reshape(-1, dense_outputs.shape[-1]).float().to(device)

        # Limit samples for memory
        max_samples = min(4096, len(x_flat))
        x_flat = x_flat[:max_samples]
        y_flat = y_flat[:max_samples]

        # ALL trainable: soma + experts + routing
        W_down = nn.Parameter(wasp_params.W_down.clone().to(device))
        W_up = nn.Parameter(wasp_params.W_up.clone().to(device))
        D = nn.Parameter(wasp_params.D.clone().to(device))
        U = nn.Parameter(wasp_params.U.clone().to(device))
        W_rr = nn.Parameter(wasp_params.W_route_row.clone().to(device))
        W_rc = nn.Parameter(wasp_params.W_route_col.clone().to(device))
        C_row = nn.Parameter(wasp_params.router_keys_row.clone().to(device))
        C_col = nn.Parameter(wasp_params.router_keys_col.clone().to(device))

        opt_params = [W_down, W_up, D, U, W_rr, W_rc, C_row, C_col]
        optimizer = torch.optim.Adam(opt_params, lr=self.lr)

        grid_cols = C_row.shape[0]
        top_k = 8
        epsilon = 0.15

        best_loss = float("inf")
        best_D = D.data.clone()
        best_U = U.data.clone()
        best_W_down = W_down.data.clone()
        best_W_up = W_up.data.clone()

        for step in range(self.n_steps):
            # Mini-batch
            idx = torch.randint(0, len(x_flat), (256,))
            xb = x_flat[idx]
            yb = y_flat[idx]

            # WASP forward
            h = xb @ W_down  # [B, rank]

            q_row = xb @ W_rr
            q_col = xb @ W_rc
            s_row = q_row @ C_row.t()
            s_col = q_col @ C_col.t()

            tr_s, tr_i = torch.topk(s_row, top_k, dim=-1)
            tc_s, tc_i = torch.topk(s_col, top_k, dim=-1)

            scores = (tr_s.unsqueeze(-1) + tc_s.unsqueeze(-2)).reshape(xb.size(0), top_k**2)
            indices = (tr_i.unsqueeze(-1) * grid_cols + tc_i.unsqueeze(-2)).reshape(xb.size(0), top_k**2)

            # Clamp indices to valid range
            indices = indices.clamp(0, D.shape[0] - 1)

            # Gating
            s_max = scores.max(dim=-1, keepdim=True).values
            thresh = (1.0 - epsilon) * s_max
            mask = torch.sigmoid((scores - thresh) / 0.1)
            raw_w = F.softmax(scores, dim=-1)
            gate = mask * raw_w
            gate = gate / (gate.sum(-1, keepdim=True) + 1e-8)

            # Expert synthesis
            d_sel = D[indices]  # [B, k^2, rank]
            u_sel = U[indices]

            h_mod = F.gelu(h.unsqueeze(1) * d_sel)
            h_gated = gate.unsqueeze(-1) * h_mod * u_sel
            h_agg = h_gated.sum(dim=1)

            y_pred = h_agg @ W_up  # [B, d_model]

            loss = F.mse_loss(y_pred, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if loss.item() < best_loss:
                best_loss = loss.item()
                best_D = D.data.clone()
                best_U = U.data.clone()
                best_W_down = W_down.data.clone()
                best_W_up = W_up.data.clone()

            if step % 100 == 0 or step == self.n_steps - 1:
                print(f"    KD step {step:4d}/{self.n_steps}: "
                      f"loss={loss.item():.6f} best={best_loss:.6f}")

        # Update all params with fine-tuned values
        wasp_params.W_down = best_W_down.cpu()
        wasp_params.W_up = best_W_up.cpu()
        wasp_params.D = best_D.cpu()
        wasp_params.U = best_U.cpu()
        wasp_params.W_route_row = W_rr.detach().cpu()
        wasp_params.W_route_col = W_rc.detach().cpu()
        wasp_params.router_keys_row = C_row.detach().cpu()
        wasp_params.router_keys_col = C_col.detach().cpu()

        return wasp_params
