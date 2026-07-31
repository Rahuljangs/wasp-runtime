"""Sparse FFN: drop-in replacement for dense FFN using neuron partitioning.

The key insight: neurons stay UNCHANGED. We just selectively activate subsets.
Shared neurons are always active. Routed neurons activate based on input.

This is the inference engine for WASP-CMoE converted models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from wasp_runtime.neuron_partitioner import ExpertPartition


class SparseFFN(nn.Module):
    """Drop-in replacement for a dense FFN using neuron partitioning.
    
    Architecture:
        shared_output = act(x @ W1_shared) @ W2_shared       (always computed)
        expert_output = act(x @ W1_expert_k) @ W2_expert_k   (top-k experts only)
        output = shared_output + expert_output + bias
    """

    def __init__(
        self,
        partition: ExpertPartition,
        W1_full: torch.Tensor,      # full up-projection weights
        W2_full: torch.Tensor,      # full down-projection weights
        bias1: torch.Tensor = None, # up-projection bias
        bias2: torch.Tensor = None, # down-projection bias
        act_fn: str = "gelu",
        top_k: int = 2,             # number of routed experts to activate
        is_gpt2: bool = True,       # GPT-2 Conv1D has transposed weights
    ):
        super().__init__()
        self.partition = partition
        self.act_fn_name = act_fn
        self.top_k = top_k
        self.n_experts = partition.n_experts

        act_fns = {"gelu": F.gelu, "silu": F.silu, "relu": F.relu}
        self.act_fn = act_fns[act_fn]

        # For GPT-2 Conv1D: W1 is [d_model, d_ff], computation is x @ W1
        # For standard Linear: W1 is [d_ff, d_model], computation is x @ W1.T
        if is_gpt2:
            # Conv1D: weight [in, out], computation: x @ weight
            W1 = W1_full.float()  # [d_model, d_ff]
            W2 = W2_full.float()  # [d_ff, d_model]
        else:
            W1 = W1_full.float().T  # transpose Linear to match x @ W format
            W2 = W2_full.float().T

        d_model = W1.shape[0]
        d_ff = W1.shape[1]

        # Split W1 columns and W2 rows by neuron partition
        shared_idx = torch.tensor(partition.shared_indices, dtype=torch.long)
        
        # Shared expert weights (always active)
        self.W1_shared = nn.Parameter(W1[:, shared_idx].contiguous(), requires_grad=False)
        self.W2_shared = nn.Parameter(W2[shared_idx, :].contiguous(), requires_grad=False)

        if bias1 is not None:
            self.bias1_shared = nn.Parameter(bias1.float()[shared_idx].contiguous(), requires_grad=False)
        else:
            self.bias1_shared = None

        # Routed expert weights (conditionally active)
        self.expert_W1 = nn.ParameterList()
        self.expert_W2 = nn.ParameterList()
        self.expert_bias1 = nn.ParameterList() if bias1 is not None else None

        for k in range(partition.n_experts):
            expert_neurons = partition.neurons_per_expert[k]
            idx = torch.tensor(expert_neurons, dtype=torch.long)
            self.expert_W1.append(nn.Parameter(W1[:, idx].contiguous(), requires_grad=False))
            self.expert_W2.append(nn.Parameter(W2[idx, :].contiguous(), requires_grad=False))
            if bias1 is not None:
                self.expert_bias1.append(nn.Parameter(bias1.float()[idx].contiguous(), requires_grad=False))

        # Output bias
        if bias2 is not None:
            self.bias2 = nn.Parameter(bias2.float(), requires_grad=False)
        else:
            self.bias2 = None

        # Simple learned router: project input to expert scores
        self.router = nn.Linear(d_model, partition.n_experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.01)
        self.router.requires_grad_(False)

    def init_router_from_centroids(self, input_centroids: torch.Tensor):
        """Initialize router weights from expert activation centroids.
        
        Args:
            input_centroids: [n_experts, d_model] -- mean input for each expert
        """
        with torch.no_grad():
            # Router weight: normalized centroid vectors
            normed = input_centroids / (input_centroids.norm(dim=-1, keepdim=True) + 1e-8)
            self.router.weight.data.copy_(normed.to(self.router.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, d_model] or [B, d_model]
        Returns:
            output: same shape as x
        """
        orig_shape = x.shape
        if x.dim() == 3:
            B, T, D = x.shape
            x_flat = x.reshape(B * T, D)
        else:
            x_flat = x

        # --- Shared experts (always active) ---
        h_shared = x_flat @ self.W1_shared  # [N, n_shared]
        if self.bias1_shared is not None:
            h_shared = h_shared + self.bias1_shared
        h_shared = self.act_fn(h_shared)
        out = h_shared @ self.W2_shared      # [N, d_model]

        # --- Routed experts (top-k per token) ---
        if self.n_experts > 0 and self.top_k > 0:
            # Activation-based routing: compute actual pre-activation for each expert
            # and route to experts whose neurons have highest activation
            expert_scores = torch.zeros(x_flat.size(0), self.n_experts,
                                        device=x_flat.device)
            for k in range(self.n_experts):
                # Cheap score: mean absolute pre-activation of this expert's neurons
                h_k = x_flat @ self.expert_W1[k]  # [N, n_neurons_k]
                expert_scores[:, k] = h_k.abs().mean(dim=-1)

            top_scores, top_indices = torch.topk(
                expert_scores, min(self.top_k, self.n_experts), dim=-1)

            # Binary routing: activate selected experts at FULL strength
            # No softmax gating -- neurons contribute exactly as they would in dense FFN
            for i in range(min(self.top_k, self.n_experts)):
                expert_idx = top_indices[:, i]  # [N]

                for k in range(self.n_experts):
                    mask = (expert_idx == k)
                    if not mask.any():
                        continue

                    x_k = x_flat[mask]
                    h_k = x_k @ self.expert_W1[k]
                    if self.expert_bias1 is not None:
                        h_k = h_k + self.expert_bias1[k]
                    h_k = self.act_fn(h_k)
                    out_k = h_k @ self.expert_W2[k]
                    out[mask] = out[mask] + out_k  # no gate scaling

        # Output bias
        if self.bias2 is not None:
            out = out + self.bias2

        if len(orig_shape) == 3:
            out = out.reshape(orig_shape)
        return out
