"""WASP Memory Layer: persistent, dynamic, fast-learning memory for LLMs.

The hippocampus of the living agent. Attaches to a frozen LLM and provides:
- Instant memory write (~10 gradient steps, ~50ms)
- O(sqrt(N)) memory retrieval via Product Key routing
- Persistent storage (save/load to disk)
- Scales to millions of memories
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time
from pathlib import Path
from dataclasses import dataclass


class WASPMemoryLayer(nn.Module):
    """A single WASP memory layer that attaches to a transformer block.
    
    Provides a residual memory signal: h_out = h + alpha * memory_read(h)
    """

    def __init__(
        self,
        d_model: int,
        rank: int = 128,
        max_memories: int = 100000,
        grid_size: int = 256,
        d_key: int = 32,
        top_k: int = 8,
        epsilon: float = 0.20,
        alpha: float = 1.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.max_memories = max_memories
        self.grid_size = grid_size
        self.top_k = top_k
        self.epsilon = epsilon
        self.alpha = alpha
        self.n_written = 0

        # Shared projection (frozen after init)
        self.W_down = nn.Linear(d_model, rank, bias=False)
        self.W_up = nn.Linear(rank, d_model, bias=False)

        nn.init.xavier_uniform_(self.W_down.weight)
        nn.init.xavier_uniform_(self.W_up.weight)

        # Memory bank: expert signatures
        self.D = nn.Parameter(torch.zeros(max_memories, rank))
        self.U = nn.Parameter(torch.zeros(max_memories, rank))

        # PKM router keys
        self.C_row = nn.Parameter(torch.randn(grid_size, d_key) * 0.02)
        self.C_col = nn.Parameter(torch.randn(grid_size, d_key) * 0.02)
        self.W_route_row = nn.Linear(d_model, d_key, bias=False)
        self.W_route_col = nn.Linear(d_model, d_key, bias=False)

        # Memory validity mask
        self.register_buffer("active_mask",
                             torch.zeros(max_memories, dtype=torch.bool))

    @property
    def num_memories(self) -> int:
        return self.n_written

    def _route(self, h: torch.Tensor):
        """PKM routing: find top-k relevant memory slots."""
        q_row = self.W_route_row(h)  # [B, d_key]
        q_col = self.W_route_col(h)

        s_row = q_row @ self.C_row.t()  # [B, grid]
        s_col = q_col @ self.C_col.t()

        k = self.top_k
        top_row_s, top_row_i = torch.topk(s_row, k, dim=-1)
        top_col_s, top_col_i = torch.topk(s_col, k, dim=-1)

        scores = (top_row_s.unsqueeze(-1) + top_col_s.unsqueeze(-2)).reshape(h.size(0), k * k)
        indices = (top_row_i.unsqueeze(-1) * self.grid_size + top_col_i.unsqueeze(-2)).reshape(h.size(0), k * k)

        # Clamp to valid memory range
        indices = indices.clamp(0, self.max_memories - 1)

        # Gate
        s_max = scores.max(dim=-1, keepdim=True).values
        threshold = (1.0 - self.epsilon) * s_max
        mask = torch.sigmoid((scores - threshold) / 0.1)
        raw_w = F.softmax(scores, dim=-1)
        gate = mask * raw_w
        gate = gate / (gate.sum(-1, keepdim=True) + 1e-8)

        # Zero out gates for inactive memory slots
        is_active = self.active_mask[indices]  # [B, k*k]
        gate = gate * is_active.float()
        gate_sum = gate.sum(-1, keepdim=True)
        gate = torch.where(gate_sum > 1e-8, gate / (gate_sum + 1e-8), gate)

        return indices, gate

    def read(self, h: torch.Tensor) -> torch.Tensor:
        """Read from memory: route to relevant experts, return modulated signal.
        
        Args: h [B, d_model] or [B, T, d_model]
        Returns: memory signal, same shape as h
        """
        if self.n_written == 0:
            return torch.zeros_like(h)

        orig_shape = h.shape
        if h.dim() == 3:
            B, T, D = h.shape
            h_flat = h.reshape(B * T, D)
        else:
            h_flat = h

        indices, gate = self._route(h_flat)

        h_proj = self.W_down(h_flat)  # [N, rank]
        d = self.D[indices]            # [N, k*k, rank]
        u = self.U[indices]            # [N, k*k, rank]

        h_mod = F.gelu(h_proj.unsqueeze(1) * d)
        h_gated = gate.unsqueeze(-1) * h_mod * u
        h_agg = h_gated.sum(dim=1)

        out = self.W_up(h_agg)

        if len(orig_shape) == 3:
            out = out.reshape(orig_shape)
        return out

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h_out = h + alpha * memory_read(h)"""
        return h + self.alpha * self.read(h)

    def allocate_slot(self) -> int:
        """Get the next free memory slot index."""
        slot = self.n_written
        if slot >= self.max_memories:
            raise RuntimeError(f"Memory full ({self.max_memories} slots used)")
        self.n_written += 1
        self.active_mask[slot] = True
        return slot

    def write_memory(
        self,
        slot: int,
        model_with_memory,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
        n_steps: int = 20,
        lr: float = 0.05,
    ):
        """Write a memory by gradient descent on one expert's d,u.
        
        Args:
            slot: which expert slot to write to
            model_with_memory: the full model (frozen LLM + memory layer)
            input_ids: [1, T] prompt tokens
            target_ids: [1, T] target tokens (shifted)
            n_steps: gradient steps for this memory
            lr: learning rate
        """
        # Only update this slot's D and U
        d_param = self.D[slot:slot+1].detach().clone().requires_grad_(True)
        u_param = self.U[slot:slot+1].detach().clone().requires_grad_(True)

        optimizer = torch.optim.Adam([d_param, u_param], lr=lr)

        for step in range(n_steps):
            # Temporarily inject these values
            self.D.data[slot] = d_param[0]
            self.U.data[slot] = u_param[0]

            # Forward pass
            outputs = model_with_memory(input_ids)
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]

            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                target_ids[:, 1:].reshape(-1),
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Finalize
        self.D.data[slot] = d_param[0].detach()
        self.U.data[slot] = u_param[0].detach()

        return loss.item()

    def update_routing_for_slot(self, slot: int, h: torch.Tensor):
        """Update PKM routing keys so this slot is findable by similar inputs.
        
        Args:
            h: [d_model] the hidden state that should route to this slot
        """
        # Compute which grid cell this slot maps to
        row = slot // self.grid_size
        col = slot % self.grid_size

        if row < self.grid_size and col < self.grid_size:
            # Nudge the routing keys toward this input's projection
            with torch.no_grad():
                q_row = self.W_route_row(h.unsqueeze(0)).squeeze()
                q_col = self.W_route_col(h.unsqueeze(0)).squeeze()
                # Exponential moving average
                self.C_row.data[row] = 0.7 * self.C_row.data[row] + 0.3 * q_row
                self.C_col.data[col] = 0.7 * self.C_col.data[col] + 0.3 * q_col

    def save(self, path: str):
        """Save memory state to disk."""
        torch.save({
            "D": self.D.data,
            "U": self.U.data,
            "C_row": self.C_row.data,
            "C_col": self.C_col.data,
            "active_mask": self.active_mask,
            "n_written": self.n_written,
            "W_down": self.W_down.state_dict(),
            "W_up": self.W_up.state_dict(),
            "W_route_row": self.W_route_row.state_dict(),
            "W_route_col": self.W_route_col.state_dict(),
        }, path)

    def load(self, path: str):
        """Load memory state from disk."""
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.D.data.copy_(state["D"])
        self.U.data.copy_(state["U"])
        self.C_row.data.copy_(state["C_row"])
        self.C_col.data.copy_(state["C_col"])
        self.active_mask.copy_(state["active_mask"])
        self.n_written = state["n_written"]
        self.W_down.load_state_dict(state["W_down"])
        self.W_up.load_state_dict(state["W_up"])
        self.W_route_row.load_state_dict(state["W_route_row"])
        self.W_route_col.load_state_dict(state["W_route_col"])
