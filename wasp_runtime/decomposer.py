"""FFN Decomposer: convert dense FFN weights into WASP format.

Step 2-3 of the pipeline. Takes dense W1/W2 matrices and activation profiles,
produces shared soma (W_down, W_up) + expert signature vectors (D, U).

Uses KLT-guided SVD for shared basis extraction and K-means clustering
for expert signature assignment.
"""

import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass
from typing import Optional

from wasp_runtime.profiler import LayerProfile


@dataclass
class WASPLayerParams:
    """Decomposed WASP parameters for a single FFN layer."""
    layer_idx: int
    W_down: torch.Tensor   # [d_model, rank] -- shared down-projection
    W_up: torch.Tensor     # [rank, d_model] -- shared up-projection
    D: torch.Tensor        # [n_experts, rank] -- expert down-signatures
    U: torch.Tensor        # [n_experts, rank] -- expert up-signatures
    router_keys_row: torch.Tensor  # [grid_rows, d_key] -- PKM row keys
    router_keys_col: torch.Tensor  # [grid_cols, d_key] -- PKM col keys
    reconstruction_error: float


class FFNDecomposer:
    """Decompose dense FFN into WASP shared soma + expert signatures."""

    def __init__(
        self,
        rank: int = 64,
        n_experts: int = 4096,
        grid_size: int = 64,
        d_key: int = 32,
    ):
        self.rank = rank
        self.n_experts = n_experts
        self.grid_size = grid_size
        self.d_key = d_key

    def decompose(
        self,
        W1: torch.Tensor,
        W2: torch.Tensor,
        profile: LayerProfile,
        n_refine_steps: int = 100,
    ) -> WASPLayerParams:
        """Convert dense FFN matrices to WASP format.

        Args:
            W1: [d_ff, d_model] or [d_model, d_ff] -- up-projection weights
            W2: [d_model, d_ff] or [d_ff, d_model] -- down-projection weights
            profile: activation statistics from profiler
            n_refine_steps: ALS refinement iterations
        """
        d_model = profile.input_covariance.shape[0]
        d_ff = profile.hidden_activations.shape[1]

        # GPT-2 Conv1D stores weights as [in, out], so:
        # c_fc.weight = [d_model, d_ff], c_proj.weight = [d_ff, d_model]
        # We need: W1_up = [d_ff, d_model] (maps d_model -> d_ff)
        #          W2_down = [d_model, d_ff] (maps d_ff -> d_model)
        if W1.shape == (d_model, d_ff):
            W1_up = W1.T      # [d_ff, d_model]
            W2_down = W2.T    # [d_model, d_ff]
        elif W1.shape == (d_ff, d_model):
            W1_up = W1        # [d_ff, d_model]
            W2_down = W2      # [d_model, d_ff]
        else:
            raise ValueError(f"Unexpected weight shapes: W1={W1.shape}, W2={W2.shape}")

        # Step 1: KLT-guided SVD for shared soma extraction
        W_down, W_up = self._extract_shared_soma(W1_up, W2_down, profile)

        # Step 2: Compute residuals and cluster into experts
        D, U = self._extract_expert_signatures(
            W1_up, W2_down, W_down, W_up, profile
        )

        # Step 3: Initialize PKM router keys from activation centroids
        keys_row, keys_col = self._init_router_keys(profile)

        # Step 4: Measure reconstruction error
        error = self._measure_error(W1_up, W2_down, W_down, W_up, D, U, profile)

        return WASPLayerParams(
            layer_idx=profile.layer_idx,
            W_down=W_down,
            W_up=W_up,
            D=D,
            U=U,
            router_keys_row=keys_row,
            router_keys_col=keys_col,
            reconstruction_error=error,
        )

    def _extract_shared_soma(
        self,
        W1: torch.Tensor,  # [d_ff, d_model]
        W2: torch.Tensor,  # [d_model, d_ff]
        profile: LayerProfile,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract shared projection matrices via KLT-guided SVD.

        Returns: W_down [d_model, rank], W_up [rank, d_model]
        """
        # KLT: weight SVD by input covariance to prioritize important directions
        cov = profile.input_covariance.float()
        eigvals, eigvecs = torch.linalg.eigh(cov)
        # Sort descending
        idx = eigvals.argsort(descending=True)
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]

        # Whitening transform weighted by eigenvalue importance
        scale = torch.sqrt(eigvals.clamp(min=1e-8))
        transform = eigvecs * scale.unsqueeze(0)  # [d_model, d_model]

        # Apply KLT to W1 and perform SVD in the transformed space
        W1_transformed = W1.float() @ transform  # [d_ff, d_model]
        U_svd, S_svd, Vh_svd = torch.linalg.svd(W1_transformed, full_matrices=False)

        # Take top-rank components
        r = self.rank
        U_r = U_svd[:, :r]  # [d_ff, r]
        S_r = S_svd[:r]     # [r]
        Vh_r = Vh_svd[:r, :]  # [r, d_model]

        # Undo the KLT transform
        inv_transform = torch.linalg.inv(transform.T)
        W_down = (Vh_r @ inv_transform).T  # [d_model, r]

        # For W_up, do SVD on W2
        U2, S2, Vh2 = torch.linalg.svd(W2.float(), full_matrices=False)
        W_up = (U2[:, :r] * S2[:r].unsqueeze(0)).T  # [r, d_model]

        # Normalize for stability
        scale_d = W_down.norm(dim=0, keepdim=True).clamp(min=1e-8)
        scale_u = W_up.norm(dim=1, keepdim=True).clamp(min=1e-8)
        W_down = W_down / scale_d
        W_up = W_up / scale_u

        return W_down.to(torch.float32), W_up.to(torch.float32)

    def _extract_expert_signatures(
        self,
        W1: torch.Tensor,  # [d_ff, d_model]
        W2: torch.Tensor,  # [d_model, d_ff]
        W_down: torch.Tensor,  # [d_model, rank]
        W_up: torch.Tensor,    # [rank, d_model]
        profile: LayerProfile,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cluster FFN neurons into expert groups, extract signatures.

        Returns: D [n_experts, rank], U [n_experts, rank]
        """
        d_ff = W1.shape[0]
        r = self.rank
        N = self.n_experts

        # Project dense weights into the shared soma space
        # Residual in down-projection: what each neuron does beyond shared basis
        W1_projected = W1.float() @ W_down.float()  # [d_ff, rank]

        # Cluster neurons by their projected representations
        # Use K-means to group similar neurons
        centroids, assignments = self._kmeans(
            W1_projected, n_clusters=N, n_iters=50
        )

        # Build expert signatures from cluster centroids
        D = torch.zeros(N, r)
        U = torch.zeros(N, r)

        for k in range(N):
            mask = (assignments == k)
            if mask.sum() == 0:
                continue

            # D[k] = mean of neuron projections in cluster k
            D[k] = W1_projected[mask].mean(dim=0)

            # U[k] = mean projection of clustered neurons through W2
            # W2 is [d_model, d_ff], mask is over d_ff neurons
            W2_slice = W2.float()[:, mask]  # [d_model, n_in_cluster]
            # Project into rank space: W_up [rank, d_model] @ W2_slice [d_model, n]
            U[k] = (W_up.float() @ W2_slice).mean(dim=1)  # [rank]

        # Normalize
        D = D / (D.norm(dim=1, keepdim=True).clamp(min=1e-8))
        U = U / (U.norm(dim=1, keepdim=True).clamp(min=1e-8))

        return D, U

    def _kmeans(
        self, data: torch.Tensor, n_clusters: int, n_iters: int = 50
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Simple K-means clustering."""
        n = data.shape[0]
        # Initialize with random samples
        perm = torch.randperm(n)[:min(n_clusters, n)]
        centroids = data[perm].clone()

        # Pad if fewer data points than clusters
        if len(perm) < n_clusters:
            extra = torch.randn(n_clusters - len(perm), data.shape[1]) * 0.01
            centroids = torch.cat([centroids, extra], dim=0)

        for _ in range(n_iters):
            # Assign
            dists = torch.cdist(data, centroids)
            assignments = dists.argmin(dim=1)

            # Update
            new_centroids = torch.zeros_like(centroids)
            for k in range(n_clusters):
                mask = (assignments == k)
                if mask.sum() > 0:
                    new_centroids[k] = data[mask].mean(dim=0)
                else:
                    new_centroids[k] = centroids[k]
            centroids = new_centroids

        return centroids, assignments

    def _init_router_keys(
        self, profile: LayerProfile
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Initialize PKM router keys via Product Quantization on input centroids.

        Returns: keys_row [grid_size, d_key], keys_col [grid_size, d_key]
        """
        inputs = profile.hidden_activations[:, :self.d_key * 2].float()

        # Split into two halves for product quantization
        half = self.d_key
        inputs_row = inputs[:, :half]
        inputs_col = inputs[:, half:half * 2]

        # Run K-means on each half independently
        keys_row, _ = self._kmeans(inputs_row, self.grid_size, n_iters=30)
        keys_col, _ = self._kmeans(inputs_col, self.grid_size, n_iters=30)

        # Normalize to unit sphere
        keys_row = keys_row / keys_row.norm(dim=1, keepdim=True).clamp(min=1e-8)
        keys_col = keys_col / keys_col.norm(dim=1, keepdim=True).clamp(min=1e-8)

        return keys_row, keys_col

    def _measure_error(
        self, W1, W2, W_down, W_up, D, U, profile
    ) -> float:
        """Measure reconstruction error on calibration data."""
        inputs = profile.input_mean.unsqueeze(0)  # [1, d_model]

        # Dense output
        dense_hidden = inputs.float() @ W1.float().T  # [1, d_ff]
        dense_hidden = torch.relu(dense_hidden)
        dense_out = dense_hidden @ W2.float().T  # [1, d_model]

        # WASP output (using all experts as approximation)
        h = inputs.float() @ W_down.float()  # [1, rank]
        # Average over all expert modulations
        h_mod = torch.relu(h.unsqueeze(1) * D.unsqueeze(0))  # [1, N, rank]
        h_agg = (h_mod * U.unsqueeze(0)).mean(dim=1)  # [1, rank]
        wasp_out = h_agg @ W_up.float()  # [1, d_model]

        error = (dense_out - wasp_out).norm().item() / dense_out.norm().item()
        return error
