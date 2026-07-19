"""Alternating Least Squares solver for closed-form WASP expert initialization.

Instead of 15-20K gradient descent steps, this solves for expert signatures
(d_i, u_i) analytically by matching the dense FFN's input-output behavior
on calibration data.

The key insight: once the shared soma (W_down, W_up) and expert routing
are fixed, finding optimal d and u per expert is a LINEAR problem that
can be solved in closed form via least squares.
"""

import torch
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass


@dataclass
class ALSResult:
    """Result of ALS closed-form expert solving."""
    D: torch.Tensor          # [n_experts, rank] expert down-signatures
    U: torch.Tensor          # [n_experts, rank] expert up-signatures
    residual_error: float    # mean reconstruction error
    n_iterations: int
    time_sec: float


def _kmeans(data: torch.Tensor, n_clusters: int, n_iters: int = 30) -> torch.Tensor:
    """Simple K-means, returns assignments [n]."""
    n = data.shape[0]
    perm = torch.randperm(n)[:min(n_clusters, n)]
    centroids = data[perm].clone()
    if len(perm) < n_clusters:
        extra = torch.randn(n_clusters - len(perm), data.shape[1]) * 0.01
        centroids = torch.cat([centroids, extra], dim=0)
    for _ in range(n_iters):
        dists = torch.cdist(data, centroids)
        assignments = dists.argmin(dim=1)
        for k in range(n_clusters):
            mask = (assignments == k)
            if mask.sum() > 0:
                centroids[k] = data[mask].mean(dim=0)
    return assignments


def approximate_gelu_inverse(y: torch.Tensor) -> torch.Tensor:
    """Approximate inverse of GELU for positive values.
    
    GELU(x) ≈ x * sigmoid(1.702 * x)
    For y > 0, approximate inverse via Newton's method (1 step).
    For y ≈ 0, return 0 (GELU(0) = 0).
    """
    x = y.clone()
    # Initial guess: for large positive y, GELU ≈ identity, so x ≈ y
    # For small y, GELU ≈ 0.5*x, so x ≈ 2*y
    x = torch.where(y > 1.0, y, 2.0 * y)
    
    # One Newton step: x_new = x - (gelu(x) - y) / gelu'(x)
    gelu_x = F.gelu(x)
    # gelu'(x) ≈ sigmoid(1.702*x) + x * sigmoid(1.702*x) * (1-sigmoid(1.702*x)) * 1.702
    sig = torch.sigmoid(1.702 * x)
    gelu_deriv = sig + x * sig * (1 - sig) * 1.702
    gelu_deriv = gelu_deriv.clamp(min=0.1)  # prevent division by zero
    
    x = x - (gelu_x - y) / gelu_deriv
    return x


@torch.no_grad()
def collect_ffn_io_pairs(
    model, layer_idx: int, cal_ids: torch.Tensor, device: torch.device,
    max_samples: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run calibration data through the model and capture FFN input/output pairs.
    
    Returns: (inputs [n, d_model], outputs [n, d_model]) for the specified layer.
    """
    model.eval()
    block = model.transformer.h[layer_idx]
    mlp = block.mlp
    
    captured_in = []
    captured_out = []
    
    def pre_hook(module, args):
        x = args[0] if isinstance(args, tuple) else args
        captured_in.append(x.detach().reshape(-1, x.shape[-1]).cpu())
    
    def post_hook(module, args, output):
        captured_out.append(output.detach().reshape(-1, output.shape[-1]).cpu())
    
    h1 = mlp.register_forward_pre_hook(pre_hook)
    h2 = mlp.register_forward_hook(post_hook)
    
    for i in range(0, min(len(cal_ids), 32), 4):
        batch = cal_ids[i:i+4].to(device)
        model(batch)
    
    h1.remove()
    h2.remove()
    
    inputs = torch.cat(captured_in, dim=0)[:max_samples]
    outputs = torch.cat(captured_out, dim=0)[:max_samples]
    
    return inputs.float(), outputs.float()


def solve_experts_als(
    X_in: torch.Tensor,     # [n, d_model] FFN inputs from calibration
    Y_out: torch.Tensor,    # [n, d_model] FFN outputs from calibration
    W_down: torch.Tensor,   # [d_model, rank] shared down-projection
    W_up: torch.Tensor,     # [rank, d_model] shared up-projection
    n_experts: int = 1024,
    n_iterations: int = 5,
    damping: float = 0.5,
) -> ALSResult:
    """Solve for expert signatures d_i, u_i via Alternating Least Squares.
    
    Given fixed W_down and W_up, finds D and U such that:
        sum_j(gate_j * gelu(X @ W_down * d_j) * u_j) @ W_up ≈ Y
    
    Since we're solving per-expert, this decomposes into independent 
    least squares problems.
    """
    import time
    t0 = time.time()
    
    n_samples, d_model = X_in.shape
    rank = W_down.shape[1]
    
    # Project inputs and targets into soma space
    H = X_in @ W_down                              # [n, rank]
    Y_proj = Y_out @ W_up.T                         # [n, rank] -- targets in rank space
    # Better: use pseudoinverse for more accurate projection
    # Y_proj = Y_out @ torch.linalg.pinv(W_up).T   # more accurate but slower
    
    # Cluster inputs to assign experts via K-means
    assignments = _kmeans(H, n_clusters=n_experts, n_iters=30)
    
    # Initialize signatures
    D = torch.ones(n_experts, rank)
    U = torch.ones(n_experts, rank)
    
    for iteration in range(n_iterations):
        total_error = 0.0
        active_experts = 0
        
        for j in range(n_experts):
            mask = (assignments == j)
            count = mask.sum().item()
            if count < 2:
                continue
            
            active_experts += 1
            H_j = H[mask]           # [m, rank]
            T_j = Y_proj[mask]      # [m, rank]
            
            # --- Solve for u given d ---
            # z_j = gelu(H_j * d_j)  [m, rank]
            z_j = F.gelu(H_j * D[j].unsqueeze(0))
            
            # We want: z_j * u_j ≈ T_j element-wise per rank dimension
            # Least squares per dimension: u_r = sum(z_jr * T_jr) / sum(z_jr^2)
            z_sq = (z_j ** 2).sum(dim=0).clamp(min=1e-8)  # [rank]
            u_new = (z_j * T_j).sum(dim=0) / z_sq          # [rank]
            
            # Damping for stability
            U[j] = damping * u_new + (1 - damping) * U[j]
            
            # --- Solve for d given u ---
            # We want: gelu(H_j * d_j) * u_j ≈ T_j
            # So: gelu(H_j * d_j) ≈ T_j / u_j
            target_z = T_j / (U[j].unsqueeze(0) + 1e-8)   # [m, rank]
            
            # Invert GELU approximately
            target_pre_gelu = approximate_gelu_inverse(target_z)  # [m, rank]
            
            # We want: H_j * d_j ≈ target_pre_gelu
            # Least squares: d_r = sum(H_jr * target_r) / sum(H_jr^2)
            h_sq = (H_j ** 2).sum(dim=0).clamp(min=1e-8)
            d_new = (H_j * target_pre_gelu).sum(dim=0) / h_sq
            
            # Damping
            D[j] = damping * d_new + (1 - damping) * D[j]
            
            # Measure error for this expert
            z_final = F.gelu(H_j * D[j].unsqueeze(0))
            pred = z_final * U[j].unsqueeze(0)
            error = (pred - T_j).pow(2).mean().item()
            total_error += error * count
        
        avg_error = total_error / max(n_samples, 1)
        elapsed = time.time() - t0
        print(f"    ALS iter {iteration+1}/{n_iterations}: "
              f"error={avg_error:.4f}, active_experts={active_experts}, "
              f"{elapsed:.1f}s")
    
    # Final reconstruction error in output space
    # Approximate: use mean expert modulation
    H_mod = F.gelu(H.unsqueeze(1) * D[assignments].unsqueeze(0).squeeze())
    # Simplified: just use assigned expert
    pred_rank = torch.zeros_like(Y_proj)
    for j in range(n_experts):
        mask = (assignments == j)
        if mask.sum() == 0:
            continue
        z = F.gelu(H[mask] * D[j])
        pred_rank[mask] = z * U[j]
    
    pred_out = pred_rank @ W_up
    final_error = (pred_out - Y_out).pow(2).mean().sqrt().item()
    output_scale = Y_out.pow(2).mean().sqrt().item()
    relative_error = final_error / max(output_scale, 1e-8)
    
    elapsed = time.time() - t0
    print(f"    ALS complete: relative_error={relative_error:.4f}, {elapsed:.1f}s")
    
    return ALSResult(
        D=D, U=U, 
        residual_error=relative_error,
        n_iterations=n_iterations,
        time_sec=elapsed,
    )
