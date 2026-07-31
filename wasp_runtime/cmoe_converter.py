"""WASP-CMoE Converter: one-command dense-to-sparse conversion.

Combines neuron analysis, partitioning, router init, and FFN replacement
into a single function call. No training required.

Usage:
    model = convert_to_sparse(model, calibration_ids, device, activation_ratio=0.5)
"""

import torch
import torch.nn as nn
import time
from typing import Optional

from wasp_runtime.neuron_analyzer import analyze_neurons, detect_ffn_layers
from wasp_runtime.neuron_partitioner import partition_neurons
from wasp_runtime.sparse_ffn import SparseFFN


@torch.no_grad()
def convert_to_sparse(
    model: nn.Module,
    calibration_ids: torch.Tensor,
    device: torch.device,
    activation_ratio: float = 0.5,
    n_experts: int = 8,
    top_k: int = 2,
    shared_threshold: float = 0.8,
    max_samples: int = 4096,
) -> nn.Module:
    """Convert a dense transformer to WASP-CMoE sparse format.
    
    Args:
        model: any HuggingFace transformer model
        calibration_ids: [n_seqs, seq_len] calibration tokens
        device: compute device
        activation_ratio: target fraction of neurons active per token (0.25-0.75)
        n_experts: number of routed expert groups
        top_k: number of experts activated per token
        shared_threshold: neurons active > this fraction → always on
        max_samples: max calibration tokens
    
    Returns:
        model with FFN layers replaced by SparseFFN
    """
    t0 = time.time()
    model = model.to(device).eval()
    
    print(f"WASP-CMoE Conversion")
    print(f"  Activation ratio: {activation_ratio:.0%}")
    print(f"  Experts: {n_experts} (top-{top_k} active)")
    
    # Step 1: Analyze neuron activations
    print(f"\nStep 1: Analyzing neuron activations...")
    profiles = analyze_neurons(
        model, calibration_ids, device,
        shared_threshold=shared_threshold,
        max_samples=max_samples,
    )
    
    # Step 2: Partition neurons and replace FFN layers
    print(f"\nStep 2: Partitioning neurons and building sparse FFNs...")
    ffn_layers = detect_ffn_layers(model)
    
    total_original = 0
    total_active = 0
    
    for profile, info in zip(profiles, ffn_layers):
        partition = partition_neurons(profile, n_experts=n_experts)
        
        # Get original weights
        mlp = info["mlp"]
        block = info["block"]
        is_gpt2 = hasattr(mlp, "c_fc")
        
        if is_gpt2:
            W1 = mlp.c_fc.weight.detach()
            W2 = mlp.c_proj.weight.detach()
            b1 = mlp.c_fc.bias.detach() if mlp.c_fc.bias is not None else None
            b2 = mlp.c_proj.bias.detach() if mlp.c_proj.bias is not None else None
        else:
            W1 = mlp.up_proj.weight.detach()
            W2 = mlp.down_proj.weight.detach()
            b1 = None
            b2 = None
        
        # Build sparse FFN
        sparse_ffn = SparseFFN(
            partition=partition,
            W1_full=W1,
            W2_full=W2,
            bias1=b1,
            bias2=b2,
            act_fn=info["act_fn"],
            top_k=top_k,
            is_gpt2=is_gpt2,
        ).to(device)
        
        # Initialize router from calibration data
        # Collect per-expert input centroids
        input_centroids = _compute_input_centroids(
            model, info, partition, calibration_ids, device
        )
        if input_centroids is not None:
            sparse_ffn.init_router_from_centroids(input_centroids)
        
        # Replace the MLP in the model
        if is_gpt2:
            block.mlp = sparse_ffn
        else:
            block.mlp = sparse_ffn
        
        # Stats
        n_original = profile.d_ff
        n_active = partition.n_shared + (top_k * (profile.d_ff - partition.n_shared) // n_experts)
        total_original += n_original
        total_active += n_active
        
        n_routed = len(partition.routed_indices)
        print(f"    Layer {profile.layer_idx}: {n_original} → "
              f"{partition.n_shared} shared + {n_routed} routed "
              f"(~{n_active} active/token, {100*n_active/n_original:.0f}%)")
    
    elapsed = time.time() - t0
    ratio = total_active / max(total_original, 1)
    
    print(f"\n  Conversion complete in {elapsed:.1f}s")
    print(f"  Total neurons: {total_original} → ~{total_active} active/token ({ratio:.0%})")
    print(f"  Effective activation ratio: {ratio:.0%}")
    
    return model


@torch.no_grad()
def _compute_input_centroids(model, info, partition, cal_ids, device, batch_size=4):
    """Compute mean input vector for each expert's neurons."""
    if partition.n_experts == 0:
        return None
    
    # Capture MLP inputs
    captured = []
    mlp = info["mlp"]
    
    # Skip if already converted
    if isinstance(mlp, SparseFFN):
        return None
    
    target = mlp.c_fc if hasattr(mlp, "c_fc") else getattr(mlp, "up_proj", None)
    if target is None:
        return None
    
    def hook(module, inp, out):
        x = inp[0] if isinstance(inp, tuple) else inp
        captured.append(x.detach().reshape(-1, x.shape[-1]).cpu())
    
    h = target.register_forward_hook(hook)
    for i in range(0, min(len(cal_ids), 8), batch_size):
        model(cal_ids[i:i+batch_size].to(device))
    h.remove()
    
    if not captured:
        return None
    
    inputs = torch.cat(captured, dim=0)[:2048].float()
    
    # Get activation pattern to assign inputs to experts
    W1 = target.weight.detach().cpu().float()
    if W1.shape[0] < W1.shape[1]:  # Conv1D: [d_model, d_ff]
        hidden = inputs @ W1
    else:
        hidden = inputs @ W1.T
    
    activated = (hidden > 0).numpy()
    
    # For each expert, find which inputs activated its neurons most
    centroids = torch.zeros(partition.n_experts, inputs.shape[1])
    for k in range(partition.n_experts):
        expert_neurons = partition.neurons_per_expert[k]
        if len(expert_neurons) == 0:
            continue
        # Average activation of this expert's neurons per input
        expert_act = activated[:, expert_neurons].mean(axis=1)  # [n_inputs]
        # Weighted centroid: inputs weighted by how much they use this expert
        weights = torch.tensor(expert_act, dtype=torch.float32)
        if weights.sum() > 0:
            centroids[k] = (inputs * weights.unsqueeze(1)).sum(0) / weights.sum()
    
    return centroids
