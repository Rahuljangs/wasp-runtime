"""WASP Converter: end-to-end dense model to WASP format conversion.

Orchestrates profiling, decomposition, and assembly into a runnable WASP model.
"""

import sys
import os
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn

from wasp_runtime.profiler import DenseModelProfiler
from wasp_runtime.decomposer import FFNDecomposer, WASPLayerParams


@torch.no_grad()
def convert_gpt2_to_wasp(
    model: nn.Module,
    calibration_ids: torch.Tensor,
    rank: int = 64,
    n_experts: int = 4096,
    grid_size: int = 64,
    d_key: int = 32,
    max_samples: int = 4096,
    device: torch.device = torch.device("cpu"),
) -> list[WASPLayerParams]:
    """Convert a GPT-2 model's FFN layers to WASP format.

    Args:
        model: HuggingFace GPT2LMHeadModel
        calibration_ids: [n_seqs, seq_len] token ids for profiling
        rank: WASP signature rank
        n_experts: number of expert signatures per layer
        grid_size: PKM grid dimension (n_experts = grid_size^2 for full grid)
        d_key: routing key dimension
        max_samples: max calibration tokens
        device: compute device

    Returns:
        list of WASPLayerParams, one per FFN layer
    """
    model = model.to(device).eval()

    print("Step 1/3: Profiling activations...")
    t0 = time.time()
    profiler = DenseModelProfiler(model, device)
    profiles = profiler.profile(calibration_ids, max_samples=max_samples)
    print(f"  Profiling done in {time.time()-t0:.1f}s ({len(profiles)} layers)\n")

    print("Step 2/3: Decomposing FFN layers...")
    decomposer = FFNDecomposer(
        rank=rank, n_experts=n_experts,
        grid_size=grid_size, d_key=d_key,
    )

    wasp_layers = []
    for profile in profiles:
        t0 = time.time()

        # Get the dense weights
        block = model.transformer.h[profile.layer_idx]
        mlp = block.mlp

        # GPT-2: c_fc.weight is [d_ff, d_model], c_proj.weight is [d_model, d_ff]
        W1 = mlp.c_fc.weight.detach().cpu()    # [d_ff, d_model]
        W2 = mlp.c_proj.weight.detach().cpu()   # [d_model, d_ff]

        wasp_params = decomposer.decompose(W1, W2, profile)

        elapsed = time.time() - t0
        print(f"  Layer {profile.layer_idx}: rank={rank}, experts={n_experts}, "
              f"error={wasp_params.reconstruction_error:.4f}, {elapsed:.1f}s")

        wasp_layers.append(wasp_params)

    print(f"\nStep 3/3: Summary")
    errors = [w.reconstruction_error for w in wasp_layers]
    print(f"  Layers converted: {len(wasp_layers)}")
    print(f"  Mean reconstruction error: {sum(errors)/len(errors):.4f}")
    print(f"  Max reconstruction error:  {max(errors):.4f}")

    # Memory comparison
    d_model = profiles[0].input_covariance.shape[0]
    d_ff = profiles[0].hidden_activations.shape[1]
    n_layers = len(wasp_layers)

    dense_params = n_layers * (d_model * d_ff + d_ff * d_model)
    wasp_params_count = n_layers * (
        d_model * rank + rank * d_model +  # shared soma
        n_experts * rank * 2 +              # expert signatures
        grid_size * d_key * 2               # router keys
    )
    active_per_token = n_layers * (
        d_model * rank + rank * d_model +  # shared soma (always loaded)
        8 * rank * 2                        # ~8 active experts
    )

    print(f"\n  Dense FFN params:     {dense_params:>12,}")
    print(f"  WASP FFN params:      {wasp_params_count:>12,}")
    print(f"  Active per token:     {active_per_token:>12,}")
    print(f"  Bandwidth reduction:  {100*(1-active_per_token/dense_params):.1f}%")

    return wasp_layers
