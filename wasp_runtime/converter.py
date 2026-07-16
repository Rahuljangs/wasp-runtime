"""WASP Converter v2: dense model to WASP with Knowledge Distillation.

Pipeline:
1. Profile activations on calibration data
2. Decompose each FFN via high-rank SVD + identity expert init
3. Fine-tune expert signatures via KD to match dense outputs
4. Build runnable WASP model
"""

import sys
import os
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn

from wasp_runtime.profiler import DenseModelProfiler
from wasp_runtime.decomposer import FFNDecomposer, KnowledgeDistiller, WASPLayerParams


def convert_gpt2_to_wasp(
    model: nn.Module,
    calibration_ids: torch.Tensor,
    rank: int = 256,
    n_experts: int = 1024,
    grid_size: int = 32,
    d_key: int = 32,
    max_samples: int = 4096,
    kd_steps: int = 500,
    kd_lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
) -> list[WASPLayerParams]:
    """Convert GPT-2 FFN layers to WASP format with KD fine-tuning."""

    model = model.to(device).eval()

    # Step 1: Profile
    print("Step 1/4: Profiling activations...")
    t0 = time.time()
    profiler = DenseModelProfiler(model, device)
    profiles = profiler.profile(calibration_ids, max_samples=max_samples)
    print(f"  Done in {time.time()-t0:.1f}s\n")

    # Step 2: Decompose
    print("Step 2/4: Decomposing FFN layers (rank={})...".format(rank))
    decomposer = FFNDecomposer(rank=rank, n_experts=n_experts,
                               grid_size=grid_size, d_key=d_key)

    wasp_layers = []
    for profile in profiles:
        t0 = time.time()
        block = model.transformer.h[profile.layer_idx]
        mlp = block.mlp

        W1 = mlp.c_fc.weight.detach().cpu()
        W2 = mlp.c_proj.weight.detach().cpu()
        b1 = mlp.c_fc.bias.detach().cpu() if mlp.c_fc.bias is not None else None
        b2 = mlp.c_proj.bias.detach().cpu() if mlp.c_proj.bias is not None else None

        params = decomposer.decompose(W1, W2, profile, bias1=b1, bias2=b2)
        print(f"  Layer {profile.layer_idx}: base_error={params.base_error:.4f}, "
              f"{time.time()-t0:.1f}s")
        wasp_layers.append(params)

    # Step 3: Knowledge Distillation
    if kd_steps > 0:
        print(f"\nStep 3/4: Knowledge Distillation ({kd_steps} steps/layer)...")
        distiller = KnowledgeDistiller(lr=kd_lr, n_steps=kd_steps)

        # Collect dense FFN inputs/outputs
        print("  Collecting dense model targets...")
        layer_data = distiller._collect_dense_targets(model, calibration_ids, device)

        for wl in wasp_layers:
            i = wl.layer_idx
            print(f"  Layer {i}:")
            torch.cuda.empty_cache() if device.type == "cuda" else None

            wl = distiller.distill_layer(
                wl,
                layer_data[i]["inputs"],
                layer_data[i]["outputs"],
                device,
            )
            wasp_layers[i] = wl
    else:
        print("\nStep 3/4: Skipping KD (kd_steps=0)")

    # Step 4: Summary
    print(f"\nStep 4/4: Summary")
    d_model = profiles[0].input_covariance.shape[0]
    d_ff = profiles[0].hidden_activations.shape[1]
    n_layers = len(wasp_layers)

    dense_ffn = n_layers * (d_model * d_ff * 2)  # W1 + W2
    wasp_ffn = n_layers * (d_model * rank * 2 + n_experts * rank * 2 +
                           grid_size * d_key * 2 + d_model * d_key * 2)
    active = n_layers * (d_model * rank * 2 + 8 * rank * 2)

    print(f"  Dense FFN:   {dense_ffn:>12,} params")
    print(f"  WASP FFN:    {wasp_ffn:>12,} params")
    print(f"  Active/tok:  {active:>12,} params")
    print(f"  Reduction:   {100*(1-active/dense_ffn):.1f}%")

    return wasp_layers
