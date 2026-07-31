"""Neuron Activation Analyzer: profiles FFN neurons to classify shared vs routed.

Step 1 of WASP-CMoE conversion. Runs calibration data through the dense model
and records per-neuron activation frequencies and co-activation patterns.

A neuron that fires >threshold% of the time is "shared" (always active).
Remaining neurons are "routed" (conditionally activated).
"""

import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass


@dataclass
class NeuronProfile:
    """Per-layer neuron activation analysis."""
    layer_idx: int
    d_model: int
    d_ff: int
    activation_freq: np.ndarray     # [d_ff] -- how often each neuron fires (0-1)
    activation_matrix: np.ndarray   # [n_samples, d_ff] -- binary activation per sample
    shared_mask: np.ndarray         # [d_ff] bool -- True = shared (always active)
    routed_mask: np.ndarray         # [d_ff] bool -- True = routed
    n_shared: int
    n_routed: int


def detect_ffn_layers(model) -> list[dict]:
    """Auto-detect FFN layers in any transformer model.
    
    Supports: GPT-2, Llama, Mistral, Phi, Qwen, Gemma, generic.
    Returns list of {layer_idx, up_proj, down_proj, gate_proj, act_fn, mlp_module}
    """
    layers = []
    
    # GPT-2 style: transformer.h[i].mlp.c_fc / c_proj
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        for i, block in enumerate(model.transformer.h):
            if hasattr(block, "mlp"):
                mlp = block.mlp
                if hasattr(mlp, "c_fc"):
                    layers.append({
                        "layer_idx": i,
                        "up_proj": mlp.c_fc,
                        "down_proj": mlp.c_proj,
                        "gate_proj": None,
                        "act_fn": "gelu",
                        "mlp": mlp,
                        "block": block,
                    })
    
    # Llama/Mistral/Qwen style: model.layers[i].mlp.up_proj / down_proj / gate_proj
    if not layers:
        model_core = getattr(model, "model", model)
        layer_list = getattr(model_core, "layers", None)
        if layer_list is not None:
            for i, block in enumerate(layer_list):
                if hasattr(block, "mlp"):
                    mlp = block.mlp
                    up = getattr(mlp, "up_proj", None)
                    down = getattr(mlp, "down_proj", None)
                    gate = getattr(mlp, "gate_proj", None)
                    if up is not None and down is not None:
                        layers.append({
                            "layer_idx": i,
                            "up_proj": up,
                            "down_proj": down,
                            "gate_proj": gate,
                            "act_fn": "silu",
                            "mlp": mlp,
                            "block": block,
                        })
    
    return layers


@torch.no_grad()
def analyze_neurons(
    model: nn.Module,
    calibration_ids: torch.Tensor,
    device: torch.device,
    shared_threshold: float = 0.8,
    max_samples: int = 4096,
    batch_size: int = 4,
) -> list[NeuronProfile]:
    """Profile neuron activations across all FFN layers.
    
    Args:
        model: any transformer model
        calibration_ids: [n_seqs, seq_len] token ids
        device: compute device
        shared_threshold: neurons active > this fraction → shared (default 80%)
        max_samples: max tokens to profile
    Returns:
        list of NeuronProfile, one per FFN layer
    """
    model.eval().to(device)
    ffn_layers = detect_ffn_layers(model)
    
    if not ffn_layers:
        raise ValueError("Could not detect FFN layers. Supported: GPT-2, Llama, Mistral")
    
    print(f"  Found {len(ffn_layers)} FFN layers ({ffn_layers[0]['act_fn']} activation)")
    
    # Register hooks to capture post-activation values
    captures = {info["layer_idx"]: [] for info in ffn_layers}
    hooks = []
    
    for info in ffn_layers:
        idx = info["layer_idx"]
        up_proj = info["up_proj"]
        
        def make_hook(layer_idx):
            def hook(module, inp, out):
                # Capture activation MAGNITUDE, not just sign
                # For GELU/SiLU: use absolute value as activity measure
                # A neuron is "active" if |output| > median of all neurons in that sample
                vals = out.detach().float().reshape(-1, out.shape[-1])
                # Per-sample median threshold: neurons above median are "active"
                medians = vals.abs().median(dim=-1, keepdim=True).values
                activated = (vals.abs() > medians).cpu()
                captures[layer_idx].append(activated)
            return hook
        
        hooks.append(up_proj.register_forward_hook(make_hook(idx)))
    
    # Run calibration
    total_tokens = 0
    for i in range(0, len(calibration_ids), batch_size):
        if total_tokens >= max_samples:
            break
        batch = calibration_ids[i:i + batch_size].to(device)
        model(batch)
        total_tokens += batch.numel()
    
    # Remove hooks
    for h in hooks:
        h.remove()
    
    # Build profiles
    profiles = []
    for info in ffn_layers:
        idx = info["layer_idx"]
        if not captures[idx]:
            continue
        
        act_matrix = torch.cat(captures[idx], dim=0)[:max_samples].numpy()
        n_samples, d_ff = act_matrix.shape
        
        # Activation frequency per neuron
        act_freq = act_matrix.mean(axis=0)  # [d_ff], range 0-1
        
        # Classify: shared if active > threshold
        shared_mask = act_freq >= shared_threshold
        routed_mask = ~shared_mask
        
        d_model = info["up_proj"].weight.shape[1] if hasattr(info["up_proj"].weight, "shape") else info["up_proj"].in_features
        
        profile = NeuronProfile(
            layer_idx=idx,
            d_model=d_model,
            d_ff=d_ff,
            activation_freq=act_freq,
            activation_matrix=act_matrix,
            shared_mask=shared_mask,
            routed_mask=routed_mask,
            n_shared=int(shared_mask.sum()),
            n_routed=int(routed_mask.sum()),
        )
        profiles.append(profile)
        
        print(f"    Layer {idx}: {d_ff} neurons → "
              f"{profile.n_shared} shared ({100*profile.n_shared/d_ff:.0f}%) + "
              f"{profile.n_routed} routed ({100*profile.n_routed/d_ff:.0f}%)")
    
    return profiles
