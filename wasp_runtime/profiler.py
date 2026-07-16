"""Activation profiler: collect statistics from a dense model on calibration data.

Step 1 of the conversion pipeline. Runs the dense model on a calibration set
and captures intermediate FFN activations to guide the decomposition.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional
from dataclasses import dataclass


@dataclass
class LayerProfile:
    """Activation statistics for a single FFN layer."""
    layer_idx: int
    input_mean: torch.Tensor     # [d_model]
    input_covariance: torch.Tensor  # [d_model, d_model] -- KLT covariance
    hidden_activations: torch.Tensor  # [n_samples, d_ff] -- intermediate activations
    n_samples: int


class DenseModelProfiler:
    """Profile a HuggingFace transformer's FFN layers on calibration data."""

    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self._hooks = []
        self._captures = {}

    def _find_ffn_layers(self) -> list[tuple[int, nn.Module, nn.Module]]:
        """Find FFN up-proj and down-proj layers in the model."""
        layers = []

        # GPT-2 style: transformer.h[i].mlp.c_fc / c_proj
        if hasattr(self.model, "transformer"):
            for i, block in enumerate(self.model.transformer.h):
                if hasattr(block, "mlp"):
                    mlp = block.mlp
                    up = getattr(mlp, "c_fc", None)
                    down = getattr(mlp, "c_proj", None)
                    if up is not None and down is not None:
                        layers.append((i, up, down))

        # Llama/Mistral style: model.layers[i].mlp.gate_proj / up_proj / down_proj
        if not layers and hasattr(self.model, "model"):
            for i, block in enumerate(self.model.model.layers):
                if hasattr(block, "mlp"):
                    mlp = block.mlp
                    up = getattr(mlp, "up_proj", None) or getattr(mlp, "gate_proj", None)
                    down = getattr(mlp, "down_proj", None)
                    if up is not None and down is not None:
                        layers.append((i, up, down))

        return layers

    @torch.no_grad()
    def profile(
        self,
        input_ids: torch.Tensor,
        max_samples: int = 4096,
    ) -> list[LayerProfile]:
        """Run calibration and collect activation statistics.

        Args:
            input_ids: [n_sequences, seq_len] calibration token ids
            max_samples: max tokens to profile (for memory)
        Returns:
            list of LayerProfile, one per FFN layer
        """
        ffn_layers = self._find_ffn_layers()
        if not ffn_layers:
            raise ValueError("Could not find FFN layers. Supported: GPT-2, Llama/Mistral")

        print(f"  Found {len(ffn_layers)} FFN layers to profile")

        # Register hooks to capture FFN inputs and hidden activations
        captures = {i: {"inputs": [], "hiddens": []} for i, _, _ in ffn_layers}

        hooks = []
        for layer_idx, up_proj, down_proj in ffn_layers:
            def make_input_hook(idx):
                def hook(module, inp, out):
                    x = inp[0] if isinstance(inp, tuple) else inp
                    # Flatten batch and seq dims
                    flat = x.detach().reshape(-1, x.shape[-1]).cpu()
                    captures[idx]["inputs"].append(flat)
                return hook

            def make_hidden_hook(idx):
                def hook(module, inp, out):
                    h = out.detach().reshape(-1, out.shape[-1]).cpu()
                    captures[idx]["hiddens"].append(h)
                return hook

            hooks.append(up_proj.register_forward_hook(make_input_hook(layer_idx)))
            hooks.append(up_proj.register_forward_hook(make_hidden_hook(layer_idx)))

        # Run calibration
        self.model.eval()
        total_tokens = 0
        batch_size = 4

        for i in range(0, len(input_ids), batch_size):
            if total_tokens >= max_samples:
                break
            batch = input_ids[i:i + batch_size].to(self.device)
            self.model(batch)
            total_tokens += batch.numel()

        # Remove hooks
        for h in hooks:
            h.remove()

        # Build profiles
        profiles = []
        for layer_idx, up_proj, down_proj in ffn_layers:
            cap = captures[layer_idx]
            inputs = torch.cat(cap["inputs"], dim=0)[:max_samples]
            hiddens = torch.cat(cap["hiddens"], dim=0)[:max_samples]

            # KLT covariance matrix
            mean = inputs.mean(dim=0)
            centered = inputs - mean
            cov = (centered.T @ centered) / max(len(centered) - 1, 1)

            profiles.append(LayerProfile(
                layer_idx=layer_idx,
                input_mean=mean,
                input_covariance=cov,
                hidden_activations=hiddens,
                n_samples=len(inputs),
            ))
            print(f"  Layer {layer_idx}: {len(inputs)} samples, "
                  f"input_dim={inputs.shape[1]}, hidden_dim={hiddens.shape[1]}")

        return profiles
