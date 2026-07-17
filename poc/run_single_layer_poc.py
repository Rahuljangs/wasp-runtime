"""Single-layer conversion PoC: convert ONLY layer 11 to WASP, keep rest dense.

This isolates whether KD can recover one layer's quality with enough steps.
If one layer works, all 12 will work with end-to-end KD.

Usage:
    python -u poc/run_single_layer_poc.py
"""

import sys
import os
import time
import math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def prepare_data(split, max_tokens, seq_len=128):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n".join(row for row in ds["text"] if row.strip())
    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode(text, disallowed_special=())[:max_tokens]
    n = len(tokens) // seq_len
    return torch.tensor(tokens[:n * seq_len], dtype=torch.long).view(n, seq_len)


@torch.no_grad()
def measure_ppl(model, data, device, batch_size=8):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for i in range(0, len(data), batch_size):
        batch = data[i:i + batch_size].to(device)
        x, y = batch[:, :-1], batch[:, 1:]
        out = model(x)
        logits = out.logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               y.reshape(-1), reduction="sum")
        total_loss += loss.float().item()
        total_tokens += y.numel()
    return math.exp(min(total_loss / total_tokens, 100))


def convert_single_layer(model, layer_idx, cal_ids, device, rank=256):
    """Convert one FFN layer to WASP, return as a module."""
    from wasp_runtime.profiler import DenseModelProfiler, LayerProfile
    from wasp_runtime.decomposer import FFNDecomposer, WASPLayerParams
    from wasp_runtime.inference import WASPInferenceFFN, WASPMLPWrapper

    # Profile just this layer
    profiler = DenseModelProfiler(model, device)
    profiles = profiler.profile(cal_ids, max_samples=2048)
    profile = profiles[layer_idx]

    # Decompose
    block = model.transformer.h[layer_idx]
    mlp = block.mlp
    W1 = mlp.c_fc.weight.detach().cpu()
    W2 = mlp.c_proj.weight.detach().cpu()
    b1 = mlp.c_fc.bias.detach().cpu() if mlp.c_fc.bias is not None else None
    b2 = mlp.c_proj.bias.detach().cpu() if mlp.c_proj.bias is not None else None

    decomposer = FFNDecomposer(rank=rank, n_experts=1024, grid_size=32, d_key=32)
    wasp_params = decomposer.decompose(W1, W2, profile, bias1=b1, bias2=b2)

    # Move to device and create inference module
    for attr in ["W_down", "W_up", "D", "U", "router_keys_row", "router_keys_col",
                 "W_route_row", "W_route_col"]:
        setattr(wasp_params, attr, getattr(wasp_params, attr).to(device))
    if wasp_params.bias is not None:
        wasp_params.bias = wasp_params.bias.to(device)

    wasp_ffn = WASPInferenceFFN(wasp_params).to(device)

    # Replace ONLY this layer's MLP
    original_mlp = block.mlp
    block.mlp = WASPMLPWrapper(wasp_ffn, original_mlp)

    return wasp_ffn, wasp_params


def distill_single_layer(
    teacher_model, student_model, wasp_ffn, layer_idx,
    train_data, device, n_steps=20000, batch_size=4, lr=1e-3,
):
    """End-to-end KD but only training one WASP layer's parameters."""

    teacher_model.eval()
    student_model.train()

    # Only train the WASP FFN parameters
    trainable = list(wasp_ffn.parameters())
    for p in trainable:
        p.requires_grad_(True)

    # Freeze everything else
    for p in student_model.parameters():
        p.requires_grad_(False)
    for p in trainable:
        p.requires_grad_(True)

    n_trainable = sum(p.numel() for p in trainable)
    print(f"  Trainable params: {n_trainable:,} (layer {layer_idx} WASP FFN only)")

    optimizer = torch.optim.Adam(trainable, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps, eta_min=lr/100)

    n_samples = len(train_data)
    best_loss = float("inf")
    t0 = time.time()

    for step in range(n_steps):
        idx = torch.randint(0, n_samples, (batch_size,))
        batch = train_data[idx].to(device)
        x = batch[:, :-1]

        with torch.no_grad():
            teacher_out = teacher_model(x)
            teacher_logits = teacher_out.logits
            teacher_probs = F.softmax(teacher_logits / 2.0, dim=-1)

        student_out = student_model(x)
        student_logits = student_out.logits
        student_log_probs = F.log_softmax(student_logits / 2.0, dim=-1)

        loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * 4.0

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        if loss.item() < best_loss:
            best_loss = loss.item()

        if step % 1000 == 0 or step == n_steps - 1:
            elapsed = time.time() - t0
            lr_now = scheduler.get_last_lr()[0]
            print(f"    Step {step:5d}/{n_steps}: "
                  f"loss={loss.item():.4f} best={best_loss:.4f} "
                  f"lr={lr_now:.2e} {elapsed:.0f}s")

    student_model.eval()


def main():
    device = get_device()
    print(f"Device: {device}\n")

    from transformers import GPT2LMHeadModel
    from copy import deepcopy

    # Load models
    print("Loading GPT-2...")
    teacher = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    student = deepcopy(teacher).to(device)

    # Data
    print("Preparing data...")
    train_data = prepare_data("train", max_tokens=200000, seq_len=128)
    test_data = prepare_data("test", max_tokens=50000, seq_len=128)

    # Baseline
    dense_ppl = measure_ppl(teacher, test_data, device)
    print(f"\nDense GPT-2 perplexity: {dense_ppl:.2f}")

    # Convert ONLY layer 11 (last layer)
    layer_idx = 11
    print(f"\nConverting layer {layer_idx} to WASP (rank=256, 1024 experts)...")
    cal_ids = train_data[:32].to(device)
    wasp_ffn, wasp_params = convert_single_layer(
        student, layer_idx, cal_ids, device, rank=256
    )

    pre_kd_ppl = measure_ppl(student, test_data, device)
    print(f"After conversion (no KD): {pre_kd_ppl:.2f}")
    print(f"Quality loss: {pre_kd_ppl/dense_ppl:.2f}x\n")

    # KD on just this one layer
    print(f"Knowledge Distillation (20K steps, layer {layer_idx} only)...")
    distill_single_layer(
        teacher, student, wasp_ffn, layer_idx,
        train_data, device,
        n_steps=20000, batch_size=4, lr=1e-3,
    )

    # Final measurement
    post_kd_ppl = measure_ppl(student, test_data, device)

    print(f"\n{'='*60}")
    print(f"RESULTS: Single Layer Conversion (Layer {layer_idx})")
    print(f"{'='*60}")
    print(f"  Dense GPT-2:              {dense_ppl:>8.2f} perplexity")
    print(f"  WASP (1 layer, pre-KD):   {pre_kd_ppl:>8.2f} perplexity ({pre_kd_ppl/dense_ppl:.2f}x)")
    print(f"  WASP (1 layer, post-KD):  {post_kd_ppl:>8.2f} perplexity ({post_kd_ppl/dense_ppl:.2f}x)")
    print(f"  Quality recovered:        {100*(1 - (post_kd_ppl-dense_ppl)/(pre_kd_ppl-dense_ppl)):.1f}%")

    if post_kd_ppl / dense_ppl < 1.1:
        print(f"\n  VERDICT: Near-perfect recovery (<10% degradation) -- CONVERSION WORKS!")
    elif post_kd_ppl / dense_ppl < 1.5:
        print(f"\n  VERDICT: Good recovery (<50% degradation) -- scalable to all layers")
    elif post_kd_ppl / dense_ppl < 2.0:
        print(f"\n  VERDICT: Partial recovery -- needs more steps or higher rank")
    else:
        print(f"\n  VERDICT: Insufficient recovery -- architecture change needed")


if __name__ == "__main__":
    main()
