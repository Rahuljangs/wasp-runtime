"""End-to-end distillation: train all WASP layers jointly to match dense logits.

This is the correct approach -- per-layer KD fails because errors compound.
End-to-end KD backprops through the entire model so all WASP layers learn
to cooperate.

Usage:
    python -u poc/run_e2e_distill.py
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

from wasp_runtime.converter import convert_gpt2_to_wasp
from wasp_runtime.inference import WASPConvertedGPT2


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device):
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
        logits = out.logits if hasattr(out, "logits") else out[0]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               y.reshape(-1), reduction="sum")
        total_loss += loss.float().item()
        total_tokens += y.numel()
    return math.exp(min(total_loss / total_tokens, 100))


def end_to_end_distill(
    teacher_model,
    student_model,
    train_data,
    device,
    n_steps=1000,
    batch_size=4,
    lr=1e-4,
    temperature=2.0,
):
    """Distill: minimize KL(teacher_logits || student_logits) end-to-end."""

    teacher_model.eval()
    student_model.train()

    # Only train WASP FFN parameters
    trainable = []
    for ffn in student_model.wasp_ffns:
        for p in ffn.parameters():
            p.requires_grad_(True)
            trainable.append(p)

    print(f"  Trainable params: {sum(p.numel() for p in trainable):,}")
    optimizer = torch.optim.Adam(trainable, lr=lr)

    n_samples = len(train_data)
    best_loss = float("inf")

    for step in range(n_steps):
        idx = torch.randint(0, n_samples, (batch_size,))
        batch = train_data[idx].to(device)
        x = batch[:, :-1]

        # Teacher forward (frozen)
        with torch.no_grad():
            teacher_out = teacher_model(x)
            teacher_logits = teacher_out.logits if hasattr(teacher_out, "logits") else teacher_out[0]
            teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)

        # Student forward
        student_out = student_model(x)
        student_logits = student_out.logits if hasattr(student_out, "logits") else student_out[0]
        student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)

        # KL divergence loss
        loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
        loss = loss * (temperature ** 2)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        if loss.item() < best_loss:
            best_loss = loss.item()

        if step % 100 == 0 or step == n_steps - 1:
            print(f"    Step {step:4d}/{n_steps}: "
                  f"kl_loss={loss.item():.4f} best={best_loss:.4f}")

    student_model.eval()
    return student_model


@torch.no_grad()
def measure_speed(model, device, seq_len=128, n_runs=20):
    model.eval()
    x = torch.randint(0, 50257, (1, seq_len), device=device)
    for _ in range(3):
        model(x)
    sync_device(device)

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model(x)
        sync_device(device)
        times.append(time.perf_counter() - t0)

    avg = sum(times) / len(times)
    return seq_len / avg  # tok/s


def main():
    device = get_device()
    print(f"Device: {device}\n")

    from transformers import GPT2LMHeadModel
    from copy import deepcopy

    # Load teacher (dense GPT-2)
    print("Loading GPT-2 (teacher)...")
    teacher = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()

    # Prepare data
    print("Preparing data...")
    train_data = prepare_data("train", max_tokens=100000, seq_len=128)
    test_data = prepare_data("test", max_tokens=30000, seq_len=128)
    cal_ids = train_data[:32]

    # Baseline
    print("\n--- Dense GPT-2 Baseline ---")
    dense_ppl = measure_ppl(teacher, test_data, device)
    dense_speed = measure_speed(teacher, device)
    print(f"  Perplexity: {dense_ppl:.2f}")
    print(f"  Speed: {dense_speed:.0f} tok/s")

    # Convert to WASP (SVD init, no per-layer KD)
    print("\n--- Converting to WASP (SVD init only) ---")
    student_base = deepcopy(teacher)
    wasp_layers = convert_gpt2_to_wasp(
        student_base, cal_ids,
        rank=512, n_experts=1024, grid_size=32, d_key=32,
        max_samples=2048, kd_steps=0, device=device,  # NO per-layer KD
    )

    wasp_model = WASPConvertedGPT2(student_base, wasp_layers, device)

    pre_kd_ppl = measure_ppl(wasp_model, test_data, device)
    print(f"  Pre-KD perplexity: {pre_kd_ppl:.2f}")

    # End-to-end distillation
    print("\n--- End-to-End Knowledge Distillation ---")
    wasp_model = end_to_end_distill(
        teacher, wasp_model, train_data, device,
        n_steps=2000, batch_size=4, lr=1e-4, temperature=2.0,
    )

    # Final evaluation
    print("\n--- Final Results ---")
    wasp_ppl = measure_ppl(wasp_model, test_data, device)
    wasp_speed = measure_speed(wasp_model, device)

    print(f"\n{'='*60}")
    print(f"COMPARISON")
    print(f"{'='*60}")
    print(f"  {'Metric':<20} {'Dense':>12} {'WASP':>12} {'Ratio':>10}")
    print(f"  {'-'*55}")
    print(f"  {'Perplexity':<20} {dense_ppl:>12.2f} {wasp_ppl:>12.2f} {wasp_ppl/dense_ppl:>9.2f}x")
    print(f"  {'Speed (tok/s)':<20} {dense_speed:>12.0f} {wasp_speed:>12.0f} {wasp_speed/dense_speed:>9.2f}x")
    print(f"  {'Pre-KD PPL':<20} {'':>12} {pre_kd_ppl:>12.2f}")

    if wasp_ppl / dense_ppl < 2.0:
        print(f"\n  RESULT: Quality within 2x of dense -- CONVERSION WORKS!")
    elif wasp_ppl / dense_ppl < 5.0:
        print(f"\n  RESULT: Quality within 5x -- promising, needs more KD")
    else:
        print(f"\n  RESULT: Quality gap too large -- needs architectural changes")


if __name__ == "__main__":
    main()
