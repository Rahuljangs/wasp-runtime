"""WASP-CMoE full test: convert GPT-2, measure quality + speed.

Tests at 75%, 50%, 25% activation ratios.
No training required -- conversion in minutes.

Usage:
    python -u poc/run_cmoe_test.py
"""

import sys
import os
import time
import math
from copy import deepcopy

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F
import tiktoken

from wasp_runtime.cmoe_converter import convert_to_sparse


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync(d):
    if d.type == "cuda": torch.cuda.synchronize()
    elif d.type == "mps": torch.mps.synchronize()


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


@torch.no_grad()
def measure_speed(model, device, seq_len=128, n_runs=20):
    model.eval()
    x = torch.randint(0, 50257, (1, seq_len), device=device)
    for _ in range(3):
        model(x)
    sync(device)

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model(x)
        sync(device)
        times.append(time.perf_counter() - t0)
    avg = sum(times) / len(times)
    return seq_len / avg


def generate_text(model, device, prompt="The capital of France is",
                  max_tokens=30, temperature=0.3):
    enc = tiktoken.get_encoding("gpt2")
    ids = torch.tensor([enc.encode(prompt, disallowed_special=())],
                       device=device)
    model.eval()
    for _ in range(max_tokens):
        with torch.no_grad():
            out = model(ids[:, -512:])
            logits = out.logits if hasattr(out, "logits") else out[0]
            logits = logits[:, -1, :] / temperature
            next_id = torch.multinomial(F.softmax(logits, -1), 1)
            ids = torch.cat([ids, next_id], dim=-1)
    return enc.decode(ids[0].tolist())


def main():
    device = get_device()
    print(f"Device: {device}\n")

    from transformers import GPT2LMHeadModel

    # --- Prepare ---
    print("Loading GPT-2...")
    teacher = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()

    print("Preparing data...")
    test_data = prepare_data("test", max_tokens=50000)
    cal_data = prepare_data("train", max_tokens=16384)
    cal_ids = cal_data[:64]

    # --- Dense baseline ---
    print("\n" + "=" * 60)
    print("DENSE BASELINE")
    print("=" * 60)
    dense_ppl = measure_ppl(teacher, test_data, device)
    dense_speed = measure_speed(teacher, device)
    print(f"  PPL: {dense_ppl:.2f}")
    print(f"  Speed: {dense_speed:.0f} tok/s")
    text = generate_text(teacher, device)
    print(f"  Gen: \"{text[:120]}\"")

    # --- Test at different activation ratios ---
    configs = [
        {"name": "75% active", "shared_threshold": 0.95, "n_experts": 4, "top_k": 2},
        {"name": "50% active", "shared_threshold": 0.80, "n_experts": 8, "top_k": 2},
        {"name": "25% active", "shared_threshold": 0.60, "n_experts": 16, "top_k": 2},
    ]

    results = [("Dense (baseline)", dense_ppl, dense_speed, 0)]

    for cfg in configs:
        print(f"\n{'='*60}")
        print(f"WASP-CMoE: {cfg['name']}")
        print(f"{'='*60}")

        student = deepcopy(teacher).to(device)
        t0 = time.time()

        student = convert_to_sparse(
            student, cal_ids, device,
            shared_threshold=cfg["shared_threshold"],
            n_experts=cfg["n_experts"],
            top_k=cfg["top_k"],
            max_samples=4096,
        )

        convert_time = time.time() - t0

        ppl = measure_ppl(student, test_data, device)
        speed = measure_speed(student, device)
        text = generate_text(student, device)

        print(f"\n  PPL: {ppl:.2f} ({ppl/dense_ppl:.2f}x)")
        print(f"  Speed: {speed:.0f} tok/s ({speed/dense_speed:.2f}x)")
        print(f"  Conversion time: {convert_time:.1f}s")
        print(f"  Gen: \"{text[:120]}\"")

        results.append((cfg["name"], ppl, speed, convert_time))
        del student

    # --- Final comparison ---
    print(f"\n{'='*60}")
    print("FINAL COMPARISON")
    print(f"{'='*60}")
    print(f"\n  {'Config':<20} {'PPL':>8} {'Ratio':>8} {'Tok/s':>8} {'Speed':>8} {'Convert':>8}")
    print(f"  {'-'*62}")
    for name, ppl, speed, ct in results:
        ratio = ppl / dense_ppl
        speedup = speed / dense_speed
        ct_str = f"{ct:.0f}s" if ct > 0 else "-"
        print(f"  {name:<20} {ppl:>8.1f} {ratio:>7.2f}x {speed:>8.0f} {speedup:>7.2f}x {ct_str:>8}")

    print(f"\n  Key: Ratio = PPL relative to dense (1.0 = same quality)")
    print(f"       Speed = tokens/sec relative to dense (>1.0 = faster)")

    best_ppl = min(r[1] for r in results[1:])
    if best_ppl / dense_ppl < 1.1:
        print(f"\n  VERDICT: Near-lossless conversion achieved!")
    elif best_ppl / dense_ppl < 1.5:
        print(f"\n  VERDICT: Good quality retention with speedup")
    else:
        print(f"\n  VERDICT: Quality needs improvement")


if __name__ == "__main__":
    main()
