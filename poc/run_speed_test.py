"""Pure speed benchmark: Dense GPT-2 vs WASP GPT-2 (with torch.compile).

No KD, no quality measurement -- just raw inference speed comparison.
Uses the SVD-initialized WASP model (quality doesn't matter for speed testing).

Usage:
    python -u poc/run_speed_test.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from wasp_runtime.converter import convert_gpt2_to_wasp
from wasp_runtime.inference import WASPConvertedGPT2


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def benchmark_model(model, device, label, seq_lens=[32, 64, 128, 256, 512],
                    n_warmup=5, n_runs=30):
    """Measure tokens/sec at different sequence lengths."""
    model.eval()
    results = {}

    for seq_len in seq_lens:
        x = torch.randint(0, 50257, (1, seq_len), device=device)

        # Warmup
        for _ in range(n_warmup):
            with torch.no_grad():
                model(x)
        sync(device)

        # Benchmark
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            with torch.no_grad():
                model(x)
            sync(device)
            times.append(time.perf_counter() - t0)

        avg_ms = sum(times) / len(times) * 1000
        tok_per_sec = seq_len / (sum(times) / len(times))
        results[seq_len] = {"ms": avg_ms, "tok_s": tok_per_sec}

    return results


def try_compile(model, device):
    """Try torch.compile, fall back gracefully if not supported."""
    if device.type == "mps":
        print("  torch.compile: skipped (MPS backend has dynamic shape bugs)")
        return model
    try:
        x = torch.randint(0, 50257, (1, 32), device=device)
        compiled = torch.compile(model, mode="reduce-overhead")
        with torch.no_grad():
            compiled(x)
            compiled(x)
        sync(device)
        print("  torch.compile: SUCCESS")
        return compiled
    except Exception as e:
        print(f"  torch.compile: FAILED ({e})")
        print("  Falling back to eager mode")
        return model


def count_ffn_params(model):
    """Count FFN-specific parameters."""
    total = 0
    for name, p in model.named_parameters():
        if "mlp" in name or "ffn" in name or "wasp" in name:
            total += p.numel()
    return total


def main():
    device = get_device()
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()}")
    print()

    # --- Load Dense GPT-2 ---
    from transformers import GPT2LMHeadModel
    from copy import deepcopy

    print("Loading GPT-2 Small...")
    dense_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    dense_params = sum(p.numel() for p in dense_model.parameters())
    dense_ffn_params = count_ffn_params(dense_model)
    print(f"  Total params: {dense_params:,}")
    print(f"  FFN params:   {dense_ffn_params:,}")

    # --- Convert to WASP (SVD only, no KD -- speed test doesn't need quality) ---
    print("\nConverting to WASP (SVD init, no KD)...")
    from datasets import load_dataset
    import tiktoken

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n".join(row for row in ds["text"] if row.strip())
    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode(text, disallowed_special=())[:8192]
    cal_ids = torch.tensor(tokens[:8192], dtype=torch.long).view(32, 256)

    student = deepcopy(dense_model)
    wasp_layers = convert_gpt2_to_wasp(
        student, cal_ids,
        rank=256, n_experts=1024, grid_size=32, d_key=32,
        max_samples=2048, kd_steps=0, device=device,
    )
    wasp_model = WASPConvertedGPT2(student, wasp_layers, device)
    wasp_model.eval()

    wasp_ffn_params = sum(
        sum(p.numel() for p in ffn.parameters())
        for ffn in wasp_model.wasp_ffns
    )
    print(f"  WASP FFN params: {wasp_ffn_params:,}")
    print(f"  FFN reduction:   {100*(1-wasp_ffn_params/dense_ffn_params):.1f}%")

    # --- Try torch.compile ---
    print("\nApplying torch.compile...")
    print("  Dense model:")
    dense_compiled = try_compile(dense_model, device)
    print("  WASP model:")
    wasp_compiled = try_compile(wasp_model, device)

    # --- Speed Benchmark ---
    seq_lens = [32, 64, 128, 256]

    print(f"\n{'='*70}")
    print("SPEED BENCHMARK")
    print(f"{'='*70}")

    print("\n  Dense GPT-2 (eager):")
    dense_eager = benchmark_model(dense_model, device, "Dense-eager", seq_lens)
    for sl, r in dense_eager.items():
        print(f"    seq={sl:4d}: {r['ms']:7.1f} ms  {r['tok_s']:8.0f} tok/s")

    print("\n  WASP GPT-2 (eager):")
    wasp_eager = benchmark_model(wasp_model, device, "WASP-eager", seq_lens)
    for sl, r in wasp_eager.items():
        print(f"    seq={sl:4d}: {r['ms']:7.1f} ms  {r['tok_s']:8.0f} tok/s")

    if dense_compiled is not dense_model:
        print("\n  Dense GPT-2 (compiled):")
        dense_comp = benchmark_model(dense_compiled, device, "Dense-compiled", seq_lens)
        for sl, r in dense_comp.items():
            print(f"    seq={sl:4d}: {r['ms']:7.1f} ms  {r['tok_s']:8.0f} tok/s")
    else:
        dense_comp = dense_eager

    if wasp_compiled is not wasp_model:
        print("\n  WASP GPT-2 (compiled):")
        wasp_comp = benchmark_model(wasp_compiled, device, "WASP-compiled", seq_lens)
        for sl, r in wasp_comp.items():
            print(f"    seq={sl:4d}: {r['ms']:7.1f} ms  {r['tok_s']:8.0f} tok/s")
    else:
        wasp_comp = wasp_eager

    # --- Comparison Table ---
    print(f"\n{'='*70}")
    print("COMPARISON TABLE")
    print(f"{'='*70}")
    print(f"  {'Seq Len':>7} | {'Dense (tok/s)':>14} | {'WASP (tok/s)':>14} | {'Speedup':>8}")
    print(f"  {'-'*50}")
    for sl in seq_lens:
        d = dense_comp[sl]["tok_s"] if sl in dense_comp else dense_eager[sl]["tok_s"]
        w = wasp_comp[sl]["tok_s"] if sl in wasp_comp else wasp_eager[sl]["tok_s"]
        ratio = w / max(d, 1)
        print(f"  {sl:>7} | {d:>14.0f} | {w:>14.0f} | {ratio:>7.2f}x")

    print(f"\n  FFN Params: {dense_ffn_params:,} (dense) vs {wasp_ffn_params:,} (WASP)")
    print(f"  FFN Reduction: {100*(1-wasp_ffn_params/dense_ffn_params):.1f}%")

    if any(wasp_comp.get(sl, wasp_eager[sl])["tok_s"] > dense_comp.get(sl, dense_eager[sl])["tok_s"]
           for sl in seq_lens):
        print(f"\n  WASP is FASTER at some sequence lengths!")
    else:
        print(f"\n  WASP is slower (expected without custom CUDA kernels)")
        print(f"  The structural advantage (fewer params) will show at larger model sizes")


if __name__ == "__main__":
    main()
