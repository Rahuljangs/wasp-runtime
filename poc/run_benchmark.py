"""Full benchmark: convert GPT-2 to WASP, measure perplexity + speed + memory.

Usage:
    python -u poc/run_benchmark.py
"""

import sys
import os
import time
import math
import gc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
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


def prepare_data(split="test", max_tokens=50000, seq_len=256):
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n".join(row for row in ds["text"] if row.strip())
    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode(text, disallowed_special=())[:max_tokens]

    chunk_size = seq_len + 1
    n = len(tokens) // chunk_size
    data = torch.tensor(tokens[:n * chunk_size], dtype=torch.long).view(n, chunk_size)
    return data


@torch.no_grad()
def measure_perplexity(model, data, device, batch_size=8):
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for i in range(0, len(data), batch_size):
        batch = data[i:i + batch_size].to(device)
        x, y = batch[:, :-1], batch[:, 1:]
        outputs = model(x)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum"
        )
        total_loss += loss.float().item()
        total_tokens += y.numel()

    avg_loss = total_loss / total_tokens
    return avg_loss, math.exp(min(avg_loss, 100))


@torch.no_grad()
def measure_speed(model, device, seq_len=256, n_runs=20):
    """Measure inference throughput in tokens/sec."""
    model.eval()
    x = torch.randint(0, 50257, (1, seq_len), device=device)

    # Warmup
    for _ in range(3):
        model(x)
    sync_device(device)

    # Benchmark
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model(x)
        sync_device(device)
        times.append(time.perf_counter() - t0)

    avg = sum(times) / len(times)
    tok_per_sec = seq_len / avg
    return avg * 1000, tok_per_sec  # ms, tok/s


def measure_memory(model, device, seq_len=256):
    """Measure peak GPU memory during inference."""
    if device.type != "cuda":
        return 0, 0

    model.eval()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    gc.collect()

    mem_before = torch.cuda.memory_allocated() / 1e6

    x = torch.randint(0, 50257, (1, seq_len), device=device)
    with torch.no_grad():
        model(x)

    mem_peak = torch.cuda.max_memory_allocated() / 1e6
    return mem_before, mem_peak


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def main():
    device = get_device()
    print(f"Device: {device}")
    print()

    # --- Load Dense GPT-2 ---
    from transformers import GPT2LMHeadModel

    print("=" * 60)
    print("Loading GPT-2 Small (124M params)...")
    print("=" * 60)
    dense_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    dense_params = count_params(dense_model)
    print(f"  Params: {dense_params:,}")

    # --- Prepare Data ---
    print("\nPreparing evaluation data...")
    test_data = prepare_data("test", max_tokens=50000)
    cal_data = prepare_data("train", max_tokens=16384, seq_len=256)
    cal_ids = cal_data[:64, :256]

    # --- Dense Baseline ---
    print("\n" + "=" * 60)
    print("DENSE GPT-2 BASELINE")
    print("=" * 60)

    dense_loss, dense_ppl = measure_perplexity(dense_model, test_data, device)
    print(f"  Perplexity: {dense_ppl:.2f} (loss: {dense_loss:.4f})")

    dense_ms, dense_tps = measure_speed(dense_model, device)
    print(f"  Speed: {dense_tps:.0f} tok/s ({dense_ms:.1f} ms/batch)")

    dense_mem_base, dense_mem_peak = measure_memory(dense_model, device)
    print(f"  Memory: {dense_mem_base:.0f} MB base, {dense_mem_peak:.0f} MB peak")

    # --- Convert to WASP ---
    print("\n" + "=" * 60)
    print("CONVERTING TO WASP...")
    print("=" * 60)

    t0 = time.time()
    wasp_layers = convert_gpt2_to_wasp(
        dense_model, cal_ids,
        rank=512, n_experts=1024, grid_size=32, d_key=32,
        max_samples=4096, kd_steps=2000, kd_lr=5e-3, device=device,
    )
    convert_time = time.time() - t0

    # --- Build WASP Model ---
    print("\nBuilding WASP inference model...")
    wasp_model = WASPConvertedGPT2(dense_model, wasp_layers, device)
    wasp_model.eval()

    wasp_ffn_params = sum(
        sum(p.numel() for p in ffn.parameters())
        for ffn in wasp_model.wasp_ffns
    )
    print(f"  WASP FFN params: {wasp_ffn_params:,}")

    # --- WASP Benchmark ---
    print("\n" + "=" * 60)
    print("WASP GPT-2 BENCHMARK")
    print("=" * 60)

    wasp_loss, wasp_ppl = measure_perplexity(wasp_model, test_data, device)
    print(f"  Perplexity: {wasp_ppl:.2f} (loss: {wasp_loss:.4f})")

    wasp_ms, wasp_tps = measure_speed(wasp_model, device)
    print(f"  Speed: {wasp_tps:.0f} tok/s ({wasp_ms:.1f} ms/batch)")

    wasp_mem_base, wasp_mem_peak = measure_memory(wasp_model, device)
    print(f"  Memory: {wasp_mem_base:.0f} MB base, {wasp_mem_peak:.0f} MB peak")

    # --- Comparison ---
    print("\n" + "=" * 60)
    print("COMPARISON: Dense GPT-2 vs WASP GPT-2")
    print("=" * 60)

    ppl_ratio = wasp_ppl / dense_ppl
    speed_ratio = wasp_tps / max(dense_tps, 1)

    print(f"  {'Metric':<25} {'Dense':>12} {'WASP':>12} {'Ratio':>10}")
    print(f"  {'-'*60}")
    print(f"  {'Perplexity':<25} {dense_ppl:>12.2f} {wasp_ppl:>12.2f} {ppl_ratio:>9.2f}x")
    print(f"  {'Tokens/sec':<25} {dense_tps:>12.0f} {wasp_tps:>12.0f} {speed_ratio:>9.2f}x")
    print(f"  {'Latency (ms)':<25} {dense_ms:>12.1f} {wasp_ms:>12.1f}")
    print(f"  {'Dense FFN params':<25} {56623104:>12,} {wasp_ffn_params:>12,}")

    if device.type == "cuda":
        mem_ratio = wasp_mem_peak / max(dense_mem_peak, 1)
        print(f"  {'Peak memory (MB)':<25} {dense_mem_peak:>12.0f} {wasp_mem_peak:>12.0f} {mem_ratio:>9.2f}x")

    print(f"\n  Conversion time: {convert_time:.1f}s")
    print(f"  Quality retention: {100/ppl_ratio:.1f}% (lower ppl ratio = better)")

    if ppl_ratio < 1.5:
        print(f"\n  RESULT: WASP retains quality within 50% -- PROMISING")
    elif ppl_ratio < 3.0:
        print(f"\n  RESULT: Quality degraded but functional -- needs KD fine-tuning")
    else:
        print(f"\n  RESULT: Quality heavily degraded -- decomposition needs improvement")


if __name__ == "__main__":
    main()
