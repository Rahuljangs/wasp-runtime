"""PoC: Convert GPT-2 Small to WASP format and measure quality + speed.

This script:
1. Loads GPT-2 Small (124M params) from HuggingFace
2. Measures baseline perplexity on WikiText-2
3. Converts all 12 FFN layers to WASP format
4. Reports reconstruction error per layer
5. Shows the bandwidth reduction achieved

Usage:
    python -u poc/run_conversion_poc.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import tiktoken
import numpy as np

from wasp_runtime.converter import convert_gpt2_to_wasp


def load_gpt2(device):
    """Load GPT-2 Small from HuggingFace."""
    from transformers import GPT2LMHeadModel

    print("Loading GPT-2 Small (124M params)...")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Loaded: {n_params:,} params on {device}")
    return model


def prepare_calibration_data(n_sequences=64, seq_len=256):
    """Prepare calibration data from WikiText-2."""
    from datasets import load_dataset

    print("Preparing calibration data from WikiText-2...")
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n".join(row for row in ds["text"] if row.strip())

    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode(text, disallowed_special=())

    # Chunk into sequences
    chunk_size = seq_len
    n_chunks = min(n_sequences, len(tokens) // chunk_size)
    data = torch.tensor(tokens[:n_chunks * chunk_size], dtype=torch.long)
    data = data.view(n_chunks, chunk_size)
    print(f"  Calibration: {n_chunks} sequences x {seq_len} tokens "
          f"= {n_chunks * seq_len:,} tokens")
    return data


@torch.no_grad()
def measure_perplexity(model, device, split="test", max_tokens=50000):
    """Measure perplexity of the dense model on WikiText-2."""
    from datasets import load_dataset
    import math

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n".join(row for row in ds["text"] if row.strip())

    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode(text, disallowed_special=())[:max_tokens]

    seq_len = 256
    n_chunks = len(tokens) // (seq_len + 1)
    data = torch.tensor(tokens[:n_chunks * (seq_len + 1)], dtype=torch.long)
    data = data.view(n_chunks, seq_len + 1)

    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for i in range(0, len(data), 8):
        batch = data[i:i+8].to(device)
        x, y = batch[:, :-1], batch[:, 1:]
        outputs = model(x)
        logits = outputs.logits
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum"
        )
        total_loss += loss.item()
        total_tokens += y.numel()

    avg_loss = total_loss / total_tokens
    ppl = math.exp(min(avg_loss, 100))
    return avg_loss, ppl


def main():
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available()
                          else "cpu")
    print(f"Device: {device}\n")

    # Load model
    model = load_gpt2(device)

    # Baseline perplexity
    print("\n" + "=" * 60)
    print("BASELINE: Dense GPT-2 Small")
    print("=" * 60)
    loss, ppl = measure_perplexity(model, device)
    print(f"  WikiText-2 test perplexity: {ppl:.2f} (loss: {loss:.4f})")

    # Prepare calibration data
    print()
    cal_data = prepare_calibration_data(n_sequences=64, seq_len=256)

    # Convert to WASP
    print("\n" + "=" * 60)
    print("CONVERSION: Dense -> WASP")
    print("=" * 60)
    t0 = time.time()
    wasp_layers = convert_gpt2_to_wasp(
        model,
        calibration_ids=cal_data,
        rank=64,
        n_experts=1024,
        grid_size=32,
        d_key=32,
        max_samples=4096,
        device=device,
    )
    elapsed = time.time() - t0
    print(f"\n  Total conversion time: {elapsed:.1f}s")

    # Summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Dense GPT-2 perplexity:   {ppl:.2f}")
    print(f"  Conversion time:          {elapsed:.1f}s")
    print(f"  Layers converted:         {len(wasp_layers)}")
    errors = [w.reconstruction_error for w in wasp_layers]
    print(f"  Mean reconstruction error: {np.mean(errors):.4f}")
    print(f"  Max reconstruction error:  {np.max(errors):.4f}")
    print()
    print("  Next step: build WASP inference engine to actually")
    print("  RUN the converted model and measure real speedup.")


if __name__ == "__main__":
    main()
