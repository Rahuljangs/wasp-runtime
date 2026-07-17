"""Full 12-layer GPT-2 to WASP conversion with end-to-end KD.

Converts all FFN layers, then trains jointly for 50K steps.
Designed to run overnight on M4 Pro (~10-12 hours).

Usage:
    python -u poc/run_full_conversion.py
    python -u poc/run_full_conversion.py --resume   # resume from checkpoint
"""

import sys
import os
import time
import math
import json
import shutil
import tempfile
from pathlib import Path
from copy import deepcopy

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken

from wasp_runtime.converter import convert_gpt2_to_wasp
from wasp_runtime.inference import WASPConvertedGPT2

SAVE_DIR = Path("checkpoints/full_conversion")
KD_STEPS = 50000
BATCH_SIZE = 4
LR = 5e-4
SEQ_LEN = 128
SAVE_EVERY = 5000
EVAL_EVERY = 2500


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


def prepare_data(split, max_tokens, seq_len=SEQ_LEN):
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
    avg = total_loss / total_tokens
    return math.exp(min(avg, 100)), avg


def save_atomic(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        os.close(fd)
        torch.save(state, tmp)
        os.replace(tmp, str(path))
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def main():
    device = get_device()
    print(f"Device: {device}")
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    from transformers import GPT2LMHeadModel

    # --- Load teacher ---
    print("\nLoading GPT-2 (teacher)...")
    teacher = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()

    # --- Data ---
    print("Preparing data...")
    train_data = prepare_data("train", max_tokens=500000, seq_len=SEQ_LEN)
    test_data = prepare_data("test", max_tokens=50000, seq_len=SEQ_LEN)
    print(f"  Train: {len(train_data)} sequences ({len(train_data)*SEQ_LEN/1e6:.1f}M tokens)")
    print(f"  Test:  {len(test_data)} sequences")

    # --- Baseline ---
    dense_ppl, dense_loss = measure_ppl(teacher, test_data, device)
    print(f"  Dense GPT-2 perplexity: {dense_ppl:.2f}")

    # --- Check for resume ---
    resume_path = SAVE_DIR / "kd_checkpoint.pt"
    start_step = 0

    if "--resume" in sys.argv and resume_path.exists():
        print(f"\nResuming from {resume_path}...")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        start_step = ckpt["step"]
        print(f"  Resuming at step {start_step}")

        # Rebuild student from saved WASP state
        student = deepcopy(teacher)
        wasp_layers = ckpt["wasp_layers"]
        wasp_model = WASPConvertedGPT2(student, wasp_layers, device)

        # Reload trainable params
        trainable_state = ckpt["trainable_state"]
        idx = 0
        for ffn in wasp_model.wasp_ffns:
            for p in ffn.parameters():
                p.data.copy_(trainable_state[idx].to(device))
                idx += 1

    else:
        # --- Convert all 12 layers ---
        print("\n" + "=" * 60)
        print("STEP 1: Converting all 12 FFN layers to WASP")
        print("=" * 60)
        student = deepcopy(teacher)
        cal_ids = train_data[:32].to(device)

        wasp_layers = convert_gpt2_to_wasp(
            student, cal_ids,
            rank=256, n_experts=1024, grid_size=32, d_key=32,
            max_samples=2048, kd_steps=0, device=device,
        )

        wasp_model = WASPConvertedGPT2(student, wasp_layers, device)

        pre_kd_ppl, _ = measure_ppl(wasp_model, test_data, device)
        print(f"\n  Pre-KD perplexity: {pre_kd_ppl:.2f} ({pre_kd_ppl/dense_ppl:.1f}x worse)")

    # --- End-to-end KD ---
    print("\n" + "=" * 60)
    print(f"STEP 2: End-to-End Knowledge Distillation ({KD_STEPS} steps)")
    print("=" * 60)

    wasp_model.train()
    teacher.eval()

    # Collect all trainable WASP params
    trainable = []
    for ffn in wasp_model.wasp_ffns:
        for p in ffn.parameters():
            p.requires_grad_(True)
            trainable.append(p)

    # Freeze everything else
    for p in wasp_model.model.parameters():
        p.requires_grad_(False)
    for p in trainable:
        p.requires_grad_(True)

    n_trainable = sum(p.numel() for p in trainable)
    print(f"  Trainable params: {n_trainable:,} (all 12 WASP FFNs)")
    print(f"  KD steps: {KD_STEPS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  LR: {LR} -> {LR/100} (cosine)")

    optimizer = torch.optim.Adam(trainable, lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=KD_STEPS, eta_min=LR / 100
    )

    # Fast-forward scheduler if resuming
    for _ in range(start_step):
        scheduler.step()

    n_samples = len(train_data)
    best_loss = float("inf")
    t0 = time.time()
    temperature = 2.0

    for step in range(start_step, KD_STEPS):
        idx = torch.randint(0, n_samples, (BATCH_SIZE,))
        batch = train_data[idx].to(device)
        x = batch[:, :-1]

        # Teacher
        with torch.no_grad():
            t_out = teacher(x)
            t_probs = F.softmax(t_out.logits / temperature, dim=-1)

        # Student
        s_out = wasp_model(x)
        s_logits = s_out.logits if hasattr(s_out, "logits") else s_out[0]
        s_log_probs = F.log_softmax(s_logits / temperature, dim=-1)

        loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (temperature ** 2)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        if loss.item() < best_loss:
            best_loss = loss.item()

        # --- Logging ---
        if (step + 1) % 500 == 0 or step == start_step:
            elapsed = time.time() - t0
            steps_done = step - start_step + 1
            steps_per_sec = steps_done / max(elapsed, 1)
            eta_h = (KD_STEPS - step - 1) / max(steps_per_sec, 1e-9) / 3600
            lr_now = scheduler.get_last_lr()[0]
            print(f"  Step {step+1:>6d}/{KD_STEPS} | "
                  f"kl={loss.item():.2f} best={best_loss:.2f} | "
                  f"lr={lr_now:.2e} | "
                  f"{steps_per_sec:.1f} step/s | ETA {eta_h:.1f}h")

        # --- Eval ---
        if (step + 1) % EVAL_EVERY == 0:
            wasp_model.eval()
            ppl, _ = measure_ppl(wasp_model, test_data, device)
            ratio = ppl / dense_ppl
            marker = " *BEST*" if ppl < getattr(main, '_best_ppl', 1e9) else ""
            main._best_ppl = min(getattr(main, '_best_ppl', 1e9), ppl)
            print(f"  >>> EVAL step {step+1}: PPL={ppl:.2f} ({ratio:.2f}x dense){marker}")
            wasp_model.train()
            for p in trainable:
                p.requires_grad_(True)

        # --- Checkpoint ---
        if (step + 1) % SAVE_EVERY == 0:
            ckpt = {
                "step": step + 1,
                "wasp_layers": wasp_layers,
                "trainable_state": [p.detach().cpu() for p in trainable],
                "best_loss": best_loss,
            }
            save_atomic(ckpt, SAVE_DIR / "kd_checkpoint.pt")
            print(f"  >>> CHECKPOINT saved at step {step+1}")

    # --- Final eval ---
    wasp_model.eval()
    elapsed = time.time() - t0
    final_ppl, final_loss = measure_ppl(wasp_model, test_data, device)

    print(f"\n{'='*60}")
    print(f"RESULTS: Full 12-Layer WASP Conversion")
    print(f"{'='*60}")
    print(f"  Dense GPT-2:        {dense_ppl:>8.2f} perplexity")
    print(f"  WASP GPT-2 (final): {final_ppl:>8.2f} perplexity ({final_ppl/dense_ppl:.2f}x)")
    print(f"  KD steps:           {KD_STEPS:>8d}")
    print(f"  Time:               {elapsed/3600:>8.1f} hours")
    print(f"  Trainable params:   {n_trainable:>8,}")

    # Save final model
    save_atomic(
        {"wasp_layers": wasp_layers,
         "trainable_state": [p.detach().cpu() for p in trainable],
         "dense_ppl": dense_ppl, "wasp_ppl": final_ppl},
        SAVE_DIR / "final_model.pt",
    )

    if final_ppl / dense_ppl < 1.2:
        print(f"\n  VERDICT: Within 20% of dense -- EXCELLENT!")
    elif final_ppl / dense_ppl < 1.5:
        print(f"\n  VERDICT: Within 50% of dense -- GOOD, run more steps to improve")
    elif final_ppl / dense_ppl < 2.0:
        print(f"\n  VERDICT: Within 2x -- promising, needs 100K+ steps")
    else:
        print(f"\n  VERDICT: Gap too large -- needs more steps or higher rank")

    print(f"\nDone.")


if __name__ == "__main__":
    main()
