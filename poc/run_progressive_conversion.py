"""Progressive layer-by-layer WASP conversion.

Converts one layer at a time (last to first), KDs each to near-perfect,
freezes it, then moves to the next. This avoids the error accumulation
that killed joint 12-layer KD.

Proven: single-layer achieves 1.05x. Progressive should achieve ~1.3-1.5x.

Usage:
    python -u poc/run_progressive_conversion.py
    python -u poc/run_progressive_conversion.py --resume
"""

import sys
import os
import time
import math
import json
import tempfile
from pathlib import Path
from copy import deepcopy

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken

SAVE_DIR = Path("checkpoints/progressive")
STEPS_PER_LAYER = 15000
POLISH_STEPS = 10000
BATCH_SIZE = 4
LR = 1e-3
SEQ_LEN = 128
RANK = 256
N_EXPERTS = 1024


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync(d):
    if d.type == "cuda": torch.cuda.synchronize()
    elif d.type == "mps": torch.mps.synchronize()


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
        logits = out.logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               y.reshape(-1), reduction="sum")
        total_loss += loss.float().item()
        total_tokens += y.numel()
    return math.exp(min(total_loss / total_tokens, 100))


def save_atomic(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        os.close(fd)
        torch.save(state, tmp)
        os.replace(tmp, str(path))
    except Exception:
        if os.path.exists(tmp): os.remove(tmp)
        raise


def convert_single_layer(model, layer_idx, cal_ids, device):
    """Convert one layer's FFN to WASP and return the WASP module."""
    from wasp_runtime.profiler import LayerProfile
    from wasp_runtime.decomposer import FFNDecomposer
    from wasp_runtime.inference import WASPInferenceFFN, WASPMLPWrapper

    block = model.transformer.h[layer_idx]
    mlp = block.mlp

    # Check if already converted
    if not hasattr(mlp, 'c_fc'):
        return None, None

    W1 = mlp.c_fc.weight.detach().cpu()
    W2 = mlp.c_proj.weight.detach().cpu()
    b2 = mlp.c_proj.bias.detach().cpu() if mlp.c_proj.bias is not None else None

    # Profile just this layer's inputs by hooking only this MLP
    d_model = W1.shape[0]
    d_ff = W1.shape[1]
    captured_inputs = []
    captured_hiddens = []

    def input_hook(module, inp, out):
        x = inp[0] if isinstance(inp, tuple) else inp
        captured_inputs.append(x.detach().reshape(-1, x.shape[-1]).cpu())

    def hidden_hook(module, inp, out):
        captured_hiddens.append(out.detach().reshape(-1, out.shape[-1]).cpu())

    h1 = mlp.c_fc.register_forward_hook(input_hook)
    h2 = mlp.c_fc.register_forward_hook(hidden_hook)

    model.eval()
    with torch.no_grad():
        for i in range(0, min(len(cal_ids), 16), 4):
            batch = cal_ids[i:i+4].to(device)
            model(batch)

    h1.remove()
    h2.remove()

    inputs = torch.cat(captured_inputs, dim=0)[:2048]
    hiddens = torch.cat(captured_hiddens, dim=0)[:2048]

    mean = inputs.mean(dim=0)
    centered = inputs - mean
    cov = (centered.T @ centered) / max(len(centered) - 1, 1)

    profile = LayerProfile(
        layer_idx=layer_idx,
        input_mean=mean,
        input_covariance=cov,
        hidden_activations=hiddens,
        n_samples=len(inputs),
    )

    decomposer = FFNDecomposer(rank=RANK, n_experts=N_EXPERTS, grid_size=32, d_key=32)
    wp = decomposer.decompose(W1, W2, profile, bias2=b2)

    for attr in ["W_down", "W_up", "D", "U", "router_keys_row", "router_keys_col",
                 "W_route_row", "W_route_col"]:
        setattr(wp, attr, getattr(wp, attr).to(device))
    if wp.bias is not None:
        wp.bias = wp.bias.to(device)

    wasp_ffn = WASPInferenceFFN(wp).to(device)
    original_mlp = block.mlp
    block.mlp = WASPMLPWrapper(wasp_ffn, original_mlp)

    return wasp_ffn, wp


def kd_single_layer(teacher, student, wasp_ffn, train_data, device,
                    n_steps=STEPS_PER_LAYER, lr=LR):
    """End-to-end KD training only the current layer's WASP params."""
    teacher.eval()
    student.train()

    # Freeze everything
    for p in student.parameters():
        p.requires_grad_(False)

    # Unfreeze only this layer's WASP FFN
    trainable = []
    for p in wasp_ffn.parameters():
        p.requires_grad_(True)
        trainable.append(p)

    n_trainable = sum(p.numel() for p in trainable)
    optimizer = torch.optim.Adam(trainable, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_steps, eta_min=lr / 50
    )

    n_samples = len(train_data)
    best_loss = float("inf")
    temperature = 2.0

    for step in range(n_steps):
        idx = torch.randint(0, n_samples, (BATCH_SIZE,))
        batch = train_data[idx].to(device)
        x = batch[:, :-1]

        with torch.no_grad():
            t_out = teacher(x)
            t_probs = F.softmax(t_out.logits / temperature, dim=-1)

        s_out = student(x)
        s_log_probs = F.log_softmax(s_out.logits / temperature, dim=-1)

        loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (temperature ** 2)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        if loss.item() < best_loss:
            best_loss = loss.item()

        if (step + 1) % 2000 == 0 or step == 0:
            print(f"      Step {step+1:>5d}/{n_steps}: "
                  f"kl={loss.item():.2f} best={best_loss:.2f} "
                  f"lr={scheduler.get_last_lr()[0]:.2e}")

    # Freeze this layer permanently
    for p in trainable:
        p.requires_grad_(False)

    student.eval()


def end_to_end_polish(teacher, student, converted_ffns, train_data, device,
                      n_steps=POLISH_STEPS):
    """Final joint fine-tuning of ALL converted layers together."""
    teacher.eval()
    student.train()

    for p in student.parameters():
        p.requires_grad_(False)

    trainable = []
    for ffn in converted_ffns:
        for p in ffn.parameters():
            p.requires_grad_(True)
            trainable.append(p)

    n_trainable = sum(p.numel() for p in trainable)
    print(f"    Polish: {n_trainable:,} params, {n_steps} steps")

    optimizer = torch.optim.Adam(trainable, lr=LR / 5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_steps, eta_min=LR / 500
    )

    n_samples = len(train_data)
    temperature = 2.0

    for step in range(n_steps):
        idx = torch.randint(0, n_samples, (BATCH_SIZE,))
        batch = train_data[idx].to(device)
        x = batch[:, :-1]

        with torch.no_grad():
            t_out = teacher(x)
            t_probs = F.softmax(t_out.logits / temperature, dim=-1)

        s_out = student(x)
        s_log_probs = F.log_softmax(s_out.logits / temperature, dim=-1)

        loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (temperature ** 2)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        if (step + 1) % 2000 == 0 or step == 0:
            print(f"      Polish step {step+1:>5d}/{n_steps}: kl={loss.item():.2f}")

    for p in trainable:
        p.requires_grad_(False)
    student.eval()


def main():
    device = get_device()
    print(f"Device: {device}")
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    from transformers import GPT2LMHeadModel

    print("\nLoading GPT-2...")
    teacher = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    student = deepcopy(teacher).to(device)

    print("Preparing data...")
    train_data = prepare_data("train", max_tokens=300000, seq_len=SEQ_LEN)
    test_data = prepare_data("test", max_tokens=50000, seq_len=SEQ_LEN)

    dense_ppl = measure_ppl(teacher, test_data, device)
    print(f"Dense GPT-2 perplexity: {dense_ppl:.2f}\n")

    cal_ids = train_data[:32].to(device)

    # Check for resume
    progress_file = SAVE_DIR / "progress.json"
    start_layer = 11
    converted_ffns = []

    if "--resume" in sys.argv and progress_file.exists():
        progress = json.loads(progress_file.read_text())
        start_layer = progress["next_layer"]
        print(f"Resuming from layer {start_layer} (layers {start_layer+1}-11 already done)")

        # First convert the already-done layers structurally (replace MLP modules)
        for i in range(start_layer + 1, 12):
            wasp_ffn, _ = convert_single_layer(student, i, cal_ids, device)
            if wasp_ffn:
                converted_ffns.append(wasp_ffn)

        # Now load the trained weights (structure matches)
        student.load_state_dict(
            torch.load(SAVE_DIR / "student_state.pt", map_location=device, weights_only=True)
        )

    # --- Progressive conversion: layer 11 → 10 → 9 → ... → 0 ---
    print("=" * 60)
    print("PROGRESSIVE LAYER-BY-LAYER CONVERSION")
    print("=" * 60)
    t0_total = time.time()

    for layer_idx in range(start_layer, -1, -1):
        print(f"\n  --- Layer {layer_idx} ({12 - layer_idx}/12) ---")
        t0 = time.time()

        # Convert this layer
        wasp_ffn, wp = convert_single_layer(student, layer_idx, cal_ids, device)
        if wasp_ffn is None:
            print(f"    Already converted, skipping")
            continue

        # Measure impact
        post_convert_ppl = measure_ppl(student, test_data, device)
        print(f"    After conversion (no KD): PPL={post_convert_ppl:.2f} "
              f"({post_convert_ppl/dense_ppl:.2f}x)")

        # KD this layer
        print(f"    KD training ({STEPS_PER_LAYER} steps)...")
        kd_single_layer(teacher, student, wasp_ffn, train_data, device)
        converted_ffns.append(wasp_ffn)

        # Measure recovery
        post_kd_ppl = measure_ppl(student, test_data, device)
        elapsed = time.time() - t0
        print(f"    After KD: PPL={post_kd_ppl:.2f} ({post_kd_ppl/dense_ppl:.2f}x) "
              f"[{elapsed/60:.1f} min]")

        # Save progress
        save_atomic(student.state_dict(), SAVE_DIR / "student_state.pt")
        progress_file.write_text(json.dumps({
            "next_layer": layer_idx - 1,
            "ppl_after_layer": post_kd_ppl,
            "dense_ppl": dense_ppl,
        }))
        print(f"    Checkpoint saved.")

    # --- Final end-to-end polish ---
    total_layers_time = time.time() - t0_total

    pre_polish_ppl = measure_ppl(student, test_data, device)
    print(f"\n{'='*60}")
    print(f"END-TO-END POLISH ({POLISH_STEPS} steps)")
    print(f"{'='*60}")
    print(f"  Pre-polish PPL: {pre_polish_ppl:.2f} ({pre_polish_ppl/dense_ppl:.2f}x)")

    end_to_end_polish(teacher, student, converted_ffns, train_data, device)

    final_ppl = measure_ppl(student, test_data, device)

    # --- Results ---
    total_time = time.time() - t0_total
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS: Progressive 12-Layer Conversion")
    print(f"{'='*60}")
    print(f"  Dense GPT-2:         {dense_ppl:>8.2f} perplexity")
    print(f"  Pre-polish:          {pre_polish_ppl:>8.2f} perplexity ({pre_polish_ppl/dense_ppl:.2f}x)")
    print(f"  Final (post-polish): {final_ppl:>8.2f} perplexity ({final_ppl/dense_ppl:.2f}x)")
    print(f"  Steps/layer:         {STEPS_PER_LAYER}")
    print(f"  Polish steps:        {POLISH_STEPS}")
    print(f"  Total time:          {total_time/3600:.1f} hours")

    # Save final
    save_atomic(student.state_dict(), SAVE_DIR / "final_student.pt")
    save_atomic({
        "dense_ppl": dense_ppl, "final_ppl": final_ppl,
        "pre_polish_ppl": pre_polish_ppl,
        "total_time_h": total_time / 3600,
    }, SAVE_DIR / "results.pt")

    if final_ppl / dense_ppl < 1.2:
        print(f"\n  VERDICT: Within 20% -- EXCELLENT!")
    elif final_ppl / dense_ppl < 1.5:
        print(f"\n  VERDICT: Within 50% -- GOOD!")
    elif final_ppl / dense_ppl < 2.0:
        print(f"\n  VERDICT: Within 2x -- needs more polish steps")
    else:
        print(f"\n  VERDICT: Gap > 2x -- needs higher rank or more steps")


if __name__ == "__main__":
    main()
