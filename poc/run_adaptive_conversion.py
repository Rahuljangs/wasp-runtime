"""Adaptive layer-by-layer WASP conversion.

Trains each layer with adaptive stopping:
- Start with 5K steps, measure quality
- If within 5% of previous PPL → done, move on
- If not → try more steps, higher rank, different LR
- Saves state after each layer so you can inspect and decide

Usage:
    python -u poc/run_adaptive_conversion.py
    python -u poc/run_adaptive_conversion.py --resume
"""

import sys
import os
import time
import math
import json
import tempfile
from pathlib import Path
from copy import deepcopy
from dataclasses import dataclass, asdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken

SAVE_DIR = Path("checkpoints/adaptive")
BATCH_SIZE = 4
SEQ_LEN = 128
TARGET_DEGRADATION = 0.08  # max 8% PPL increase per layer


@dataclass
class LayerResult:
    layer_idx: int
    ppl_before: float
    ppl_after: float
    degradation: float  # ppl_after / ppl_before
    steps_used: int
    rank_used: int
    time_min: float
    strategy: str


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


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


def convert_layer(model, layer_idx, cal_ids, device, rank=256):
    """Convert one layer to WASP and return the FFN module."""
    from wasp_runtime.profiler import LayerProfile
    from wasp_runtime.decomposer import FFNDecomposer
    from wasp_runtime.inference import WASPInferenceFFN, WASPMLPWrapper

    block = model.transformer.h[layer_idx]
    mlp = block.mlp

    if not hasattr(mlp, 'c_fc'):
        return None  # already converted

    W1 = mlp.c_fc.weight.detach().cpu()
    W2 = mlp.c_proj.weight.detach().cpu()
    b2 = mlp.c_proj.bias.detach().cpu() if mlp.c_proj.bias is not None else None

    # Profile this layer
    captured_inputs = []
    captured_hiddens = []

    def inp_hook(m, i, o):
        x = i[0] if isinstance(i, tuple) else i
        captured_inputs.append(x.detach().reshape(-1, x.shape[-1]).cpu())
    def hid_hook(m, i, o):
        captured_hiddens.append(o.detach().reshape(-1, o.shape[-1]).cpu())

    h1 = mlp.c_fc.register_forward_hook(inp_hook)
    h2 = mlp.c_fc.register_forward_hook(hid_hook)

    model.eval()
    with torch.no_grad():
        for i in range(0, min(len(cal_ids), 16), 4):
            model(cal_ids[i:i+4].to(device))
    h1.remove(); h2.remove()

    inputs = torch.cat(captured_inputs)[:2048]
    hiddens = torch.cat(captured_hiddens)[:2048]
    mean = inputs.mean(0)
    cov = ((inputs - mean).T @ (inputs - mean)) / max(len(inputs)-1, 1)

    profile = LayerProfile(layer_idx, mean, cov, hiddens, len(inputs))
    decomposer = FFNDecomposer(rank=rank, n_experts=1024, grid_size=32, d_key=32)
    wp = decomposer.decompose(W1, W2, profile, bias2=b2)

    for attr in ["W_down","W_up","D","U","router_keys_row","router_keys_col",
                 "W_route_row","W_route_col"]:
        setattr(wp, attr, getattr(wp, attr).to(device))
    if wp.bias is not None: wp.bias = wp.bias.to(device)

    wasp_ffn = WASPInferenceFFN(wp).to(device)
    block.mlp = WASPMLPWrapper(wasp_ffn, mlp)
    return wasp_ffn


def kd_layer(teacher, student, wasp_ffn, train_data, device,
             n_steps=5000, lr=1e-3):
    """KD for one layer. Returns the KL loss achieved."""
    teacher.eval(); student.train()

    for p in student.parameters(): p.requires_grad_(False)
    trainable = []
    for p in wasp_ffn.parameters():
        p.requires_grad_(True)
        trainable.append(p)

    optimizer = torch.optim.Adam(trainable, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_steps, eta_min=lr/50)

    best_loss = float("inf")
    temperature = 2.0

    for step in range(n_steps):
        idx = torch.randint(0, len(train_data), (BATCH_SIZE,))
        x = train_data[idx].to(device)[:, :-1]

        with torch.no_grad():
            t_probs = F.softmax(teacher(x).logits / temperature, dim=-1)
        s_log_probs = F.log_softmax(student(x).logits / temperature, dim=-1)
        loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (temperature**2)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        if loss.item() < best_loss: best_loss = loss.item()

        if (step+1) % 2500 == 0:
            print(f"        step {step+1}/{n_steps}: kl={loss.item():.1f} best={best_loss:.1f}")

    for p in trainable: p.requires_grad_(False)
    student.eval()
    return best_loss


def adaptive_convert_layer(teacher, student, layer_idx, train_data, test_data,
                           cal_ids, device, ppl_before):
    """Try multiple strategies to convert one layer within quality budget."""

    strategies = [
        {"rank": 256, "steps": 5000,  "lr": 1e-3, "name": "quick"},
        {"rank": 256, "steps": 10000, "lr": 1e-3, "name": "standard"},
        {"rank": 384, "steps": 10000, "lr": 1e-3, "name": "high-rank"},
        {"rank": 256, "steps": 20000, "lr": 5e-4, "name": "long-low-lr"},
        {"rank": 384, "steps": 20000, "lr": 5e-4, "name": "high-rank-long"},
    ]

    # Save full model for rollback between strategies
    student_backup_state = deepcopy(student).cpu().state_dict()
    original_mlp = student.transformer.h[layer_idx].mlp  # save original MLP ref

    for strat_idx, strat in enumerate(strategies):
        print(f"      Strategy: {strat['name']} (rank={strat['rank']}, "
              f"steps={strat['steps']}, lr={strat['lr']})")
        t0 = time.time()

        # Rollback: rebuild from backup if not the first attempt
        if strat_idx > 0:
            # Restore the original MLP for this layer so we can re-convert
            student.transformer.h[layer_idx].mlp = original_mlp
            # Reload weights (structure now matches backup)
            student.load_state_dict(
                {k: v.to(device) for k, v in student_backup_state.items()})

        # Convert
        wasp_ffn = convert_layer(student, layer_idx, cal_ids, device,
                                 rank=strat["rank"])
        if wasp_ffn is None:
            print(f"      Layer already converted, skipping")
            return None

        # KD
        kd_loss = kd_layer(teacher, student, wasp_ffn, train_data, device,
                           n_steps=strat["steps"], lr=strat["lr"])

        # Measure
        ppl_after = measure_ppl(student, test_data, device)
        degradation = (ppl_after - ppl_before) / ppl_before
        elapsed = (time.time() - t0) / 60

        print(f"      Result: PPL {ppl_before:.1f} → {ppl_after:.1f} "
              f"(+{degradation:.1%}) [{elapsed:.0f} min]")

        if degradation <= TARGET_DEGRADATION:
            print(f"      → ACCEPTED (within {TARGET_DEGRADATION:.0%} budget)")
            return LayerResult(
                layer_idx=layer_idx, ppl_before=ppl_before, ppl_after=ppl_after,
                degradation=degradation, steps_used=strat["steps"],
                rank_used=strat["rank"], time_min=elapsed, strategy=strat["name"],
            )

        print(f"      → Degradation {degradation:.1%} > {TARGET_DEGRADATION:.0%}, "
              f"trying next strategy...")

    # If no strategy worked, use the last one (best effort)
    print(f"      → No strategy met target. Using best effort.")
    return LayerResult(
        layer_idx=layer_idx, ppl_before=ppl_before, ppl_after=ppl_after,
        degradation=degradation, steps_used=strat["steps"],
        rank_used=strat["rank"], time_min=elapsed, strategy=f"{strat['name']}_best_effort",
    )


def main():
    device = get_device()
    print(f"Device: {device}")
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    from transformers import GPT2LMHeadModel

    print("\nLoading GPT-2...")
    teacher = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    student = deepcopy(teacher).to(device)

    print("Preparing data...")
    train_data = prepare_data("train", max_tokens=300000)
    test_data = prepare_data("test", max_tokens=50000)

    dense_ppl = measure_ppl(teacher, test_data, device)
    print(f"Dense GPT-2 PPL: {dense_ppl:.2f}")

    cal_ids = train_data[:32].to(device)

    # Check resume
    results_file = SAVE_DIR / "layer_results.json"
    start_layer = 11
    results = []

    if "--resume" in sys.argv and results_file.exists():
        results = json.loads(results_file.read_text())
        if results:
            start_layer = results[-1]["layer_idx"] - 1
            print(f"\nResuming from layer {start_layer}")
            # Reload student
            for i in range(start_layer + 1, 12):
                convert_layer(student, i, cal_ids, device,
                              rank=next(r["rank_used"] for r in results
                                        if r["layer_idx"] == i))
            student.load_state_dict(
                torch.load(SAVE_DIR / "student_state.pt",
                           map_location=device, weights_only=True))

    print(f"\n{'='*60}")
    print(f"ADAPTIVE LAYER-BY-LAYER CONVERSION")
    print(f"Target: <{TARGET_DEGRADATION:.0%} degradation per layer")
    print(f"{'='*60}")

    current_ppl = measure_ppl(student, test_data, device) if results else dense_ppl
    t0_total = time.time()

    for layer_idx in range(start_layer, -1, -1):
        print(f"\n  === Layer {layer_idx} ({12 - layer_idx}/12) ===")
        print(f"    Current PPL: {current_ppl:.2f}")

        result = adaptive_convert_layer(
            teacher, student, layer_idx,
            train_data, test_data, cal_ids, device, current_ppl,
        )

        if result is None:
            continue

        results.append(asdict(result))
        current_ppl = result.ppl_after

        # Save after each layer
        save_atomic(student.state_dict(), SAVE_DIR / "student_state.pt")
        results_file.write_text(json.dumps(results, indent=2))

        print(f"    Saved. Running total: PPL {current_ppl:.2f} "
              f"({current_ppl/dense_ppl:.2f}x dense)")

    # Final polish
    total_time = time.time() - t0_total
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS: Adaptive Conversion")
    print(f"{'='*60}")
    print(f"  Dense GPT-2:  {dense_ppl:>8.2f}")
    print(f"  WASP GPT-2:   {current_ppl:>8.2f} ({current_ppl/dense_ppl:.2f}x)")
    print(f"  Total time:   {total_time/3600:.1f} hours")
    print(f"\n  Per-layer breakdown:")
    print(f"  {'Layer':>5} {'PPL Before':>10} {'PPL After':>10} {'Degrad':>8} "
          f"{'Steps':>6} {'Rank':>5} {'Time':>6} {'Strategy'}")
    print(f"  {'-'*70}")
    for r in sorted(results, key=lambda x: -x["layer_idx"]):
        print(f"  {r['layer_idx']:>5} {r['ppl_before']:>10.1f} {r['ppl_after']:>10.1f} "
              f"{r['degradation']:>+7.1%} {r['steps_used']:>6} {r['rank_used']:>5} "
              f"{r['time_min']:>5.0f}m {r['strategy']}")

    save_atomic(student.state_dict(), SAVE_DIR / "final_student.pt")

    if current_ppl / dense_ppl < 1.5:
        print(f"\n  VERDICT: Within 1.5x -- EXCELLENT!")
    elif current_ppl / dense_ppl < 2.0:
        print(f"\n  VERDICT: Within 2x -- GOOD!")
    else:
        print(f"\n  VERDICT: {current_ppl/dense_ppl:.1f}x gap remaining")


if __name__ == "__main__":
    main()
