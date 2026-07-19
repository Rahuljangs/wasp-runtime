"""Head-to-head comparison: 4 conversion methods on GPT-2 layer 11.

Method A: SVD only (baseline, ~2 sec)
Method B: SVD + ALS closed-form (NEW, ~10 sec)
Method C: SVD + ALS + 1K KD polish (NEW, ~3 min)
Method D: SVD + 15K KD (proven method, ~20 min)

If C matches D, we've proven 100x faster conversion.

Usage:
    python -u poc/run_als_comparison.py
"""

import sys
import os
import time
import math
from copy import deepcopy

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


def convert_layer_svd(model, layer_idx, cal_ids, device, rank=256):
    """Method A: SVD decomposition only."""
    from wasp_runtime.profiler import LayerProfile
    from wasp_runtime.decomposer import FFNDecomposer
    from wasp_runtime.inference import WASPInferenceFFN, WASPMLPWrapper

    block = model.transformer.h[layer_idx]
    mlp = block.mlp
    W1 = mlp.c_fc.weight.detach().cpu()
    W2 = mlp.c_proj.weight.detach().cpu()
    b2 = mlp.c_proj.bias.detach().cpu() if mlp.c_proj.bias is not None else None

    # Quick profile
    cap_in, cap_hid = [], []
    def h1(m, i, o):
        x = i[0] if isinstance(i, tuple) else i
        cap_in.append(x.detach().reshape(-1, x.shape[-1]).cpu())
    def h2(m, i, o):
        cap_hid.append(o.detach().reshape(-1, o.shape[-1]).cpu())

    hook1 = mlp.c_fc.register_forward_hook(h1)
    hook2 = mlp.c_fc.register_forward_hook(h2)
    model.eval()
    with torch.no_grad():
        for i in range(0, min(len(cal_ids), 16), 4):
            model(cal_ids[i:i+4].to(device))
    hook1.remove(); hook2.remove()

    inputs = torch.cat(cap_in)[:2048]
    hiddens = torch.cat(cap_hid)[:2048]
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
    return wasp_ffn, wp


def apply_als(model, layer_idx, wasp_ffn, wasp_params, cal_ids, device, rank=256):
    """Method B: Apply ALS closed-form solving on top of SVD init."""
    from wasp_runtime.als_solver import collect_ffn_io_pairs, solve_experts_als

    # We need the DENSE model's FFN outputs -- use the teacher
    # Since we already converted, we need to collect from a fresh model
    # Instead, we use the calibration data approach
    
    # Collect input/output pairs from the current model's ATTENTION output
    # (which feeds into the FFN)
    block = model.transformer.h[layer_idx]
    
    # Get the inputs that go into this layer's FFN
    # These are the outputs after attention + residual
    ffn_inputs = []
    ffn_targets = []
    
    # We need the dense FFN behavior -- load a fresh teacher for this layer
    from transformers import GPT2LMHeadModel
    teacher = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    
    X_in, Y_out = collect_ffn_io_pairs(teacher, layer_idx, cal_ids, device, max_samples=4096)
    del teacher
    
    # Run ALS
    print("  Running ALS closed-form solver...")
    als_result = solve_experts_als(
        X_in, Y_out,
        wasp_params.W_down.cpu(), wasp_params.W_up.cpu(),
        n_experts=1024, n_iterations=5, damping=0.5,
    )
    
    # Update expert signatures with ALS solution
    wasp_ffn.D.data.copy_(als_result.D.to(device))
    wasp_ffn.U.data.copy_(als_result.U.to(device))
    
    return als_result


def kd_layer(teacher, student, wasp_ffn, train_data, device, n_steps=1000, lr=1e-3):
    """KD polish for specified number of steps."""
    teacher.eval(); student.train()
    
    for p in student.parameters(): p.requires_grad_(False)
    trainable = list(wasp_ffn.parameters())
    for p in trainable: p.requires_grad_(True)
    
    optimizer = torch.optim.Adam(trainable, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_steps, eta_min=lr/50)
    
    temperature = 2.0
    best_loss = float("inf")
    
    for step in range(n_steps):
        idx = torch.randint(0, len(train_data), (4,))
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
        
        if (step+1) % 500 == 0:
            print(f"      KD step {step+1}/{n_steps}: kl={loss.item():.1f} best={best_loss:.1f}")
    
    for p in trainable: p.requires_grad_(False)
    student.eval()


def main():
    device = get_device()
    print(f"Device: {device}\n")
    
    from transformers import GPT2LMHeadModel
    
    print("Loading GPT-2...")
    teacher = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    
    print("Preparing data...")
    train_data = prepare_data("train", max_tokens=200000)
    test_data = prepare_data("test", max_tokens=50000)
    cal_ids = train_data[:32]
    
    dense_ppl = measure_ppl(teacher, test_data, device)
    print(f"Dense GPT-2 PPL: {dense_ppl:.2f}\n")
    
    layer_idx = 11
    results = []
    
    # ========== METHOD A: SVD Only ==========
    print("=" * 60)
    print("METHOD A: SVD Only")
    print("=" * 60)
    t0 = time.time()
    student_a = deepcopy(teacher).to(device)
    convert_layer_svd(student_a, layer_idx, cal_ids, device)
    time_a = time.time() - t0
    ppl_a = measure_ppl(student_a, test_data, device)
    print(f"  PPL: {ppl_a:.2f} ({ppl_a/dense_ppl:.2f}x) | Time: {time_a:.1f}s")
    results.append(("SVD only", ppl_a, time_a))
    del student_a
    
    # ========== METHOD B: SVD + ALS ==========
    print("\n" + "=" * 60)
    print("METHOD B: SVD + ALS Closed-Form")
    print("=" * 60)
    t0 = time.time()
    student_b = deepcopy(teacher).to(device)
    wasp_ffn_b, wp_b = convert_layer_svd(student_b, layer_idx, cal_ids, device)
    apply_als(student_b, layer_idx, wasp_ffn_b, wp_b, cal_ids, device)
    time_b = time.time() - t0
    ppl_b = measure_ppl(student_b, test_data, device)
    print(f"  PPL: {ppl_b:.2f} ({ppl_b/dense_ppl:.2f}x) | Time: {time_b:.1f}s")
    results.append(("SVD + ALS", ppl_b, time_b))
    del student_b
    
    # ========== METHOD C: SVD + ALS + 1K KD ==========
    print("\n" + "=" * 60)
    print("METHOD C: SVD + ALS + 1K KD Polish")
    print("=" * 60)
    t0 = time.time()
    student_c = deepcopy(teacher).to(device)
    wasp_ffn_c, wp_c = convert_layer_svd(student_c, layer_idx, cal_ids, device)
    apply_als(student_c, layer_idx, wasp_ffn_c, wp_c, cal_ids, device)
    kd_layer(teacher, student_c, wasp_ffn_c, train_data, device, n_steps=1000)
    time_c = time.time() - t0
    ppl_c = measure_ppl(student_c, test_data, device)
    print(f"  PPL: {ppl_c:.2f} ({ppl_c/dense_ppl:.2f}x) | Time: {time_c:.1f}s")
    results.append(("SVD + ALS + 1K KD", ppl_c, time_c))
    del student_c
    
    # ========== METHOD D: SVD + 15K KD (Proven) ==========
    print("\n" + "=" * 60)
    print("METHOD D: SVD + 15K KD (Proven Baseline)")
    print("=" * 60)
    t0 = time.time()
    student_d = deepcopy(teacher).to(device)
    wasp_ffn_d, _ = convert_layer_svd(student_d, layer_idx, cal_ids, device)
    kd_layer(teacher, student_d, wasp_ffn_d, train_data, device, n_steps=15000, lr=1e-3)
    time_d = time.time() - t0
    ppl_d = measure_ppl(student_d, test_data, device)
    print(f"  PPL: {ppl_d:.2f} ({ppl_d/dense_ppl:.2f}x) | Time: {time_d:.1f}s")
    results.append(("SVD + 15K KD", ppl_d, time_d))
    del student_d
    
    # ========== COMPARISON ==========
    print("\n" + "=" * 60)
    print("FINAL COMPARISON: GPT-2 Layer 11 Conversion")
    print("=" * 60)
    print(f"\n  Dense GPT-2 PPL: {dense_ppl:.2f}\n")
    print(f"  {'Method':<25} {'PPL':>8} {'Ratio':>8} {'Time':>8} {'Speedup':>8}")
    print(f"  {'-'*60}")
    
    for name, ppl, t in results:
        ratio = ppl / dense_ppl
        speedup = results[-1][2] / max(t, 0.1)  # vs method D
        print(f"  {name:<25} {ppl:>8.2f} {ratio:>7.2f}x {t:>7.1f}s {speedup:>7.1f}x")
    
    # Verdict
    als_kd_ppl = results[2][1]  # Method C
    baseline_ppl = results[3][1]  # Method D
    speedup = results[3][2] / max(results[2][2], 0.1)
    
    print(f"\n  Method C vs D:")
    print(f"    Quality: {als_kd_ppl:.2f} vs {baseline_ppl:.2f} "
          f"({abs(als_kd_ppl-baseline_ppl)/baseline_ppl*100:.1f}% difference)")
    print(f"    Speed:   {speedup:.0f}x faster")
    
    if abs(als_kd_ppl - baseline_ppl) / baseline_ppl < 0.10:
        print(f"\n  VERDICT: ALS + 1K KD MATCHES 15K KD within 10%!")
        print(f"  >>> {speedup:.0f}x FASTER conversion proven! <<<")
    elif abs(als_kd_ppl - baseline_ppl) / baseline_ppl < 0.20:
        print(f"\n  VERDICT: ALS + 1K KD within 20% -- promising, needs tuning")
    else:
        print(f"\n  VERDICT: ALS needs improvement to match KD baseline")


if __name__ == "__main__":
    main()
