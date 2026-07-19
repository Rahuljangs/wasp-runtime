"""Method D+ : Progressive conversion with inter-layer re-alignment.

After each new layer is converted and KD'd, ALL previously converted 
layers are briefly unfrozen and jointly fine-tuned. This prevents 
error accumulation by re-aligning layers to work together.

Quick PoC: test on last 3 layers only (11, 10, 9) to see if 
re-alignment reduces compounding error vs standard progressive.

Usage:
    python -u poc/run_realign_poc.py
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

SEQ_LEN = 128
BATCH_SIZE = 4


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def prepare_data(split, max_tokens):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n".join(row for row in ds["text"] if row.strip())
    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode(text, disallowed_special=())[:max_tokens]
    n = len(tokens) // SEQ_LEN
    return torch.tensor(tokens[:n * SEQ_LEN], dtype=torch.long).view(n, SEQ_LEN)


@torch.no_grad()
def measure_ppl(model, data, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for i in range(0, len(data), 8):
        batch = data[i:i+8].to(device)
        x, y = batch[:, :-1], batch[:, 1:]
        logits = model(x).logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               y.reshape(-1), reduction="sum")
        total_loss += loss.float().item()
        total_tokens += y.numel()
    return math.exp(min(total_loss / total_tokens, 100))


def convert_layer(model, layer_idx, cal_ids, device, rank=256):
    from wasp_runtime.profiler import LayerProfile
    from wasp_runtime.decomposer import FFNDecomposer
    from wasp_runtime.inference import WASPInferenceFFN, WASPMLPWrapper

    block = model.transformer.h[layer_idx]
    mlp = block.mlp
    if not hasattr(mlp, 'c_fc'):
        return None

    W1 = mlp.c_fc.weight.detach().cpu()
    W2 = mlp.c_proj.weight.detach().cpu()
    b2 = mlp.c_proj.bias.detach().cpu() if mlp.c_proj.bias is not None else None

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
    return wasp_ffn


def kd_train(teacher, student, wasp_ffns, train_data, device,
             n_steps=10000, lr=1e-3, label=""):
    """KD training on specified WASP FFNs (can be one or many)."""
    teacher.eval(); student.train()

    for p in student.parameters():
        p.requires_grad_(False)

    trainable = []
    for ffn in wasp_ffns:
        for p in ffn.parameters():
            p.requires_grad_(True)
            trainable.append(p)

    optimizer = torch.optim.Adam(trainable, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_steps, eta_min=lr/50)

    temperature = 2.0
    best_loss = float("inf")
    t0 = time.time()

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

        if loss.item() < best_loss:
            best_loss = loss.item()

        if (step+1) % max(n_steps//4, 1) == 0:
            print(f"      {label} step {step+1}/{n_steps}: "
                  f"kl={loss.item():.1f} best={best_loss:.1f}")

    for p in trainable:
        p.requires_grad_(False)
    student.eval()
    elapsed = time.time() - t0
    return best_loss, elapsed


def main():
    device = get_device()
    print(f"Device: {device}\n")

    from transformers import GPT2LMHeadModel

    teacher = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()

    print("Preparing data...")
    train_data = prepare_data("train", max_tokens=200000)
    test_data = prepare_data("test", max_tokens=50000)
    cal_ids = train_data[:32]

    dense_ppl = measure_ppl(teacher, test_data, device)
    print(f"Dense GPT-2 PPL: {dense_ppl:.2f}")

    test_layers = [11, 10, 9]  # quick 3-layer test

    # =====================================================
    # METHOD 1: Standard progressive (no re-alignment)
    # =====================================================
    print(f"\n{'='*60}")
    print("METHOD 1: Standard Progressive (baseline)")
    print(f"{'='*60}")

    student1 = deepcopy(teacher).to(device)
    ffns1 = []
    t0 = time.time()

    for layer_idx in test_layers:
        print(f"\n  Layer {layer_idx}:")
        ffn = convert_layer(student1, layer_idx, cal_ids, device)
        ppl_pre = measure_ppl(student1, test_data, device)
        print(f"    Pre-KD:  PPL={ppl_pre:.1f}")

        _, elapsed = kd_train(teacher, student1, [ffn], train_data, device,
                              n_steps=10000, lr=1e-3, label=f"L{layer_idx}")
        ffns1.append(ffn)

        ppl_post = measure_ppl(student1, test_data, device)
        print(f"    Post-KD: PPL={ppl_post:.1f} ({ppl_post/dense_ppl:.2f}x) [{elapsed:.0f}s]")

    time1 = time.time() - t0
    ppl1 = measure_ppl(student1, test_data, device)
    print(f"\n  Standard 3-layer result: PPL={ppl1:.2f} ({ppl1/dense_ppl:.2f}x) [{time1:.0f}s]")
    del student1

    # =====================================================
    # METHOD 2: Progressive + Re-alignment
    # =====================================================
    print(f"\n{'='*60}")
    print("METHOD 2: Progressive + Re-alignment (NEW)")
    print(f"{'='*60}")

    student2 = deepcopy(teacher).to(device)
    ffns2 = []
    t0 = time.time()

    for i, layer_idx in enumerate(test_layers):
        print(f"\n  Layer {layer_idx}:")
        ffn = convert_layer(student2, layer_idx, cal_ids, device)
        ppl_pre = measure_ppl(student2, test_data, device)
        print(f"    Pre-KD:  PPL={ppl_pre:.1f}")

        # KD this layer alone
        _, elapsed = kd_train(teacher, student2, [ffn], train_data, device,
                              n_steps=10000, lr=1e-3, label=f"L{layer_idx}")
        ffns2.append(ffn)

        ppl_solo = measure_ppl(student2, test_data, device)
        print(f"    Post-KD: PPL={ppl_solo:.1f} ({ppl_solo/dense_ppl:.2f}x) [{elapsed:.0f}s]")

        # Re-align ALL converted layers together
        if len(ffns2) > 1:
            print(f"    Re-aligning {len(ffns2)} layers jointly...")
            _, elapsed = kd_train(teacher, student2, ffns2, train_data, device,
                                  n_steps=3000, lr=5e-4, label="realign")
            ppl_aligned = measure_ppl(student2, test_data, device)
            print(f"    Post-align: PPL={ppl_aligned:.1f} ({ppl_aligned/dense_ppl:.2f}x) [{elapsed:.0f}s]")

    time2 = time.time() - t0
    ppl2 = measure_ppl(student2, test_data, device)
    print(f"\n  Re-aligned 3-layer result: PPL={ppl2:.2f} ({ppl2/dense_ppl:.2f}x) [{time2:.0f}s]")
    del student2

    # =====================================================
    # METHOD 3: Progressive + Higher rank for later layers
    # =====================================================
    print(f"\n{'='*60}")
    print("METHOD 3: Progressive + Rank scaling")
    print(f"{'='*60}")

    student3 = deepcopy(teacher).to(device)
    ffns3 = []
    ranks = {11: 256, 10: 320, 9: 384}  # increasing rank for harder layers
    t0 = time.time()

    for layer_idx in test_layers:
        rank = ranks[layer_idx]
        print(f"\n  Layer {layer_idx} (rank={rank}):")
        ffn = convert_layer(student3, layer_idx, cal_ids, device, rank=rank)
        ppl_pre = measure_ppl(student3, test_data, device)
        print(f"    Pre-KD:  PPL={ppl_pre:.1f}")

        _, elapsed = kd_train(teacher, student3, [ffn], train_data, device,
                              n_steps=10000, lr=1e-3, label=f"L{layer_idx}")
        ffns3.append(ffn)

        ppl_post = measure_ppl(student3, test_data, device)
        print(f"    Post-KD: PPL={ppl_post:.1f} ({ppl_post/dense_ppl:.2f}x) [{elapsed:.0f}s]")

    # Joint polish
    print(f"\n    Joint polish (3K steps)...")
    kd_train(teacher, student3, ffns3, train_data, device,
             n_steps=3000, lr=5e-4, label="polish")

    time3 = time.time() - t0
    ppl3 = measure_ppl(student3, test_data, device)
    print(f"\n  Rank-scaled 3-layer result: PPL={ppl3:.2f} ({ppl3/dense_ppl:.2f}x) [{time3:.0f}s]")
    del student3

    # =====================================================
    # COMPARISON
    # =====================================================
    print(f"\n{'='*60}")
    print("COMPARISON: 3-Layer Conversion (Layers 9-11)")
    print(f"{'='*60}")
    print(f"\n  Dense GPT-2: {dense_ppl:.2f}")
    print(f"\n  {'Method':<35} {'PPL':>8} {'Ratio':>7} {'Time':>7}")
    print(f"  {'-'*58}")
    print(f"  {'1. Standard progressive':<35} {ppl1:>8.2f} {ppl1/dense_ppl:>6.2f}x {time1:>6.0f}s")
    print(f"  {'2. Progressive + re-alignment':<35} {ppl2:>8.2f} {ppl2/dense_ppl:>6.2f}x {time2:>6.0f}s")
    print(f"  {'3. Rank scaling + polish':<35} {ppl3:>8.2f} {ppl3/dense_ppl:>6.2f}x {time3:>6.0f}s")

    best = min(ppl1, ppl2, ppl3)
    best_name = ["Standard", "Re-alignment", "Rank scaling"][[ppl1,ppl2,ppl3].index(best)]
    print(f"\n  Best: {best_name} at {best:.2f} PPL ({best/dense_ppl:.2f}x)")

    improvement = (ppl1 - best) / ppl1 * 100
    if improvement > 5:
        print(f"  → {improvement:.1f}% improvement over standard!")
    elif improvement > 0:
        print(f"  → {improvement:.1f}% improvement (modest)")
    else:
        print(f"  → No improvement -- standard progressive is already optimal")


if __name__ == "__main__":
    main()
