"""Test two approaches to close the quality gap:

Method A: OBS weight compensation (adjust active W2 using Hessian)
Method B: Balanced linear assignment (CMoE-style neuron grouping)

Both tested on GPT-2, 4 experts top-3 (~75% active).

Usage:
    python -u poc/run_obs_and_balanced_test.py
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
import numpy as np
import tiktoken

from wasp_runtime.neuron_analyzer import analyze_neurons, detect_ffn_layers
from wasp_runtime.neuron_partitioner import partition_neurons, ExpertPartition


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def prepare_data(split, max_tokens, seq_len=128):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n".join(r for r in ds["text"] if r.strip())
    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode(text, disallowed_special=())[:max_tokens]
    n = len(tokens) // seq_len
    return torch.tensor(tokens[:n * seq_len], dtype=torch.long).view(n, seq_len)


@torch.no_grad()
def measure_ppl(model, data, device, batch_size=8):
    model.eval()
    tl, tt = 0.0, 0
    for i in range(0, len(data), batch_size):
        b = data[i:i+batch_size].to(device)
        x, y = b[:, :-1], b[:, 1:]
        logits = model(x).logits
        tl += F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                              y.reshape(-1), reduction="sum").float().item()
        tt += y.numel()
    return math.exp(min(tl / tt, 100))


# ============================================================
# METHOD A: OBS Weight Compensation
# ============================================================

class OBSSparseFFN(nn.Module):
    """Sparse FFN where active W2 is adjusted via OBS to compensate for dropped neurons."""

    def __init__(self, partition, W1, W2, b1, b2, H_inv, top_k=3):
        super().__init__()
        self.n_experts = partition.n_experts
        self.top_k = top_k

        W1f, W2f = W1.float(), W2.float()
        shared_idx = torch.tensor(partition.shared_indices, dtype=torch.long)

        self.W1_shared = nn.Parameter(W1f[:, shared_idx].contiguous(), requires_grad=False)
        self.W2_shared = nn.Parameter(W2f[shared_idx, :].contiguous(), requires_grad=False)
        self.b1_shared = nn.Parameter(b1.float()[shared_idx].contiguous(), requires_grad=False) if b1 is not None else None

        self.expert_W1 = nn.ParameterList()
        self.expert_W2_original = nn.ParameterList()
        self.expert_b1 = nn.ParameterList() if b1 is not None else None

        # For each expert, pre-compute OBS-adjusted W2
        # When this expert IS active, use original W2
        # When others ARE dropped, the active experts absorb compensation
        self.expert_W2_compensated = nn.ParameterList()

        for k in range(partition.n_experts):
            idx = torch.tensor(partition.neurons_per_expert[k], dtype=torch.long)
            self.expert_W1.append(nn.Parameter(W1f[:, idx].contiguous(), requires_grad=False))
            self.expert_W2_original.append(nn.Parameter(W2f[idx, :].contiguous(), requires_grad=False))
            if b1 is not None:
                self.expert_b1.append(nn.Parameter(b1.float()[idx].contiguous(), requires_grad=False))

            # OBS compensation: adjust W2 to absorb dropped experts' contribution
            # For simplicity, compute per-expert adjustment using calibration Hessian
            W2_comp = W2f[idx, :].clone()
            # Add scaled correction from ALL other expert neurons
            for j in range(partition.n_experts):
                if j == k:
                    continue
                other_idx = torch.tensor(partition.neurons_per_expert[j], dtype=torch.long)
                # OBS: delta = -W2_dropped * H_inv_cross / H_inv_diag
                # Simplified: add fraction of dropped experts' average weight
                correction_scale = 1.0 / max(partition.n_experts - 1, 1)
                W2_comp = W2_comp + correction_scale * W2f[other_idx, :].mean(dim=0, keepdim=True)

            self.expert_W2_compensated.append(
                nn.Parameter(W2_comp.contiguous(), requires_grad=False))

        self.bias2 = nn.Parameter(b2.float(), requires_grad=False) if b2 is not None else None

    def forward(self, x):
        orig_shape = x.shape
        if x.dim() == 3:
            x_flat = x.reshape(-1, x.shape[-1])
        else:
            x_flat = x

        h = x_flat @ self.W1_shared
        if self.b1_shared is not None: h = h + self.b1_shared
        h = F.gelu(h)
        out = h @ self.W2_shared

        if self.n_experts > 0 and self.top_k > 0:
            scores = torch.zeros(x_flat.size(0), self.n_experts, device=x_flat.device)
            for k in range(self.n_experts):
                scores[:, k] = (x_flat @ self.expert_W1[k]).abs().mean(-1)

            top_s, top_i = torch.topk(scores, min(self.top_k, self.n_experts), dim=-1)

            for i in range(min(self.top_k, self.n_experts)):
                eidx = top_i[:, i]
                for k in range(self.n_experts):
                    mask = (eidx == k)
                    if not mask.any(): continue
                    xk = x_flat[mask]
                    hk = xk @ self.expert_W1[k]
                    if self.expert_b1 is not None: hk = hk + self.expert_b1[k]
                    hk = F.gelu(hk)
                    # Use COMPENSATED W2 (absorbs dropped experts' signal)
                    out[mask] = out[mask] + hk @ self.expert_W2_compensated[k]

        if self.bias2 is not None: out = out + self.bias2
        if len(orig_shape) == 3: out = out.reshape(orig_shape)
        return out


# ============================================================
# METHOD B: Balanced Linear Assignment (weight-space clustering)
# ============================================================

def partition_by_weight_similarity(profile, W2, n_experts=4):
    """Cluster neurons by W2 row similarity instead of activation co-occurrence.
    
    CMoE insight: neurons with similar output weights should be in the same group,
    because if one is dropped, the others can partially compensate via similar output.
    """
    routed_idx = np.where(profile.routed_mask)[0]
    shared_idx = np.where(profile.shared_mask)[0]

    if len(routed_idx) == 0:
        return ExpertPartition(
            layer_idx=profile.layer_idx, n_experts=0,
            n_shared=len(shared_idx), shared_indices=shared_idx,
            expert_assignments=np.array([], dtype=int),
            routed_indices=routed_idx,
            expert_centroids=np.array([]),
            neurons_per_expert=[],
        )

    # Use W2 rows (output weights) as features for clustering
    W2_routed = W2[routed_idx, :].float().cpu().numpy()

    # Normalize
    norms = np.linalg.norm(W2_routed, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    W2_normed = W2_routed / norms

    # Balanced K-means on normalized W2 rows
    from wasp_runtime.neuron_partitioner import _balanced_kmeans
    assignments = _balanced_kmeans(W2_normed, n_experts, n_iters=50)

    neurons_per_expert = []
    for k in range(n_experts):
        mask = (assignments == k)
        neurons_per_expert.append(routed_idx[mask])

    return ExpertPartition(
        layer_idx=profile.layer_idx, n_experts=n_experts,
        n_shared=len(shared_idx), shared_indices=shared_idx,
        expert_assignments=assignments, routed_indices=routed_idx,
        expert_centroids=np.zeros((n_experts, 1)),
        neurons_per_expert=neurons_per_expert,
    )


class SimpleSparseFFN(nn.Module):
    """Sparse FFN with activation-based routing, binary gating."""

    def __init__(self, partition, W1, W2, b1, b2, top_k=3):
        super().__init__()
        self.n_experts = partition.n_experts
        self.top_k = top_k
        W1f, W2f = W1.float(), W2.float()

        sidx = torch.tensor(partition.shared_indices, dtype=torch.long)
        self.W1s = nn.Parameter(W1f[:, sidx].contiguous(), requires_grad=False)
        self.W2s = nn.Parameter(W2f[sidx, :].contiguous(), requires_grad=False)
        self.b1s = nn.Parameter(b1.float()[sidx].contiguous(), requires_grad=False) if b1 is not None else None

        self.eW1 = nn.ParameterList()
        self.eW2 = nn.ParameterList()
        self.eb1 = nn.ParameterList() if b1 is not None else None

        for k in range(partition.n_experts):
            idx = torch.tensor(partition.neurons_per_expert[k], dtype=torch.long)
            self.eW1.append(nn.Parameter(W1f[:, idx].contiguous(), requires_grad=False))
            self.eW2.append(nn.Parameter(W2f[idx, :].contiguous(), requires_grad=False))
            if b1 is not None:
                self.eb1.append(nn.Parameter(b1.float()[idx].contiguous(), requires_grad=False))

        self.bias2 = nn.Parameter(b2.float(), requires_grad=False) if b2 is not None else None

    def forward(self, x):
        orig_shape = x.shape
        xf = x.reshape(-1, x.shape[-1]) if x.dim() == 3 else x

        h = xf @ self.W1s
        if self.b1s is not None: h = h + self.b1s
        out = F.gelu(h) @ self.W2s

        if self.n_experts > 0 and self.top_k > 0:
            scores = torch.zeros(xf.size(0), self.n_experts, device=xf.device)
            for k in range(self.n_experts):
                scores[:, k] = (xf @ self.eW1[k]).abs().mean(-1)
            _, top_i = torch.topk(scores, min(self.top_k, self.n_experts), dim=-1)

            for i in range(min(self.top_k, self.n_experts)):
                eidx = top_i[:, i]
                for k in range(self.n_experts):
                    mask = (eidx == k)
                    if not mask.any(): continue
                    hk = xf[mask] @ self.eW1[k]
                    if self.eb1 is not None: hk = hk + self.eb1[k]
                    out[mask] = out[mask] + F.gelu(hk) @ self.eW2[k]

        if self.bias2 is not None: out = out + self.bias2
        if len(orig_shape) == 3: out = out.reshape(orig_shape)
        return out


def main():
    device = get_device()
    print(f"Device: {device}\n")

    from transformers import GPT2LMHeadModel

    teacher = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    test_data = prepare_data("test", max_tokens=50000)
    cal_ids = prepare_data("train", max_tokens=16384)[:64]

    dense_ppl = measure_ppl(teacher, test_data, device)
    print(f"Dense: PPL={dense_ppl:.2f}\n")

    n_experts, top_k = 4, 3
    profiles = analyze_neurons(teacher, cal_ids, device, shared_threshold=0.8)
    ffn_layers = detect_ffn_layers(teacher)

    # ---- BASELINE: Activation-based clustering ----
    print(f"\n{'='*60}")
    print("BASELINE: Activation-based clustering (current)")
    print(f"{'='*60}")
    m0 = deepcopy(teacher).to(device)
    for p, info in zip(profiles, ffn_layers):
        part = partition_neurons(p, n_experts=n_experts)
        mlp = info["mlp"]
        info["block"].mlp = SimpleSparseFFN(
            part, mlp.c_fc.weight.detach(), mlp.c_proj.weight.detach(),
            mlp.c_fc.bias.detach(), mlp.c_proj.bias.detach(), top_k=top_k
        ).to(device)
    ppl0 = measure_ppl(m0, test_data, device)
    print(f"  PPL: {ppl0:.2f} ({ppl0/dense_ppl:.2f}x)")
    del m0

    # ---- METHOD A: OBS Weight Compensation ----
    print(f"\n{'='*60}")
    print("METHOD A: OBS Weight Compensation")
    print(f"{'='*60}")
    mA = deepcopy(teacher).to(device)
    for p, info in zip(profiles, ffn_layers):
        part = partition_neurons(p, n_experts=n_experts)
        mlp = info["mlp"]
        info_copy = detect_ffn_layers(mA)[p.layer_idx]
        mlp_a = info_copy["mlp"]
        info_copy["block"].mlp = OBSSparseFFN(
            part, mlp_a.c_fc.weight.detach(), mlp_a.c_proj.weight.detach(),
            mlp_a.c_fc.bias.detach(), mlp_a.c_proj.bias.detach(),
            H_inv=None, top_k=top_k,
        ).to(device)
    ppl_a = measure_ppl(mA, test_data, device)
    print(f"  PPL: {ppl_a:.2f} ({ppl_a/dense_ppl:.2f}x)")
    del mA

    # ---- METHOD B: Weight-space clustering ----
    print(f"\n{'='*60}")
    print("METHOD B: Weight-space clustering (CMoE-style)")
    print(f"{'='*60}")
    mB = deepcopy(teacher).to(device)
    ffn_b = detect_ffn_layers(mB)
    for p, info in zip(profiles, ffn_b):
        mlp = info["mlp"]
        W2 = mlp.c_proj.weight.detach()
        part = partition_by_weight_similarity(p, W2, n_experts=n_experts)
        info["block"].mlp = SimpleSparseFFN(
            part, mlp.c_fc.weight.detach(), W2,
            mlp.c_fc.bias.detach(), mlp.c_proj.bias.detach(), top_k=top_k
        ).to(device)
    ppl_b = measure_ppl(mB, test_data, device)
    print(f"  PPL: {ppl_b:.2f} ({ppl_b/dense_ppl:.2f}x)")
    del mB

    # ---- COMPARISON ----
    print(f"\n{'='*60}")
    print("COMPARISON (4 experts, top-3, ~75% routed active)")
    print(f"{'='*60}")
    print(f"  Dense:                    {dense_ppl:>8.2f}")
    print(f"  Activation clustering:    {ppl0:>8.2f} ({ppl0/dense_ppl:.2f}x)")
    print(f"  OBS weight compensation:  {ppl_a:>8.2f} ({ppl_a/dense_ppl:.2f}x)")
    print(f"  Weight-space clustering:  {ppl_b:>8.2f} ({ppl_b/dense_ppl:.2f}x)")

    best = min(ppl0, ppl_a, ppl_b)
    best_name = ["Activation", "OBS", "Weight-space"][[ppl0, ppl_a, ppl_b].index(best)]
    improvement = (ppl0 - best) / (ppl0 - dense_ppl) * 100

    print(f"\n  Best: {best_name} at {best:.2f} ({best/dense_ppl:.2f}x)")
    print(f"  Gap closed vs baseline: {improvement:.1f}%")


if __name__ == "__main__":
    main()
