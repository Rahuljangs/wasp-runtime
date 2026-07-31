"""
Bias compensation + KD fine-tuning test on TinyLlama-1.1B.

Pipeline:
1. Profile neuron importance (activation magnitude)
2. Prune 10% least important neurons per layer
3. Add mean bias compensation to each layer
4. KD fine-tune bias vectors for 500 and 1000 steps
5. KD fine-tune down_proj weights + bias for 500 steps
"""
import sys, os, gc
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import math, time
from copy import deepcopy
from transformers import AutoModelForCausalLM, AutoTokenizer

device = torch.device("mps" if torch.backends.mps.is_available() else
                      "cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# --- Load model + data ---
print("Loading TinyLlama-1.1B...")
model = AutoModelForCausalLM.from_pretrained(
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0", torch_dtype=torch.float32
).to(device).eval()
tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

from datasets import load_dataset
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

test_text = "\n".join(r for r in ds["test"]["text"] if r.strip())
test_ids = torch.tensor(tokenizer.encode(test_text)[:20000], dtype=torch.long)
test_data = test_ids[:len(test_ids) // 128 * 128].view(-1, 128)

cal_text = "\n".join(r for r in ds["train"]["text"] if r.strip())
cal_ids = torch.tensor(tokenizer.encode(cal_text)[:32000], dtype=torch.long)
cal_data = cal_ids[:len(cal_ids) // 128 * 128].view(-1, 128)
del ds; gc.collect()

SEQ = 128
N_CAL_BATCHES = 4
PRUNE_FRAC = 0.10

d_ff = model.config.intermediate_size
n_layers = model.config.num_hidden_layers
vocab = model.config.vocab_size
n_keep = int(d_ff * (1 - PRUNE_FRAC))


def eval_ppl(m, data):
    m.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(data), 2):
            b = data[i:i+2].to(device)
            logits = m(b[:, :-1]).logits
            loss = F.cross_entropy(
                logits.reshape(-1, vocab), b[:, 1:].reshape(-1), reduction="sum"
            )
            total_loss += loss.float().item()
            total_tokens += b[:, 1:].numel()
    return math.exp(min(total_loss / total_tokens, 100))


# --- Step 0: Dense baseline ---
print("Evaluating dense baseline...")
dense_ppl = eval_ppl(model, test_data)
print(f"  Dense PPL: {dense_ppl:.2f}")

# --- Step 1: Profile neuron importance ---
print("\nProfiling neuron importance...")
importance = {}
for idx in range(n_layers):
    accum = []
    def make_hook(storage):
        def hook(m, inp, out):
            storage.append(out.detach().abs().mean(dim=(0, 1)).cpu())
        return hook
    h = model.model.layers[idx].mlp.gate_proj.register_forward_hook(make_hook(accum))
    with torch.no_grad():
        model(cal_data[:N_CAL_BATCHES].to(device))
    h.remove()
    importance[idx] = torch.stack(accum).mean(0)
print(f"  Profiled {n_layers} layers")

# --- Step 2: Collect dense MLP outputs for bias computation ---
print("\nCollecting dense MLP outputs for bias...")
dense_mlp_outputs = {}
for idx in range(n_layers):
    outputs = []
    def make_hook_out(storage):
        def hook(m, args, out):
            storage.append(out.detach().reshape(-1, out.shape[-1]).cpu())
        return hook
    h = model.model.layers[idx].mlp.register_forward_hook(make_hook_out(outputs))
    with torch.no_grad():
        model(cal_data[:N_CAL_BATCHES].to(device))
    h.remove()
    dense_mlp_outputs[idx] = torch.cat(outputs)[:2048].float()
print(f"  Collected outputs for {n_layers} layers")

# --- Step 3: Build pruned student with bias compensation ---
print(f"\nPruning {PRUNE_FRAC*100:.0f}% neurons + bias compensation...")


class BiasCompensatedMLP(nn.Module):
    def __init__(self, mlp, bias_vec):
        super().__init__()
        self.mlp = mlp
        self.bias = nn.Parameter(bias_vec.clone(), requires_grad=False)

    def forward(self, x, **kwargs):
        return self.mlp(x) + self.bias


student = deepcopy(model).to(device)

for idx in range(n_layers):
    keep = importance[idx].argsort(descending=True)[:n_keep]
    mask = torch.zeros(d_ff, device=device)
    mask[keep] = 1.0

    mlp = student.model.layers[idx].mlp
    mlp.gate_proj.weight.data *= mask.unsqueeze(1)
    mlp.up_proj.weight.data *= mask.unsqueeze(1)
    mlp.down_proj.weight.data *= mask.unsqueeze(0)

    # Collect pruned MLP output
    pruned_out_list = []
    h = student.model.layers[idx].mlp.register_forward_hook(make_hook_out(pruned_out_list))
    with torch.no_grad():
        student(cal_data[:N_CAL_BATCHES].to(device))
    h.remove()
    pruned_out = torch.cat(pruned_out_list)[:2048].float()

    bias_vec = (dense_mlp_outputs[idx] - pruned_out).mean(dim=0).to(device)
    student.model.layers[idx].mlp = BiasCompensatedMLP(mlp, bias_vec)

del dense_mlp_outputs; gc.collect()

prune_bias_ppl = eval_ppl(student, test_data)
print(f"  Pruned + bias PPL: {prune_bias_ppl:.2f}  ({prune_bias_ppl/dense_ppl:.2f}x)")


# --- Step 4: KD fine-tuning ---
def run_kd(teacher, student_base, train_data, n_steps, lr, label,
           train_weights=False):
    """KD with either bias-only or bias+down_proj training."""
    s = deepcopy(student_base).to(device)
    teacher.eval()
    s.train()

    trainable = []
    for layer in s.model.layers:
        if hasattr(layer.mlp, "bias"):
            layer.mlp.bias.requires_grad_(True)
            trainable.append(layer.mlp.bias)
        if train_weights:
            inner = layer.mlp.mlp if hasattr(layer.mlp, "mlp") else layer.mlp
            inner.down_proj.weight.requires_grad_(True)
            trainable.append(inner.down_proj.weight)

    n_params = sum(p.numel() for p in trainable)
    print(f"\n{label}")
    print(f"  Trainable: {n_params:,} params")

    optimizer = torch.optim.Adam(trainable, lr=lr)
    T = 2.0
    t0 = time.time()

    for step in range(n_steps):
        batch_idx = torch.randint(0, len(train_data), (2,))
        batch = train_data[batch_idx].to(device)
        x = batch[:, :-1]

        with torch.no_grad():
            t_probs = F.softmax(teacher(x).logits / T, dim=-1)

        s_logits = s(x).logits
        s_log_probs = F.log_softmax(s_logits / T, dim=-1)
        loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (T ** 2)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        if (step + 1) % 100 == 0:
            print(f"    step {step+1}/{n_steps}  kl={loss.item():.4f}")

    elapsed = time.time() - t0
    ppl_val = eval_ppl(s, test_data)
    print(f"  Result: PPL={ppl_val:.2f}  ({ppl_val/dense_ppl:.2f}x)  [{elapsed:.0f}s]")
    del s; gc.collect()
    return ppl_val, elapsed


# Experiment A: Bias-only KD, 500 steps
ppl_a, t_a = run_kd(model, student, cal_data, 500, lr=5e-3,
                     label="KD 500 steps (bias only)", train_weights=False)

# Experiment B: Bias-only KD, 1000 steps
ppl_b, t_b = run_kd(model, student, cal_data, 1000, lr=5e-3,
                     label="KD 1000 steps (bias only)", train_weights=False)

# Experiment C: down_proj + bias KD, 500 steps
ppl_c, t_c = run_kd(model, student, cal_data, 500, lr=1e-4,
                     label="KD 500 steps (down_proj + bias)", train_weights=True)

# --- Final summary ---
print(f"\n{'='*60}")
print("FINAL COMPARISON  (TinyLlama-1.1B, 10% neuron pruning)")
print(f"{'='*60}")
print(f"  Dense baseline:             {dense_ppl:.2f}")
print(f"  Pruned + mean bias:         {prune_bias_ppl:.2f}  ({prune_bias_ppl/dense_ppl:.2f}x)")
print(f"  + KD 500  (bias only):      {ppl_a:.2f}  ({ppl_a/dense_ppl:.2f}x)  [{t_a:.0f}s]")
print(f"  + KD 1000 (bias only):      {ppl_b:.2f}  ({ppl_b/dense_ppl:.2f}x)  [{t_b:.0f}s]")
print(f"  + KD 500  (down_proj+bias): {ppl_c:.2f}  ({ppl_c/dense_ppl:.2f}x)  [{t_c:.0f}s]")
gap_baseline = prune_bias_ppl - dense_ppl
if ppl_a < prune_bias_ppl:
    print(f"\n  Best KD (500 bias): closed {(prune_bias_ppl-ppl_a)/gap_baseline*100:.1f}% of gap")
if ppl_b < prune_bias_ppl:
    print(f"  Best KD (1k bias):  closed {(prune_bias_ppl-ppl_b)/gap_baseline*100:.1f}% of gap")
if ppl_c < prune_bias_ppl:
    print(f"  Best KD (weights):  closed {(prune_bias_ppl-ppl_c)/gap_baseline*100:.1f}% of gap")
print("DONE")
