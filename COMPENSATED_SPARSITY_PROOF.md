# Compensated Neuron Sparsity: Mathematical Proof for Near-Zero Loss

## The Problem

When we drop neurons from an FFN, the missing signal causes quality loss:

```
Dense:  y = act(x @ W1_all) @ W2_all
Sparse: y' = act(x @ W1_active) @ W2_active
Error:  e = y - y' = act(x @ W1_dropped) @ W2_dropped
```

Current approach: just accept the error.
New approach: **COMPENSATE** for the dropped neurons.

## Three Compensation Methods (Least to Most Powerful)

### Method 1: Mean Compensation (Bias Correction)

**Idea:** Precompute the average contribution of each expert group on
calibration data. When an expert is dropped, add its average output as a bias.

**Math:**

Let E_k(x) = contribution of expert k for input x:
```
E_k(x) = act(x @ W1_k) @ W2_k    where W1_k, W2_k are expert k's weights
```

Precompute on calibration set {x_1, ..., x_N}:
```
mu_k = (1/N) * sum_i E_k(x_i)     -- average output of expert k [d_model vector]
```

At inference, for any token x:
```
y_compensated = sum_{active k} E_k(x) + sum_{inactive k} mu_k
```

**Error analysis:**
```
error = sum_{inactive k} (E_k(x) - mu_k)
E[||error||^2] = sum_{inactive k} Var(E_k)
```

The error equals the VARIANCE of dropped experts around their mean.
If experts have low variance (they do roughly the same thing for all inputs),
this error is very small.

**Complexity:** One vector addition per layer. Zero compute cost.

### Method 2: Linear Compensation (Input-Dependent Correction)

**Idea:** Fit a small linear model that predicts each expert's output from
the input. Use this approximation instead of dropping entirely.

**Math:**

For each expert k, solve on calibration data:
```
A_k = argmin ||E_k(X) - X @ A_k||_F     (least squares)
A_k = pinv(X) @ E_k(X)                   [d_model, d_model]
```

At inference:
```
y_compensated = sum_{active k} E_k(x) + sum_{inactive k} (x @ A_k)
```

**Error analysis:**
```
error = sum_{inactive k} (E_k(x) - x @ A_k)
```

This is the RESIDUAL after removing the linear component of the expert's
output. For a well-conditioned linear system, this residual is much smaller
than the full output.

**Complexity:** One d_model x d_model matmul per dropped expert per layer.
For n_dropped experts with shared projection: [d_model, n_dropped * d_model].
Still much cheaper than the full expert computation.

But this requires storing an A_k matrix per expert -- potentially large.

### Method 3: OBS Compensation (Provably Optimal, from SparseGPT)

**Idea:** When dropping neurons, ADJUST the remaining neurons' output weights
to optimally compensate, using the Hessian of the reconstruction loss.

**Math (from Optimal Brain Surgeon):**

The FFN output before the down-projection is:
```
h = act(x @ W1)     -- [d_ff] hidden activations
y = h @ W2           -- [d_model] output  (W2 is [d_ff, d_model])
```

When we drop neuron set M from h, the optimal update to W2 for the
remaining neurons to minimize ||y - y'||^2 is:

```
For each dropped neuron m:
  delta_W2 = -(w2_m / [H^-1]_mm) * H^-1_:,m
  
Where H = h^T @ h  (the Hessian of the reconstruction loss)
```

This is the SparseGPT formula adapted for neuron dropping.

**Why this is provably optimal:**

The reconstruction loss is:
```
L(W2) = ||y_dense - h_active @ W2_active||^2
```

This is a QUADRATIC function in W2_active. For quadratics, the minimum
has a closed-form solution:
```
W2_active_optimal = pinv(h_active) @ y_dense
```

Or equivalently via OBS: iteratively adjust remaining weights as each
neuron is dropped. Both arrive at the same optimal solution.

**Error bound:**

The minimum achievable reconstruction error when dropping neurons M is:
```
L_min = sum_{m in M} w2_m^2 / [H^-1]_mm
```

This is DETERMINISTIC and computable before actually dropping.
We can use this to SELECT which neurons to drop (drop those with lowest error).

**Complexity:** Requires computing H^-1 once (O(d_ff^2) per layer on calibration).
The actual compensation is just updating W2 rows (instant).

## The Proposed Algorithm: Compensated Expert Sparsity (CES)

Combining all three insights into a single pipeline:

```
STEP 1: Profile (same as current)
  - Run calibration data
  - Record neuron activations
  - Classify shared vs routed
  - Cluster into expert groups

STEP 2: Compute compensation data (NEW, one-time)
  For each expert group k:
    a) Mean compensation: mu_k = mean(expert_k(x)) over calibration
    b) Hessian: H_k = activations^T @ activations
    c) OBS updates: delta_W2 for optimal remaining-weight adjustment

STEP 3: At inference, for each token (NEW):
  a) Route to top-k experts (same as current)
  b) Compute active experts normally (same as current)
  c) For inactive experts, ADD their mean compensation mu_k (NEW - zero cost)
  d) Active experts use ADJUSTED W2 weights (OBS-compensated) (NEW - zero cost)

STEP 4: Result
  The output is y = active_computation + inactive_mean_compensation
  Error ≈ sum_{inactive} Var(expert_k) -- only the irreducible variance
```

## Expected Quality Improvement

| Method | Error Source | Expected PPL Ratio |
|--------|------------|-------------------|
| Current (no compensation) | Full magnitude of dropped neurons | 2.72x at 79% active |
| + Mean compensation | Variance of dropped neurons only | ~1.3-1.5x (estimated) |
| + OBS weight adjustment | Optimal residual after compensation | ~1.05-1.15x (estimated) |

## Why This Should Work (Intuitive Argument)

1. **Most neurons contribute a CONSISTENT signal** across different inputs.
   The input-dependent variation is much smaller than the average.
   
2. **Mean compensation captures the bulk.** If expert k always contributes
   roughly the same output (mean mu_k), then adding mu_k when the expert
   is dropped captures most of the signal for free.

3. **OBS handles the rest.** The remaining error (variance around the mean)
   is absorbed by adjusting the active neurons' weights, which are already
   being computed anyway.

4. **The combination is provably optimal** for linear systems and near-optimal
   for the post-activation case.

## Implementation Plan

1. Add `compute_compensations()` to neuron partitioner:
   - Compute mu_k for each expert on calibration data
   - Compute OBS weight adjustments for W2

2. Update SparseFFN to apply compensations:
   - Add inactive experts' mean contributions
   - Use adjusted W2 for active experts

3. Test: measure PPL at 75% active WITH compensation vs WITHOUT

Total implementation: ~100 lines of code.
Expected test time: ~5 minutes on M4 Pro.
