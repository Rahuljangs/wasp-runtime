# WASP Runtime -- Experiments Log

Everything we tested, what worked, what didn't, and why.

---

## Experiment 1: Pure SVD Decomposition (FAILED)

**What:** Decompose dense FFN weights via truncated SVD into shared W_down/W_up + expert signatures.

**Result:** PPL 12,613 → 677,516 (complete garbage)

**Why it failed:**
- GPT-2's weight matrices have flat singular value spectra
- Rank-64 captures only 15.8% of variance, rank-256 captures 49%
- SVD optimizes matrix approximation, but FFN has nonlinear activation (GELU) in the middle
- Optimizing the wrong objective: minimizing ||W - W_approx|| doesn't minimize ||FFN(x) - WASP(x)||

**Lesson:** Low-rank matrix decomposition is necessary for initialization but catastrophically insufficient on its own. The nonlinearity makes the problem fundamentally harder than linear algebra can solve.

---

## Experiment 2: SVD + Per-Layer KD (PARTIAL SUCCESS)

**What:** Decompose via SVD, then fine-tune each layer's WASP params independently to match dense FFN outputs.

**Result per layer:** PPL 68.6 → 72.4 (1.05x) -- near perfect!

**Result all 12 layers:** PPL 68.6 → 832 (12.4x) -- terrible

**Why per-layer works but all-layers fails:**
- Each layer independently matches its own dense FFN perfectly
- But errors COMPOUND across layers: 1.05^12 ≈ 1.8x in theory
- In practice, worse than multiplicative because each layer's errors push the next layer's inputs out of distribution
- The student model at layer 6 sees activations that are slightly wrong from layers 0-5, making layer 6's KD target incorrect

**Lesson:** Per-layer KD is the gold standard for single-layer quality, but doesn't scale to full model conversion without coordination.

---

## Experiment 3: End-to-End KD, All Layers Joint (MODERATE)

**What:** Convert all 12 layers, then train ALL WASP params jointly by matching the dense model's final logits (KL divergence).

**Result (2K steps):** PPL 832 (12.4x)
**Result (50K steps):** PPL 217 (3.16x)

**Why moderate:**
- End-to-end avoids the error accumulation of per-layer KD
- But the optimizer must jointly optimize 11.6M params across 12 layers
- The loss landscape is much harder -- 12 layers of nonlinearities
- Needs many more steps (50K+) to converge because the optimization space is so large

**Lesson:** End-to-end KD is the correct objective but slow to converge. The initialization matters enormously -- bad SVD init means the optimizer starts far from any good solution.

---

## Experiment 4: Progressive Layer-by-Layer (BEST SO FAR)

**What:** Convert one layer at a time (last to first), KD each to near-perfect, freeze it, then convert the next. Final end-to-end polish at the end.

**Result:** PPL 172.5 (2.51x) after 15.3 hours

**Why it works better:**
- Each layer is KD'd with the rest of the model in its FINAL state (already-converted layers are frozen)
- No error accumulation between steps because each layer trains with accurate context
- Progressive approach: later layers (easier) are done first, earlier layers (harder) train last with the correct downstream context
- End-to-end polish at the end fixes any remaining inter-layer misalignment

**Why it's still 2.51x not 1.05x:**
- Early layers (0-2) are fundamentally harder -- they process raw embeddings with full-rank information
- 15K steps per layer may not be enough for early layers (they need 20K-30K)
- The polish step (10K) could be longer

**Lesson:** Progressive conversion is the best architecture for the conversion pipeline. Quality is primarily limited by early-layer difficulty and total compute.

---

## Experiment 5: Adaptive Conversion (IN PROGRESS)

**What:** Like progressive, but each layer tries multiple strategies (rank 256/384, steps 5K/10K/20K, different LR) and picks the one that stays within 8% degradation.

**Result so far (2 layers):** PPL 81.9 (1.19x) after layers 11+10

**Why promising:**
- Layer 11 accepted at "standard" (10K steps, rank 256): +7.5%
- Layer 10 needed "high-rank-long" (20K steps, rank 384): +10.9% (exceeded 8% target)
- Adaptive approach reveals which layers are hard and gives them more resources

**Pending:** 10 more layers + polish

---

## Experiment 6: ALS Closed-Form Solver (FAILED)

**What:** Instead of gradient descent (KD), solve for expert signatures analytically using Alternating Least Squares on calibration data.

**Result:** PPL 37,273,405 (543,019x) -- catastrophically worse than SVD alone

**Why it failed:**
- The GELU inverse approximation is numerically unstable for negative/near-zero values
- Least squares solution for d and u produces extreme values that blow up the output
- Damping (0.5) wasn't enough to prevent oscillation between iterations
- The assumption that d and u can be solved independently per rank dimension ignores correlations
- K-means clustering with 1024 clusters on 4096 samples = ~4 samples per expert (not enough for stable least squares)

**What partially worked:** ALS + 1K KD got to PPL 583 (8.5x). The KD partially recovered from the bad ALS init, but started from a much worse point than pure SVD init.

**Lesson:** Closed-form solutions for nonlinear problems are extremely hard to stabilize. The GELU nonlinearity breaks all linear algebra assumptions. KD (gradient descent) remains necessary because it directly optimizes the actual objective through the nonlinearity.

---

## Key Principles Discovered

1. **The nonlinearity is the enemy.** Every approach that ignores GELU fails. SVD fails. ALS fails. Only methods that backprop THROUGH the activation (KD) work.

2. **Initialization matters enormously.** SVD gives a decent starting point for KD. ALS gives a terrible one. Identity init (d=1, u=1) is actually the best starting point because it makes WASP behave like a simple low-rank FFN.

3. **Progressive > Joint > Per-layer.** Progressive conversion gives each layer the right context. Joint training has the right objective but hard optimization. Per-layer has easy optimization but wrong context.

4. **Early layers are harder.** Layers 0-2 need more rank and more KD steps. Layers 9-11 convert easily. This matches intuition: early layers process raw embeddings (full-rank information), later layers work on increasingly compressed representations.

5. **More compute always helps.** Every experiment shows diminishing but consistent returns from more KD steps. There's no magic shortcut -- the optimizer needs time to learn through the nonlinearity.

---

## Open Questions

1. Can we find a better initialization than SVD + identity experts? Something that accounts for GELU?
2. Would a higher rank (384-512) with fewer experts give better results than rank 256 with more experts?
3. Can we convert attention layers too? (The Gemini research says yes, but untested)
4. Does this work on Llama/Mistral with SiLU activation? (Should work, untested)
5. Is there a way to do "surgical" conversion -- only convert the easy layers and keep hard layers dense?
