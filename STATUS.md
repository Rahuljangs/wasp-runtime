# WASP Runtime -- Project Status

**Last updated: July 2026**

## What This Project Is

A conversion engine that transforms any pre-trained dense transformer (GPT-2, Llama, Mistral, etc.) into WASP sparse format for cheaper inference. Also includes a Living Agent memory system.

## Repository Structure

```
wasp_runtime/
  profiler.py            # Activation profiler for calibration
  decomposer.py          # SVD decomposition + KD fine-tuning
  converter.py           # End-to-end dense-to-WASP conversion
  inference.py           # WASP inference engine (drop-in FFN replacement)
  als_solver.py          # Closed-form ALS solver (experimental, failed)
  memory_layer.py        # WASP persistent memory layer
  living_agent.py        # Living Agent (frozen LLM + memory)

poc/
  run_conversion_poc.py       # Basic conversion test
  run_benchmark.py            # Speed + quality benchmark
  run_e2e_distill.py          # End-to-end KD (all layers joint)
  run_single_layer_poc.py     # Single-layer conversion (proven: 1.06x)
  run_full_conversion.py      # Full 12-layer joint KD
  run_progressive_conversion.py  # Progressive layer-by-layer
  run_adaptive_conversion.py  # Adaptive per-layer strategy
  run_als_comparison.py       # 4-method comparison (ALS vs KD)
  run_realign_poc.py          # 3-method comparison (realign vs rank scaling)
  run_speed_test.py           # Inference speed benchmark
  run_living_agent_poc.py     # Living Agent memory test

EXPERIMENTS_LOG.md       # Detailed log of all experiments and findings
LIVING_AGENT_DESIGN.md   # Living Agent architecture design document
```

## Completed Experiments

### Experiment 1: Single-Layer Conversion (PROVEN)
- **Result: PPL 68.6 → 72.4 (1.06x, 6% loss)**
- 80% fewer FFN params for 6% quality degradation
- Method: SVD init + 15K KD steps
- This is the foundational proof that WASP conversion works

### Experiment 2: Full 12-Layer Conversion
| Method | PPL | Ratio | Time |
|--------|-----|-------|------|
| Joint KD (2K steps) | 832 | 12.4x | 24 min |
| Joint KD (50K steps) | 217 | 3.16x | 4.2 hrs |
| Progressive (15K/layer) | 172.5 | 2.51x | 15.3 hrs |
| **Adaptive (variable/layer)** | **81.9** | **1.19x** | 2 layers done, interrupted |

### Experiment 3: Method Comparison (3-layer PoC)
| Method | PPL | Ratio |
|--------|-----|-------|
| Standard progressive | 90.35 | 1.32x |
| Progressive + re-alignment | 88.71 | 1.29x |
| **Rank scaling + polish** | **87.98** | **1.28x (best)** |

### Experiment 4: ALS Closed-Form (FAILED)
- ALS made things WORSE (PPL 37M vs SVD baseline 12K)
- GELU nonlinearity breaks closed-form linear algebra
- **Lesson: gradient descent (KD) is unavoidable for nonlinear problems**

### Experiment 5: Living Agent Memory
- WASP modulation approach: 40% recall (too weak)
- Context injection approach: 67% recall (works for CEO + office location)
- **Lesson: don't fight frozen LLM weights; feed it the right context**

## Key Findings

1. **Single-layer conversion is near-perfect (1.06x)** -- the architecture works
2. **Full-model conversion is an optimization problem** -- best so far 1.28x (3 layers), 2.51x (12 layers)
3. **Rank scaling helps** -- harder layers need higher rank (256→384)
4. **Re-alignment after each layer helps** -- modest but consistent improvement
5. **Closed-form approaches fail** -- GELU nonlinearity requires gradient descent
6. **Living Agent context injection works** -- WASP PKM as retrieval engine, not weight modifier

## How to Resume

### Continue Adaptive Conversion
```bash
git clone https://github.com/Rahuljangs/wasp-runtime.git
cd wasp-runtime
pip install -r requirements.txt

# Resume adaptive (2 layers done, 10 remaining):
python -u poc/run_adaptive_conversion.py --resume
```

### Run Living Agent
```bash
python -u poc/run_living_agent_poc.py
```

### Run Any Benchmark
```bash
python -u poc/run_single_layer_poc.py      # proven 1.06x result
python -u poc/run_realign_poc.py           # 3-method comparison
python -u poc/run_speed_test.py            # inference speed
```

## What to Work On Next

Priority order:
1. **Full 12-layer conversion with rank scaling + re-alignment** -- combine winning strategies
2. **Test on Llama/Mistral** -- prove the converter is model-agnostic  
3. **Living Agent with WASP PKM retrieval + context injection** -- proper memory system
4. **Custom Triton kernels** -- make WASP inference actually faster than dense

## Related Repository

**SparseLLM** (https://github.com/Rahuljangs/SparseLLM) -- Training WASP architecture from scratch. Contains the core WASP modules, Phase 0/1 training, and benchmarks.
