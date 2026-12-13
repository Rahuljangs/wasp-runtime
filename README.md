# WASP Runtime

This `v2` research branch also retains a TinyLlama bias-compensation/distillation experiment. Use the [main branch](https://github.com/Rahuljangs/wasp-runtime) for the default project overview.

Experimental dense-to-sparse FFN conversion and persistent-memory research, with recorded experiments on GPT-2 Small (124M parameters).

## Status: Early PoC

The conversion pipeline includes SVD initialization, knowledge distillation, and neuron-partitioning experiments. Support for arbitrary dense transformers and a quality-matched inference speedup have not been established.

### Recorded results and limits

- [STATUS.md](STATUS.md) reports single-layer conversion from perplexity **68.6 to 72.4** (about **1.06×**, higher is worse), and full 12-layer progressive conversion at **172.5** (**2.51×** the dense baseline). The adaptive result covers only two converted layers.
- The later [534b551 experiment report](https://github.com/Rahuljangs/wasp-runtime/commit/534b551a3e10c34d51716693355ced78a5c1b6ed) records **2.71× perplexity** for OBS-style compensation and weight-space clustering. This is a historical quality-loss result, not a speedup. The current comparison script mutates the teacher in its baseline setup instead of the copied baseline model; that harness needs correction and a rerun before relying on its method comparison. Its compensation is a simplified averaged-weight adjustment, not a full SparseGPT implementation.
- [run_speed_test.py](poc/run_speed_test.py) measures forward-pass throughput using SVD initialization without distillation or a quality check. It does **not** demonstrate a 2–3× speedup at matched quality or autoregressive generation speed.

These are retained experiment reports, not results freshly reproduced for this release. See [EXPERIMENTS_LOG.md](EXPERIMENTS_LOG.md) for failed SVD/ALS approaches and conversion limitations. Broader model support and optimized sparse kernels remain research work.

## Quick Start

```bash
pip install -r requirements.txt
python -u poc/run_conversion_poc.py
```

## Architecture

Dense FFN → Profiling → KLT-SVD Decomposition → Expert Clustering → Router Init → WASP Model

## Related project

[WASP LLM](https://github.com/Rahuljangs/wasp-llm) contains the sparse architecture and training-from-scratch experiments. This runtime repository explores converting existing dense models.

## License

This repository's original code and documentation are available under the [MIT License](LICENSE), copyright (c) 2026 Rahul Jangir. Dependencies, downloaded model weights, tokenizers, and datasets retain their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dependencies and research attribution.
