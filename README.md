# WASP Runtime

Convert any dense transformer to ultra-sparse WASP format for 2-3x faster inference.

## Status: Early PoC

The conversion pipeline runs end-to-end on GPT-2 Small (124M params) in 22 seconds on M4 Pro.

## Quick Start

```bash
pip install -r requirements.txt
python -u poc/run_conversion_poc.py
```

## Architecture

Dense FFN → Profiling → KLT-SVD Decomposition → Expert Clustering → Router Init → WASP Model
