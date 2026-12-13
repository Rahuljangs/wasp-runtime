# Third-party dependencies and research attribution

The [MIT License](LICENSE) covers this repository's original code and documentation. It does not replace the licenses or usage terms of external libraries, models, tokenizers, or datasets.

## External dependencies and assets

[requirements.txt](requirements.txt) declares PyTorch, NumPy, tiktoken, Hugging Face Datasets, and Transformers. These packages are installed separately and retain their upstream license and copyright notices.

The proof-of-concept scripts download GPT-2 and, on this branch, TinyLlama model weights and tokenizer assets and use the `Salesforce/wikitext` dataset (`wikitext-2-raw-v1`). Those assets are not included in this source checkout or relicensed by this project. Consult the corresponding upstream model, tokenizer, and dataset terms before redistributing them or derived assets.

## Research references

- **Product-key routing and memory:** Guillaume Lample, Alexandre Sablayrolles, Marc'Aurelio Ranzato, Ludovic Denoyer, and Hervé Jégou, [Large Memory Layers with Product Keys](https://arxiv.org/abs/1907.05242), 2019. Product-key concepts appear in the inference and memory experiments.
- **SparseGPT / compensation:** Elias Frantar and Dan Alistarh, [SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot](https://arxiv.org/abs/2301.00774), 2023. [COMPENSATED_SPARSITY_PROOF.md](COMPENSATED_SPARSITY_PROOF.md) attributes its proposed compensation formula to SparseGPT. The local OBS-style experiment uses a simplified correction and is not a reproduction of SparseGPT's algorithm or reported results.

These references credit research ideas; their papers and implementations remain under their respective terms. Existing attribution in the source and experiment notes is retained.
