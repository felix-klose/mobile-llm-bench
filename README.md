# mobile-llm-bench

Benchmarks language models targeted at mobile devices, measured on a separate CUDA host.

`plugins/lm-eval-bnb/` is an [lm-eval](https://github.com/EleutherAI/lm-evaluation-harness) model
plugin that runs HuggingFace models at 4- and 8-bit precision from the legacy `load_in_4bit` /
`load_in_8bit` arguments, which transformers 5 no longer accepts. See its
[README](./plugins/lm-eval-bnb/README.md).

## Environment

```bash
uv sync
```

`pyproject.toml` is the run environment rather than a library: it pins the harness to a commit
(model plugin support is not on PyPI yet), the plugin itself as an editable path dependency,
transformers 5, and the bitsandbytes floor transformers enforces.

`torch` resolves to a CUDA build by default, which is what a benchmark host needs. To run the tests
on a machine without a GPU, install CPU wheels first:

```bash
uv venv && uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv sync
```

With plain pip, install the plugin first — it is unpublished, and pip cannot read the
`[tool.uv.sources]` mapping:

```bash
pip install -e plugins/lm-eval-bnb
pip install -e .
```
