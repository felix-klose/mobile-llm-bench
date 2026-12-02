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

`pyproject.toml` pins the run environment: the harness to a commit (model plugin support is not on
PyPI yet), the plugin itself as an editable path dependency, transformers 5, the bitsandbytes floor
transformers enforces, and the leaderboard taskgroup's own `math`, `ifeval` and `sentencepiece`
dependencies — without them `leaderboard_math_hard`, `leaderboard_ifeval` and
`leaderboard_mmlu_pro` cannot score.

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

## Benchmark runs

`src/mobile_llm_bench/` orchestrates a **benchmark run**: the `leaderboard` taskgroup evaluated one
evaluation unit at a time, each in a process of its own, over one shared response cache, followed by
an aggregate pass that reports the harness's own scores. Plan a run before committing hours to it:

```bash
python -m mobile_llm_bench run --model Qwen/Qwen2.5-0.5B --precision 4bit --dry-run
```

`--dry-run` prints the results directory, the model args the `hf-bnb` runner will receive and the
evaluation units, without a CUDA device, a weight load or a dataset download. The unit list is read
from the installed harness's own `leaderboard` group, so it cannot drift from what will be run.

## Tests

```bash
uv run pytest
```

The suite plans real runs against the installed harness, so it needs the environment above; it needs
no GPU.
