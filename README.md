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
evaluation unit at a time, each in a process of its own, over one shared response cache, followed by an
aggregate step that reports the harness's own scores. Plan a run before committing hours to it:

```bash
mobile_llm_bench run --model Qwen/Qwen2.5-0.5B --precision 4bit --dry-run
```

The `mobile_llm_bench` command is installed with the package; `python -m mobile_llm_bench` is the
same entry point, and is what a run's failing child processes quote, since they are launched as
modules and need nothing on `PATH`.

`--dry-run` prints the results directory, the model args the `hf-bnb` runner will receive and the
evaluation units, without a CUDA device, a weight load or a dataset download. The unit list is read
from the installed harness's own `leaderboard` group, so it cannot drift from what will be run.

Without `--dry-run` the run evaluates every unit, each in a process of its own, one
`simple_evaluate(tasks=[unit])` call per process, all sharing the response cache in
`<results-dir>/responses_rank0.db`. A finished unit leaves `<unit>.json`, `<unit>.samples.jsonl` and
`<unit>.log`, its **child log**: what that process said, line by line, with the harness's progress
bars collapsed to where each bar ended up, so the file reads as lines instead of as one line its
process rewrote thousands of times. The log is written as the child talks, so it can be tailed while
the unit runs, and it ends with the bar currently in progress — an interrupted unit leaves whatever
it had written, because the parent drains the child's output before closing the log. Each child configures the harness's
own logging at the harness's default level, the way `lm-eval`'s own entry point does: unconfigured,
every record below `WARNING` is dropped and a log would hold little but progress bars. `run.json` records what filled the directory. A unit that cannot
be evaluated stops the run with a non-zero exit code, naming the unit, its log and the command that
re-runs it by hand.
Before it stops, the run retries the dead unit as the units it is made of, each in a process of its
own: the harness's own group members, recursively, down to the individual tasks. So one oversized
unit costs only that unit's work, and the dead unit's own `<unit>.json` is never written — a failed
attempt drops whatever an earlier one left, so the directory holds no score no process of this run
produced. A task that fails in turn stops the run, naming that task.
Interrupting a run keeps the cache, so the responses already answered are not paid for twice.
Re-running the same command resumes: a unit whose `<unit>.json` is already there is skipped, so an
interrupted or extended run pays only for what it has not got.

`-v/--verbose` shows each child's output on the console while it is written to that child's log, on
both `run` and `aggregate`:

```bash
mobile_llm_bench run --model Qwen/Qwen2.5-0.5B --precision 4bit --verbose
```

Progress bars redraw in place on a terminal; where the console cannot redraw — a pipe, a file — they
arrive as one line per refresh instead of as carriage returns. The flag changes what is shown, not
what is written: asking the harness itself for more detail is `LMEVAL_LOG_LEVEL=DEBUG`, which each
child inherits.

The response cache carries no identity of the model that filled it, so `run.json` is compared before
any inference: a directory that recorded a different model, revision, precision label or set of
model arguments is refused, naming the field that differs. `--force` accepts the mismatch and
evaluates every planned unit again; the new `run.json` is written once every unit has been replaced,
so a forced run that dies half way is still refused by the next invocation.

Once every unit has finished, the run closes with the aggregate step: one process that evaluates the
whole `leaderboard` group again, over the same response cache. Every request it issues was already
answered by a unit, so it costs a weight load and no generation. It writes `leaderboard.json`, which
carries the harness's own `results` — the per-task scores — beside its `groups`: the weighted means
and pooled standard errors it pools across the group's members. The file is replaced on every pass,
never appended to, so running the step again reports the same numbers. It can also be run on its own
against a directory a run already filled:

```bash
mobile_llm_bench aggregate --model Qwen/Qwen2.5-0.5B --precision 4bit
```

A run narrowed to some of the taskgroup's units with `--tasks` has no aggregate step, and the step
refuses such a directory when it is run on its own: `run.json` records which units a directory
covers, and scoring the group as a whole would generate the responses of the units it left out. A
`--tasks` run that names every unit is the whole taskgroup again, and ends with the step.

```bash
mobile_llm_bench run --model Qwen/Qwen2.5-0.5B --precision 4bit
```

## Tests

```bash
uv run pytest
```

The suite plans real runs against the installed harness, so it needs the environment above; it needs
no GPU.
