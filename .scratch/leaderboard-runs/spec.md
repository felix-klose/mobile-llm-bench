# Leaderboard runs over cached evaluation units

Status: implemented

## Problem

Running the `leaderboard` taskgroup through `simple_evaluate()` on the `hf-bnb` **runner** is a
single multi-hour process. Its runtime behaviour makes that unattractive: one crash loses every
result, memory grows across the ~23k documents, and nothing is reusable between attempts. We want
a **benchmark run** that survives interruption, resumes where it stopped, and still reports the
taskgroup's own aggregate scores rather than ones we compute ourselves.

## Shape

A **benchmark run** for one **target model** at one **precision label** is:

```
plan  →  for each evaluation unit:  one child process, one simple_evaluate(tasks=[unit]), use_cache
      →  aggregate step:            one process,   simple_evaluate(tasks=["leaderboard"]), same cache
```

The **response cache** is what survives: the aggregate step recomputes no tokens because every
request it issues was already answered by a unit. Scores come from the harness, never from us.

## Decisions

| # | Decision | Why |
| --- | --- | --- |
| 1 | Units are the 6 immediate members of `leaderboard`: `leaderboard_mmlu_pro`, `leaderboard_bbh`, `leaderboard_gpqa`, `leaderboard_math_hard`, `leaderboard_ifeval`, `leaderboard_musr` | They are the granularity the leaderboard itself reports. Split level cannot corrupt the cache: request args are per-document, so identical requests arise at any split depth. |
| 2 | Recursion is a *failure response*: a unit that dies is retried split into its children, recursively, down to leaves | Predicting unit size means building the datasets we are trying to avoid; OOM is unambiguous and only the lost unit is repeated. |
| 3 | One subprocess per unit; the child owns exactly one `simple_evaluate` call; the parent orchestrates | bitsandbytes VRAM is not reliably reclaimed across model constructions, and a crash costs one unit. |
| 4 | The harness's sqlite response cache (`use_cache=<dir>/responses`, which the harness writes as `responses_rank0.db`) is the only reusable artifact. Per-unit result JSON is for audit, never for aggregation | Aggregating JSON ourselves would mean reimplementing group aggregation, including `weight_by_size` and pooled stderr. |
| 5 | The aggregate step constructs the model normally, so it pays the weight load but performs no inference | Faithful and simple; the load is minutes against hours. A cache-only runner is a later optimisation, not this spec. |
| 6 | **No guard** on the aggregate step | Accepted by the maintainer: as long as every unit finishes, aggregate correctness follows. |
| 7 | Layout: the model id's slashes become directories; the precision label is the last segment | Mirrors the hub, cannot collide the way a flattened `__` id can. |
| 8 | Resume skips a unit only when its result file exists **and** `run.json` matches the current model id, revision, precision label and resolved model args; a mismatch refuses to write unless `--force`. The record also names the units the directory covers, which is what the aggregate step checks before scoring a taskgroup whole | The response cache carries no model identity, so this is the only loud failure available for a mixed directory. Revision lives in the fingerprint, not the path. Units are recorded but not gated, so a run may widen a directory it previously narrowed. A forced run rewrites the record only after every planned unit has been replaced, so an interrupted forced run is still refused by the old record the directory carries. |
| 9 | Flat, deterministic, overwritten filenames inside the model/precision directory | Makes resume an existence check; the cache, not old JSON, is the artifact worth keeping. |
| 10 | `--model` (hub id or local path) and `--precision {4bit,8bit}` are the only first-class flags; every other runner knob (`dtype`, `batch_size`, `device`, `trust_remote_code`, `apply_chat_template`, `gen_kwargs`, the `bnb_4bit_*` knobs) passes through `--model-args key=value,…` and is recorded in `run.json` | The plugin owns quantization defaults; a passthrough avoids duplicating its documentation. |
| 11 | Code lives in `src/mobile_llm_bench/` with a thin CLI over importable functions | `pyproject.toml` already reserves that path. |
| 12 | The aggregate pass replaces its results file through the child's own atomic write, only once the new pass succeeds; a pass that dies leaves the earlier one's file in place | A failed re-run must not take the last good scores with it, and the file stays valid for as long as the fingerprint describes the directory. |
| 13 | A child's output is read by the parent, decoded incrementally so a character split between reads survives, and written to the child log as it arrives with the line a progress bar occupies rewritten in place; `-v/--verbose` echoes the same stream to stderr, and an interrupted child is killed and drained so its log keeps what it had written | The harness redraws a bar with a carriage return per refresh, so a redirected log is one line rewritten thousands of times, and a log written only when a child exits cannot be read while it runs. Watching a multi-hour unit is a viewing choice, not a logging one: the console gets the bytes verbatim (a terminal redraws the bar in place, a redirected one gets lines), while the log keeps one line per bar holding its current state. Each child also configures the harness's logging at the harness's own default level, since records below `WARNING` are otherwise dropped and there would be almost nothing to show or keep |
| 14 | Log level stays the harness's, not the flag's: `--verbose` never changes what is written, and `LMEVAL_LOG_LEVEL` is how a run asks for more | One flag with two meanings is how a log and a console come to disagree about the same run |
| 15 | Model arguments keep the string form they were written in, in `run.json` and in the child command, and the child types them with the harness's own `handle_arg_string` at the moment it calls `simple_evaluate` | The harness infers a value's type only on its own `key=value` path; a **dict** of model arguments is forwarded to the **runner** as given, so `max_length=32768` arrived as a string and its batch-size detection sliced with it. Typing at the boundary fixes every knob at once, keeps directories fingerprinted before this rule readable, and leaves quoting (`max_length="32768"`) as the way to force a string, as it is on the harness's command line |

Granular differences between 4-bit and 8-bit configurations are deliberately absent from the layout:
two runs differing only in `bnb_4bit_quant_type` share a directory and the fingerprint decides
whether that is allowed.

## Command surface

```bash
python -m mobile_llm_bench run \
  --model Qwen/Qwen2.5-0.5B \
  --precision 4bit \
  [--model-args dtype=bfloat16,batch_size=auto] \
  [--results-root results] [--tasks leaderboard_bbh] [--force] [--dry-run] [--verbose]

python -m mobile_llm_bench aggregate --model Qwen/Qwen2.5-0.5B --precision 4bit [--verbose]
```

`run` plans, executes missing units, then performs the aggregate step. `aggregate` performs only
the closing phase; `--dry-run` prints the plan and the resolved `model_args` without loading
weights. Both exit non-zero on a failed unit. `-v/--verbose` shows each child process's output on
the console while it is written to that child's log; without it the console carries only the run's
own report lines.

## Layout

```
results/
└── Qwen/
    └── Qwen2.5-0.5B/
        └── 4bit/
            ├── run.json                        fingerprint: model, revision, precision, model_args, units covered, harness hash
            ├── responses_rank0.db              the response cache (harness-named)
            ├── leaderboard_bbh.json            EvalResults for one unit
            ├── leaderboard_bbh.samples.jsonl   per-sample scores for that unit
            ├── leaderboard_bbh.log             child log: its stdout/stderr, one line per progress bar
            ├── leaderboard_mmlu_pro.json
            ├── …
            └── leaderboard.json                aggregate: full EvalResults, `results` + `groups`
```

Each `*.log` is the **child log** of a child process. The scores are written by us, not by
`EvaluationTracker`: the tracker stamps `results_<iso>.json` and
`samples_<task>_<iso>.jsonl` unconditionally, which is incompatible with deterministic names.
`simple_evaluate` already returns the samples dict inside `EvalResults`, so both files are dumped
from the return value with `handle_non_serializable`.

## Implementation notes

- Unit enumeration: read the `leaderboard` group's yaml through `TaskManager.task_index` /
  `GroupConfig` rather than instantiating tasks, so `--dry-run` needs no dataset download. Leaves
  are only enumerated when recursion actually triggers.
- A model id that would escape the results root — a `..` segment, an absolute path — is refused
  rather than sanitised: a benchmark run only ever names hub ids or local paths that live under
  the root.
- Resolved `model_args` = `{"pretrained": model, "load_in_4bit": "true"}` (or `load_in_8bit`)
  merged with the `--model-args` passthrough; the runner is always `hf-bnb`. Values stay strings
  all the way to the child, which types them through the harness's parser before evaluating
  (decision 15).
- Child invocation is a module entry point taking `--task` and the same model-args JSON, so a unit
  can be re-run by hand exactly as the parent ran it.
- `limit`, `samples` and `gen_kwargs` are not inferred; anything the leaderboard sets (num_fewshot
  per task) is left to the harness.

## Prerequisites

- `pyproject.toml` gains the harness's `math`, `ifeval` and `sentencepiece` extras: without
  `math_verify`, `leaderboard_math_hard` cannot score at all; `leaderboard_ifeval` cannot
  post-process without its extra's `langdetect`, `immutabledict` and `nltk`; and
  `leaderboard_mmlu_pro` needs `sentencepiece`.
- `results/` gains a `.gitignore` entry.

## Acceptance criteria

1. `--dry-run` lists exactly the 6 units and the resolved `model_args`, without GPU or dataset
   access.
2. Each unit runs in its own process; interrupting one leaves a cache the next invocation reuses.
3. A completed unit is skipped on rerun; `--force` reruns it.
4. `run.json` recording a different revision or model args makes the invocation fail before any
   inference.
5. A unit whose child exits with an OOM is retried as its children, and its own result is not
   written.
6. The aggregate step writes `leaderboard.json` containing both `results` and `groups`, and
   rerunning it after all units complete requires no new cache rows (verified manually once — see
   decision 6).
7. Paths match the layout above for a slash-bearing model id.

## Verification

- Orchestration — planning, fingerprint refusal, resume, recursion — is tested on CPU against a
  stub child command, no GPU involved. The sandbox can import `lm_eval` via system `python3` with
  `PYTHONPATH=.venv/lib/python3.13/site-packages`.
- One real `--precision 4bit` run on a small model on the CUDA **host device** is the only check
  that exercises the plugin, the cache and the aggregate step end to end.

## Out of scope

Publishing results to the hub; unquantized or other precisions; other taskgroups (the unit list is
a constant for now); leaf-level splitting by default; the cache-integrity guard (decision 6);
recording that a unit was completed through its children, which would save a rerun from re-paying
the oversized unit before recursing to the children that already finished.

## Comments

**Full-branch review (main...HEAD), answered on this branch:** the review found that the aggregate
pass deleted `leaderboard.json` before spawning its child, so a re-run that died destroyed the
previous valid scores — the pass now replaces its file only through the child's atomic write on
success (decision 12). The review conversations of tickets 01–05 were never appended to the issue
files; they are now, under each ticket's `## Comments`, and the tickets whose criteria are all met
are labelled `done`. The two children of a run now share one entry-point module and their failures
share one shape, and `taskgroup` is glossed. The spec itself now describes what shipped: the
harness's `ifeval` extra (Prerequisites), the refusal of model ids that would escape the results
root (Implementation notes), and the window in which a forced run's record still names the old
configuration (decision 8). Recording that a unit was completed through its children is deferred
to Out of scope.
