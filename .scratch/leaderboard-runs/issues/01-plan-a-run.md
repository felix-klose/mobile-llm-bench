# 01: A run's plan, printed without loading a model

**What to build:** A `mobile_llm_bench` entry point that can plan a benchmark run: given a target
model id and a precision label, it reports the results directory the run will occupy, the resolved
model args it will hand to the `hf-bnb` runner, and the exact list of evaluation units it will
execute. The plan must be obtainable without a CUDA device, without loading weights and without
downloading datasets, so that a run can be inspected before committing hours to it. Landing this
also means the environment can actually run the whole leaderboard taskgroup: the harness extras the
math and MMLU-Pro units need are declared, the new package is importable, and results directories
stay out of version control.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] Plan output names the six evaluation units the `leaderboard` group's own config declares, not a hardcoded copy that can drift from the installed harness.
- [ ] Plan output shows the resolved model args for both precision labels, including the corresponding legacy quantization flag, and records the harness identity the plan was resolved against.
- [ ] `--dry-run` completes with no CUDA device present, no dataset download and no weight load.
- [ ] Every unit in the plan is loadable by the installed harness — the previously missing math and sentencepiece dependencies are resolved as part of this ticket.
- [ ] The planned results directory for a model id containing a slash mirrors that slash as directory structure, with the precision label as the final segment.
- [ ] Generated results directories are ignored by version control.

## Comments

**Review round, answered in b89f001:** the review asked for the duplicated precision-label guard to
collapse, a harness-identity field the plan never needed to go, a subcommand branch the parser
already rules out to be removed, `__main__` to stay importable without side effects, the whole of
the harness's `ifeval` extra to be declared rather than the two packages it names first, and the
taskgroup's own dependencies to be covered by a test.
