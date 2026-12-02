# 05: The aggregate step produces the reported scores

**What to build:** The reported result. With the units' responses already cached, one whole-taskgroup
evaluation runs the entire leaderboard group again and writes the aggregate results file carrying
both the per-task scores and the group scores the leaderboard itself reports — weighted means across
units and their pooled standard errors — so the accumulated score is the harness's own arithmetic,
never a reimplementation of it. Because every request in that pass is answered from the cache, it
costs a weight load but no generation; running it is idempotent and produces the same numbers as a
single unsplit leaderboard run would have.

**Blocked by:** 02

**Status:** ready-for-agent

- [x] The aggregate results file contains both per-task and group entries for the whole leaderboard taskgroup.
- [x] Group scores are the harness's own aggregation, including weighted means and pooled standard errors, not values computed by this project.
- [x] The aggregate step can be invoked on its own against an existing results directory, and also runs as the final phase of a normal run.
- [x] The aggregate results file is distinguishable from per-unit results files and is replaced, not appended to, when re-run.
- [x] A run whose units are all complete reaches the aggregate step without evaluating anything twice.
