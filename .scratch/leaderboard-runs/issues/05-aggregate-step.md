# 05: The aggregate step produces the reported scores

**What to build:** The reported result. With the units' responses already cached, one whole-taskgroup
evaluation runs the entire leaderboard group again and writes the aggregate results file carrying
both the per-task scores and the group scores the leaderboard itself reports — weighted means across
units and their pooled standard errors — so the accumulated score is the harness's own arithmetic,
never a reimplementation of it. Because every request in that pass is answered from the cache, it
costs a weight load but no generation; running it is idempotent and produces the same numbers as a
single unsplit leaderboard run would have.

**Blocked by:** 02

**Status:** done

- [x] The aggregate results file contains both per-task and group entries for the whole leaderboard taskgroup.
- [x] Group scores are the harness's own aggregation, including weighted means and pooled standard errors, not values computed by this project.
- [x] The aggregate step can be invoked on its own against an existing results directory, and also runs as the final phase of a normal run.
- [x] The aggregate results file is distinguishable from per-unit results files and is replaced, not appended to, when re-run.
- [x] A run whose units are all complete reaches the aggregate step without evaluating anything twice.

## Comments

**Review round, answered in 971e689:** the review found the case this ticket's product decision
turns on: `aggregate` on a directory a `--tasks` run filled would have scored the whole taskgroup,
generating the responses of the units that run left out. `run.json` now records which evaluation
units a directory covers, and the aggregate step refuses a directory that holds only part of the
taskgroup, or none of it because no run described it. The units are recorded but not gated, so a
run may still widen a directory it previously narrowed. The rest is vocabulary and shape: the
project's own word is taskgroup, one `Failure` alias replaces the union restated in three places,
and the CLI's handlers collapse into one path.

**Full-branch review:** the aggregate pass used to delete `leaderboard.json` before spawning its
child, so a re-run that died destroyed the previous valid scores. The file is now replaced only by
the child's own atomic write on success, so a dead re-run leaves the earlier pass's file in place.
