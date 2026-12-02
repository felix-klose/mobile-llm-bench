# 04: Recursion when a unit dies

**What to build:** Surviving the unit that is too big. When a unit's child dies — out of memory, a
timeout, an unhandled crash — the run does not give up on the phase and does not record a score for
that unit. It retries the unit split into its children, each in its own process, and recurses again
if a child dies in turn, down to the individual leaf tasks. A benchmark run that hits one oversized
unit loses that unit's work rather than the whole phase, and the results directory never contains a
score that no process actually produced.

**Blocked by:** 02

**Status:** done

- [x] A unit whose child exits abnormally is retried as its children, in separate processes, without operator intervention.
- [x] Recursion continues down to leaf tasks when a child also fails.
- [x] No results file is written for a unit that failed; a partially evaluated unit does not masquerade as complete.
- [x] A unit that fails at leaf granularity fails the run with a non-zero exit code and names the leaf.
- [x] A leaf that already completed in an earlier attempt is not re-evaluated on a later retry.

## Comments

**Review round, answered in dc4c4bb:** the review found the case the ticket's third criterion is
really about: a forced rerun that found an earlier attempt's `<unit>.json` left it there when its
own child died, and the next invocation took that score for finished. A unit that fails now drops
the scores it left — its result and per-sample files, never its log — before it is retried as its
children. The rest is the review's tidying: the progress prefix is a parameter instead of state
poked into the evaluator, `env` is no longer copied for `subprocess`, and the glossary names a
unit's children.
