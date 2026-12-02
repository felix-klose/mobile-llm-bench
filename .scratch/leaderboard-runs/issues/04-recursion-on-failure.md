# 04: Recursion when a unit dies

**What to build:** Surviving the unit that is too big. When a unit's child dies — out of memory, a
timeout, an unhandled crash — the run does not give up on the phase and does not record a score for
that unit. It retries the unit split into its children, each in its own process, and recurses again
if a child dies in turn, down to the individual leaf tasks. A benchmark run that hits one oversized
unit loses that unit's work rather than the whole phase, and the results directory never contains a
score that no process actually produced.

**Blocked by:** 02

**Status:** ready-for-agent

- [ ] A unit whose child exits abnormally is retried as its children, in separate processes, without operator intervention.
- [ ] Recursion continues down to leaf tasks when a child also fails.
- [ ] No results file is written for a unit that failed; a partially evaluated unit does not masquerade as complete.
- [ ] A unit that fails at leaf granularity fails the run with a non-zero exit code and names the leaf.
- [ ] A leaf that already completed in an earlier attempt is not re-evaluated on a later retry.
