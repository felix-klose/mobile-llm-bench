# 02: Evaluation units execute in isolated processes and leave a reusable response cache

**What to build:** A real benchmark run. Executing without `--dry-run` walks the plan and evaluates
each unit in a child process of its own, one `simple_evaluate` call per child, sharing one response
cache for the whole run. Each finished unit leaves its own results file, per-sample scores, a log of
the child's output, and the run fingerprint beside the cache. A unit that cannot be evaluated makes
the run exit non-zero rather than reporting a partial score as if it were complete. Interrupting a
run — Ctrl-C, a crash, a reboot — must leave a cache the next invocation can build on, which is the
whole point of the split.

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] Each unit is evaluated in a process that exits before the next unit starts.
- [ ] A single failed unit fails the run with a non-zero exit code, and the failure is attributable to the unit that caused it.
- [ ] Every completed unit leaves a results file, per-sample scores and a log in the run's results directory.
- [ ] Interrupting a run part-way through a unit leaves a response cache that a later invocation reuses for the requests already answered.
- [ ] A unit can be re-run by hand with the same model args the parent used, without reconstructing the parent's state.
- [ ] The cache lives inside the model/precision results directory, so nothing outside that directory can answer this run's requests.
