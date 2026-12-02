# 03: Resume across invocations, and refuse to mix configurations

**What to build:** Repeatability. A second invocation of the same benchmark run skips the units that
already finished and only pays for the ones that did not, so an interrupted or extended run
continues instead of restarting. Because the response cache carries no identity of the model that
filled it, the run also guards its directory: a recorded fingerprint of model id, revision, precision
label and resolved model args is compared against the current invocation, and a mismatch stops the
invocation before any inference happens, unless the user explicitly forces it. This is what makes a
directory safe to trust months later — the numbers in it cannot come from two different precisions,
two revisions or two sets of generation arguments.

**Blocked by:** 02

**Status:** ready-for-agent

- [ ] Re-invoking a completed run evaluates nothing and exits successfully.
- [ ] Re-invoking a partially completed run evaluates only the missing units.
- [ ] A fingerprint mismatch — different revision, different model args, different precision label — aborts before any inference, naming the field that differs.
- [ ] Forcing past the mismatch overwrites the recorded fingerprint so the directory describes what it now contains.
- [ ] Two benchmark runs of the same model at different precision labels never share a results directory or a cache.
