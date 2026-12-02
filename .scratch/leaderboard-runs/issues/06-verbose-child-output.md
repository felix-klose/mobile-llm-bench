# 06: A run can show what its children say, and its logs are readable

**What to build:** Two gaps in the same seam. A **benchmark run** keeps everything a child process
said in that child's log and shows nothing, so a multi-hour unit is a silent wait; `-v/--verbose` on
`run` and `aggregate` echoes the same stream to the console as it arrives. And the harness draws its
progress bars with a carriage return per refresh, so a log is one physical line carrying thousands of
redraws of the same bar — unreadable in every tool that treats a carriage return as a line break. A
log now keeps only the last redraw of each bar, so a bar is one line: where it ended up.

**Blocked by:** 02

**Status:** done

- [x] The child's output reaches the parent as a stream, so the same bytes can feed the log and the console.
- [x] `-v/--verbose` shows that stream on the console while it is written to the log, on both `run` and `aggregate`, including units retried as their children and the aggregate step of a plain run.
- [x] Without the flag the console shows only the run's own report lines.
- [x] A progress bar's redraws collapse to the last one, so `<unit>.log` holds one line per bar rather than one per tick.
- [x] A child killed mid-bar leaves its last redraw in the log, since that is the progress it made.
- [x] A child that is interrupted takes its log with it, and the run still exits 130 having kept the response cache.

## Comments

**Design, settled before implementation:** the flag is `-v/--verbose` on both subcommands (one spawn
path serves both); echoed output goes to stderr so stdout stays the run's own report; `--verbose`
changes what is *shown*, not what is *written*, so the harness's log level is untouched and
`LMEVAL_LOG_LEVEL` remains the way to ask for more. A terminal gets the child's bytes verbatim, so a
bar redraws in place; a redirected console gets carriage returns turned into newlines, which is the
noise this ticket removes from the log. Echoed output is not prefixed with the unit it came from: one
child runs at a time and the run announces each one.

**Answering "both the log and the console stay empty", found after implementation:** two separate
defects, both real. The log writer held a buffered file open and never flushed, so `<unit>.log` stayed
at zero bytes until the child exited — a log opened while the unit ran was empty, which is a
regression against the old redirect-into-the-file behaviour. It now writes through on every line, and
the line a progress bar occupies is rewritten in place (seek, write, truncate), so a tailed log ends
with the bar's current state instead of holding nothing until the bar closes. Separately, and
pre-existing: a child never configured the harness's logging, so every record below `WARNING` was
dropped and a log held little besides bars — `-v` had almost nothing to show. Each child now calls
the harness's own `setup_logging()`, exactly as `lm-eval`'s entry point does, at the harness's default
level. `LMEVAL_LOG_LEVEL` still overrides it and `--verbose` still changes only what is shown. A watched run also says so up front
(`verbose: echoing what each child says, on stderr`): a run whose units are all already evaluated
spawns nothing, so the flag would otherwise be indistinguishable from having been forgotten.

**Review round, answered on this branch:** the two-axis review confirmed two defects and dismissed
two. Confirmed and fixed: a read could end in the middle of a multi-byte character and mangle it in
both log and console, so the stream is now decoded incrementally; and a child's line that it had not
finished when a bar began drawing was taken by the redraw, so a redraw now finalises a pending line
the child started before it. Confirmed and fixed with them: an interrupted child is killed and its
pipe drained, so `Ctrl-C` leaves a log holding what the child had written rather than nothing. The
review also found the two gaps in this ticket's own checklist — nothing demonstrated `-v` through a
unit retried as its children, and nothing exercised interruption — both now covered by tests.
Dismissed, with the reasoning recorded: nested bars do keep one line each, and a record the child
*terminated* survives a mid-bar redraw. What remains genuinely out of reach: a child's text written
after a redraw without a newline in between cannot be told apart from the redraw itself, so that line
keeps the merged text — exactly what a terminal shows. The glossary's **child log** now says what the
file holds instead of claiming "everything".

