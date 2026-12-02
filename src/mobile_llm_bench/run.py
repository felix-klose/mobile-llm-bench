"""Executing a benchmark run: one evaluation unit per child process over one response cache."""

from __future__ import annotations

import codecs
import json
import os
import re
import signal
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from mobile_llm_bench.plan import unit_children

if TYPE_CHECKING:
    from mobile_llm_bench.plan import Plan

# The harness appends `_rank<rank>.db` to the prefix it is given, so a run's cache is the file
# `<results_dir>/responses_rank0.db`.
CACHE_PREFIX = "responses"

# The record of what filled a results directory. The cache carries no model identity, so this file
# is the only way a directory can say which model, precision and arguments its numbers belong to.
FINGERPRINT_NAME = "run.json"

# The module that evaluates exactly one unit, and the process a run spawns for each of them.
UNIT_MODULE = "mobile_llm_bench.unit"

# The module that scores a whole taskgroup again from the cache, which closes a run.
AGGREGATE_MODULE = "mobile_llm_bench.aggregate"

# How to launch a unit's child process. A run takes this as an argument so that orchestration can be
# exercised without a device, and so that a test can stand in a child of its own.
ChildCommand = Callable[["Plan", str], list[str]]

# What a unit is made of when its own process dies: the units to retry it as, or nothing for a unit
# that is already a task. A run takes this as an argument for the same reason as `ChildCommand`.
UnitChildren = Callable[[str], tuple[str, ...]]

# How to launch the aggregate step's child, for the same reason as `ChildCommand`.
AggregateCommand = Callable[["Plan", str], list[str]]

# What to do with what a child said, on the console's side: the same stream the log collapses, raw
# and as it arrives. A run takes this as an argument for the same reason as `ChildCommand`.
Echo = Callable[[str], None]

# The separators a child's output arrives cut into: newlines end lines, and carriage returns redraw
# the progress bar the harness keeps on stderr.
_SEPARATOR = re.compile(r"([\r\n])")

# How much of a child's output is taken at a time; small enough to echo promptly.
_READ_SIZE = 1 << 16


# The fingerprint fields a results directory must agree with before a run may add to it, and how a
# refusal names them.
_GATED_FIELDS = {"model": "target model", "revision": "revision", "precision": "precision label"}


@dataclass(frozen=True)
class Fingerprint:
    """What a results directory says its numbers belong to.

    The response cache is keyed by request alone, so it cannot tell a directory that two models, two
    revisions or two sets of generation arguments contributed to. This record is the only identity a
    results directory has.
    """

    model: str
    # The hub revision the model was loaded from, which `--model-args revision=...` sets.
    revision: str | None
    precision: str
    runner: str
    model_args: Mapping[str, str]
    # Which evaluation units the directory's numbers cover: a run narrowed with `--tasks` fills a
    # directory with part of the taskgroup, and the aggregate step can only report a whole one.
    units: tuple[str, ...]
    harness: Mapping[str, Any]

    @classmethod
    def of(cls, plan: Plan) -> Fingerprint:
        return cls(
            model=plan.model,
            revision=plan.model_args.get("revision"),
            precision=plan.precision,
            runner=plan.runner,
            model_args=dict(plan.model_args),
            units=tuple(plan.units),
            harness={"version": plan.harness.version, "commit": plan.harness.commit},
        )

    @classmethod
    def read(cls, results_dir: Path) -> Fingerprint | None:
        """What a results directory recorded, or `None` if it has no record yet.

        A record that cannot be read is a `FingerprintMismatch`: it says nothing in favour of the
        directory, and silence would reuse whatever numbers are already in it.
        """
        path = Path(results_dir) / FINGERPRINT_NAME
        if not path.exists():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            return cls(
                model=record["model"],
                revision=record.get("revision"),
                precision=record["precision"],
                runner=record["runner"],
                model_args=dict(record["model_args"]),
                units=tuple(record.get("units") or ()),
                harness=dict(record["harness"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise FingerprintMismatch(
                results_dir, [f"{FINGERPRINT_NAME} is not a fingerprint this run can read: {exc}"]
            ) from exc

    def record(self) -> dict[str, Any]:
        return asdict(self)

    def differences(self, current: Fingerprint) -> tuple[str, ...]:
        """How this record differs from what a run is about to evaluate, field by field.

        The harness identity is recorded but not gated: what a directory's numbers belong to is its
        target model, revision, precision label and model arguments.

        The units a directory covers are recorded but not gated either: a run that was narrowed last
        time, and now covers the whole taskgroup, extends the directory rather than being refused.
        """
        found = [
            f"{label}: {_value_or_unset(getattr(self, field))}"
            f" -> {_value_or_unset(getattr(current, field))}"
            for field, label in _GATED_FIELDS.items()
            if getattr(self, field) != getattr(current, field)
        ]
        # The revision is reported above, under its own name.
        keys = (set(self.model_args) | set(current.model_args)) - {"revision"}
        found.extend(
            f"model_args.{key}: {_value_or_unset(self.model_args.get(key))}"
            f" -> {_value_or_unset(current.model_args.get(key))}"
            for key in sorted(keys)
            if self.model_args.get(key) != current.model_args.get(key)
        )
        return tuple(found)


class FingerprintMismatch(RuntimeError):
    """A results directory that already holds a different benchmark run than the one asked for."""

    def __init__(self, results_dir: Path, differences: Sequence[str]) -> None:
        self.results_dir = Path(results_dir)
        self.differences = tuple(differences)
        super().__init__(self.describe())

    def describe(self) -> str:
        lines = [
            f"{self.results_dir} does not describe this benchmark run:",
            *(f"  {difference}" for difference in self.differences),
            (
                "nothing was evaluated; rerun with --force to file this configuration under the "
                "same directory"
            ),
        ]
        return "\n".join(lines)


class IncompleteTaskgroup(RuntimeError):
    """A results directory that holds part of a taskgroup an aggregate pass would score whole."""

    def __init__(
        self,
        results_dir: Path,
        taskgroup: str,
        recorded: Sequence[str],
        expected: Sequence[str],
    ) -> None:
        self.results_dir = Path(results_dir)
        self.taskgroup = taskgroup
        self.recorded = tuple(recorded)
        self.expected = tuple(expected)
        super().__init__(self.describe())

    def describe(self) -> str:
        recorded = (
            "no run has recorded what filled it"
            if not self.recorded
            else f"{FINGERPRINT_NAME} records {_units_phrase(len(self.recorded))}: "
            f"{', '.join(self.recorded)}"
        )
        return "\n".join(
            [
                f"{self.results_dir} does not hold the whole {self.taskgroup} taskgroup:",
                f"  {recorded}",
                (
                    f"  the aggregate step scores all {_units_phrase(len(self.expected))} "
                    "again, from the responses the run cached"
                ),
            ]
        )


def _value_or_unset(value: Any) -> str:
    """How a fingerprint field reads in a refusal: a value, or the word for one that was not set."""
    return "unset" if value is None else str(value)


@dataclass(frozen=True)
class UnitFiles:
    """Where one evaluation unit's artifacts live inside a run's results directory."""

    results: Path
    samples: Path
    log: Path


@dataclass(frozen=True)
class AggregateFiles:
    """Where the aggregate step's artifact lives inside a run's results directory.

    The scores are filed under the taskgroup's own name, so they are never mistaken for one of the
    units it is made of.
    """

    results: Path
    log: Path


@dataclass(frozen=True)
class _ChildFailure:
    """A child process that stopped a run, and where to read why.

    `exit_code` is `None` when the child exited cleanly but left no result behind, and `command` is
    the exact command that produced the failure, so the step can be run again by hand.
    """

    log: Path
    exit_code: int | None
    command: list[str]

    def describe(self) -> str:
        return _describe_exit(self.subject, self.log, self.exit_code)

    @property
    def subject(self) -> str:
        """How the child that stopped a run names itself in the report."""
        raise NotImplementedError


@dataclass(frozen=True)
class UnitFailure(_ChildFailure):
    """The unit that stopped a run, and where to read why."""

    unit: str

    @property
    def subject(self) -> str:
        return self.unit


@dataclass(frozen=True)
class AggregateFailure(_ChildFailure):
    """The aggregate step that stopped a run, and where to read why."""

    taskgroup: str

    @property
    def subject(self) -> str:
        return f"the aggregate step for {self.taskgroup}"


@dataclass(frozen=True)
class AggregateOutcome:
    """What the aggregate step wrote, or why it could not."""

    files: AggregateFiles
    failure: AggregateFailure | None


# What a run can stop at: an evaluation unit, or the closing aggregate pass.
Failure = UnitFailure | AggregateFailure


@dataclass(frozen=True)
class RunOutcome:
    """What a run got through, what it found already done, and what it did not get to."""

    completed: tuple[str, ...]
    failure: Failure | None
    # Units whose result file was already there: a repeated invocation pays nothing for them.
    skipped: tuple[str, ...] = ()
    # The aggregate step's artifact, absent when the run never got that far or had no such step.
    aggregate: AggregateOutcome | None = None


def run_benchmark(
    plan: Plan,
    *,
    child_command: ChildCommand | None = None,
    children_of: UnitChildren | None = None,
    aggregate_command: AggregateCommand | None = None,
    force: bool = False,
    report: Callable[[str], None] | None = None,
    echo: Echo | None = None,
) -> RunOutcome:
    """Evaluate the units of a run a process each, then score the taskgroup as a whole.

    A repeated invocation continues where the last one stopped, so an interrupted or extended run
    pays only for what it has not got. `force` ignores what the directory already holds and
    evaluates every planned unit again. A unit whose process dies is retried as the units it is
    made of, so one oversized unit costs its own work rather than the rest of the run. `echo`, when
    given, receives what each child said as it said it, while the log keeps the collapsed form.
    """
    results_dir = plan.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    # A directory this run owns says so before any inference, so even an interrupted one is
    # readable. A directory that recorded a different configuration keeps its old record until this
    # run has replaced every unit in it: a forced run that dies half way must leave the directory
    # refused by the next invocation, not claimed by numbers it only partly filled.
    claim_later = not check_fingerprint(plan, results_dir, force=force)
    if not claim_later:
        write_fingerprint(plan, results_dir)

    evaluator = _Evaluator(
        plan,
        child_command=child_command or build_child_command,
        children_of=children_of or unit_children,
        force=force,
        report=report,
        echo=echo,
        environment=child_environment(),
    )
    failure: Failure | None = None
    for position, unit in enumerate(plan.units, start=1):
        progress = f"[{position}/{len(plan.units)}] "
        failure = evaluator.evaluate(unit, progress)
        if failure is not None:
            break
    if failure is None and claim_later:
        write_fingerprint(plan, results_dir)
    # The numbers that get reported come last, from the harness's own aggregation of the group the
    # units belong to. Every request it issues was answered by a unit, so it costs a weight load
    # and no generation.
    aggregate = None
    if failure is None and plan.taskgroup is not None:
        aggregate = run_aggregate(
            plan, aggregate_command=aggregate_command, report=report, echo=echo
        )
        failure = aggregate.failure
    return RunOutcome(
        completed=tuple(evaluator.completed),
        failure=failure,
        skipped=tuple(evaluator.skipped),
        aggregate=aggregate,
    )


def run_aggregate(
    plan: Plan,
    *,
    aggregate_command: AggregateCommand | None = None,
    report: Callable[[str], None] | None = None,
    echo: Echo | None = None,
) -> AggregateOutcome:
    """Score the whole taskgroup in a process of its own, from the responses the units cached.

    The pass replaces whatever an earlier one left, so running it again reports the same numbers
    rather than accumulating more. The replacement is the child's own atomic write on success: a
    pass that dies leaves the earlier one's file where it was, since the record the directory
    carries still describes it, and a failed re-run must not take the last good scores with it.
    """
    taskgroup = plan.taskgroup
    if taskgroup is None:
        raise ValueError(
            "a benchmark run narrowed with --tasks has no aggregate step: the taskgroup was never "
            "evaluated as a whole"
        )
    check_fingerprint(plan, plan.results_dir)
    _check_covers_taskgroup(plan, taskgroup)
    plan.results_dir.mkdir(parents=True, exist_ok=True)
    files = aggregate_files(plan.results_dir, taskgroup)
    command = (aggregate_command or build_aggregate_command)(plan, taskgroup)
    if report is not None:
        report(f"aggregate step: {taskgroup}")
    exit_code = _spawn(command, files.log, child_environment(), echo)
    if exit_code == 0 and files.results.exists():
        return AggregateOutcome(files=files, failure=None)
    return AggregateOutcome(
        files=files,
        failure=AggregateFailure(
            taskgroup=taskgroup, log=files.log, exit_code=exit_code or None, command=command
        ),
    )


def _check_covers_taskgroup(plan: Plan, taskgroup: str) -> None:
    """Refuse to score a taskgroup a directory holds only part of.

    A run narrowed with `--tasks` leaves a directory that describes no aggregate step, and the
    response cache cannot fill in the units it left out: the pass would generate them for hours
    instead of reading answers.
    """
    recorded = Fingerprint.read(plan.results_dir)
    covered = () if recorded is None else recorded.units
    if tuple(covered) != tuple(plan.units):
        raise IncompleteTaskgroup(plan.results_dir, taskgroup, covered, plan.units)


class _Evaluator:
    """What a run does to one unit: evaluate it, or retry it as its children when its process dies.

    Both outcomes accumulate the same way, so a retried unit's children count as what the run got
    through, and a child that was evaluated by an earlier attempt is not paid for twice.
    """

    def __init__(
        self,
        plan: Plan,
        *,
        child_command: ChildCommand,
        children_of: UnitChildren,
        force: bool,
        report: Callable[[str], None] | None,
        echo: Echo | None,
        environment: Mapping[str, str],
    ) -> None:
        self.plan = plan
        self.child_command = child_command
        self.children_of = children_of
        self.force = force
        self.report = report
        self.echo = echo
        self.environment = environment
        self.completed: list[str] = []
        self.skipped: list[str] = []

    def evaluate(self, unit: str, progress: str, depth: int = 0) -> UnitFailure | None:
        """Evaluate one unit, or the units it is made of; `progress` is the line's prefix."""
        files = unit_files(self.plan.results_dir, unit)
        if not self.force and is_finished(files):
            self.skipped.append(unit)
            self._emit(progress, depth, f"{unit} (already evaluated, skipped)")
            return None
        self._emit(progress, depth, unit)
        command = self.child_command(self.plan, unit)
        # One unit at a time, each in a process that has exited before the next one starts:
        # bitsandbytes VRAM does not come back reliably within one process.
        exit_code = _spawn(command, files.log, self.environment, self.echo)
        if exit_code == 0 and is_finished(files):
            self.completed.append(unit)
            return None
        # Whatever the directory held for this unit belongs to an earlier attempt, and this one
        # produced no score: nothing may stay behind that a rerun would take for finished.
        _forget_scores(files)
        children = self.children_of(unit)
        if not children:
            return UnitFailure(
                unit=unit, log=files.log, exit_code=exit_code or None, command=command
            )
        # The unit is a group: its children are smaller, and the cache keeps whatever the dead
        # process answered, so retrying them costs only what it did not get through.
        self._emit(
            progress, depth, f"{unit} did not finish; retrying it as {_units_phrase(len(children))}"
        )
        for child in children:
            failure = self.evaluate(child, progress, depth + 1)
            if failure is not None:
                return failure
        return None

    def _emit(self, progress: str, depth: int, line: str) -> None:
        if self.report is not None:
            self.report(f"{progress}{'  ' * depth}{line}")


def _spawn(
    command: list[str], log: Path, environment: Mapping[str, str], echo: Echo | None = None
) -> int:
    """Run one child to completion, keeping everything it said in `log`.

    The child's output is read here rather than redirected into the file, so that the same stream
    can feed the log and, when someone asked to watch, the console.
    """
    kept = _ChildLog(log)
    child: subprocess.Popen[bytes] | None = None
    # A read can end in the middle of a character, so the decoding carries bytes over between reads.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def take(said: str) -> None:
        kept.feed(said)
        if echo is not None:
            echo(said)

    def read_to_the_end(pipe: BinaryIO) -> None:
        for chunk in iter(lambda: pipe.read(_READ_SIZE), b""):
            take(decoder.decode(chunk))
        take(decoder.decode(b"", final=True))

    try:
        child = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=dict(environment),
            # Unbuffered, so `read` hands over what has arrived instead of waiting for a full buffer.
            bufsize=0,
        )
        assert child.stdout is not None
        read_to_the_end(child.stdout)
    except BaseException:
        # Ctrl-C reaches the child through the terminal too. Killing it means the parent never waits
        # on a child that carried on, and draining the pipe keeps what it had already written: that
        # is the record of how far it got, and the cache keeps whatever it answered.
        if child is not None:
            child.kill()
            if child.stdout is not None:
                read_to_the_end(child.stdout)
        raise
    finally:
        if child is not None:
            if child.poll() is None:
                child.kill()
            child.wait()
            if child.stdout is not None:
                child.stdout.close()
        kept.close()
    return child.returncode


class _ChildLog:
    """One child's output as a log a person can read.

    The harness draws its progress bars on stderr with a carriage return per refresh, so a
    redirected stream is a single line carrying thousands of redraws of the same bar. A run of them
    is kept as its last one: where a bar ended up, not every step it took to get there. The line is
    rewritten in place as the bar draws, so a log read while the unit runs is never blank.
    """

    def __init__(self, path: Path) -> None:
        # Binary, so that rewriting a line can seek and truncate by exact byte offset.
        self._stream = path.open("wb")
        # What has arrived since the last separator, and whether a carriage return started it: a
        # bar's redraw, which supersedes the one before it, or the child's own text, which becomes a
        # line of its own.
        self._pending = ""
        self._redrawing = False
        # Where the line a bar occupies at the end of the log starts, while it occupies one.
        self._mark: int | None = None

    def feed(self, said: str) -> None:
        for piece in _SEPARATOR.split(said):
            if piece == "\r":
                self._end_redraw()
            elif piece == "\n":
                self._end_line()
            elif piece:
                self._pending += piece
                if self._redrawing:
                    self._replace(self._pending)

    def close(self) -> None:
        # A child that died mid-line never ended it, and what it had written last is what the log
        # has to show for it.
        if self._pending:
            self._end_line()
        self._stream.close()

    def _end_redraw(self) -> None:
        """Close the redraw a carriage return ends, and start the line the next one replaces."""
        if self._redrawing and self._pending:
            # A redraw supersedes the one before it, so only where the bar ended up is worth keeping.
            self._replace(self._pending)
        elif self._pending:
            # The child wrote this without ending the line, and a redraw must not take it with it.
            self._start_line(self._pending)
        self._pending, self._redrawing = "", True

    def _end_line(self) -> None:
        """End the child's own line, holding whatever the line ended up with."""
        self._start_line(self._pending)
        self._pending, self._redrawing, self._mark = "", False, None

    def _start_line(self, line: str) -> None:
        """Write `line` after everything the log holds, taking over any bar line at the end."""
        self._replace(line)
        self._mark = None

    def _replace(self, line: str) -> None:
        """Write `line` over the bar line the log is ending with, or after everything it holds."""
        if self._mark is not None:
            self._stream.seek(self._mark)
        else:
            self._mark = self._stream.tell()
        self._stream.write(f"{line}\n".encode())
        # A shorter redraw must not leave the tail of the longer one behind.
        self._stream.truncate()
        self._stream.flush()


def build_child_command(plan: Plan, unit: str) -> list[str]:
    """The command that evaluates one unit: everything it needs, nothing from this process."""
    return [
        sys.executable,
        "-m",
        UNIT_MODULE,
        "--task",
        unit,
        "--model-args",
        json.dumps(dict(plan.model_args), sort_keys=True),
        "--results-dir",
        str(plan.results_dir),
    ]


def build_aggregate_command(plan: Plan, taskgroup: str) -> list[str]:
    """The command that scores the whole taskgroup again from the run's response cache."""
    return [
        sys.executable,
        "-m",
        AGGREGATE_MODULE,
        "--taskgroup",
        taskgroup,
        "--model-args",
        json.dumps(dict(plan.model_args), sort_keys=True),
        "--results-dir",
        str(plan.results_dir),
    ]


def child_environment() -> dict[str, str]:
    """The parent's environment, plus the root the parent imports this package from.

    A child is spawned as `python -m`, so it has to resolve the package the parent is running: when
    the parent was imported from a source tree rather than installed, only this puts it on the
    child's path.
    """
    env = dict(os.environ)
    package_root = str(Path(__file__).resolve().parents[1])
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = package_root if not existing else os.pathsep.join([package_root, existing])
    return env


def cache_prefix(results_dir: Path) -> Path:
    """What the harness is handed as `use_cache`, which it opens as `<prefix>_rank<rank>.db`."""
    return Path(results_dir) / CACHE_PREFIX


def _forget_scores(files: UnitFiles) -> None:
    """Drop the scores a unit left behind, so a failed attempt cannot pass for a finished one."""
    for path in (files.results, files.samples):
        path.unlink(missing_ok=True)


def is_finished(files: UnitFiles) -> bool:
    """The results file is what says a unit finished, so it is what has to be there."""
    return files.results.exists()


def unit_files(results_dir: Path, unit: str) -> UnitFiles:
    results_dir = Path(results_dir)
    return UnitFiles(
        results=results_dir / f"{unit}.json",
        samples=results_dir / f"{unit}.samples.jsonl",
        log=results_dir / f"{unit}.log",
    )


def aggregate_files(results_dir: Path, taskgroup: str) -> AggregateFiles:
    results_dir = Path(results_dir)
    return AggregateFiles(
        results=results_dir / f"{taskgroup}.json", log=results_dir / f"{taskgroup}.log"
    )


def check_fingerprint(plan: Plan, results_dir: Path, *, force: bool = False) -> bool:
    """Whether a results directory belongs to this run, refusing it unless the user forces it.

    `False` only for a directory that recorded a *different* run which the user forced past: it
    keeps that record until this run has replaced everything in it.
    """
    try:
        recorded = Fingerprint.read(results_dir)
    except FingerprintMismatch:
        # A record that cannot be read says nothing in favour of the directory, but forcing is the
        # way out of it, so it must not be a dead end either.
        if not force:
            raise
        return True
    if recorded is None:
        return True
    differences = recorded.differences(Fingerprint.of(plan))
    if differences and not force:
        raise FingerprintMismatch(results_dir, differences)
    return not differences


def write_fingerprint(plan: Plan, results_dir: Path) -> Path:
    """Record what this invocation is about to put in a results directory."""
    path = Path(results_dir) / FINGERPRINT_NAME
    _replace_with_json(path, Fingerprint.of(plan).record())
    return path


def write_unit_results(results: Mapping[str, Any], results_dir: Path, unit: str) -> UnitFiles:
    """Dump one unit's `EvalResults` and its per-sample scores, replacing whatever was there."""
    files = unit_files(results_dir, unit)
    scores = dict(results)
    samples = scores.pop("samples", None) or {}

    # The results file is what marks a unit finished, so it goes down last: a crash in between
    # must not leave a unit that looks complete without its per-sample scores.
    _replace_with_json_lines(
        files.samples,
        [
            {"task": task, **sample}
            for task, task_samples in samples.items()
            for sample in task_samples
        ],
    )
    _replace_with_json(files.results, scores)
    return files


def write_aggregate_results(
    results: Mapping[str, Any], results_dir: Path, taskgroup: str
) -> AggregateFiles:
    """Dump the whole taskgroup's scores, replacing whatever an earlier aggregate left.

    Everything the harness returned is kept except the per-sample scores: the file's job is to
    carry the group's own arithmetic — the weighted means and pooled standard errors it pooled
    across the group's members — beside the per-task scores they were pooled from.
    """
    files = aggregate_files(results_dir, taskgroup)
    scores = dict(results)
    scores.pop("samples", None)
    _replace_with_json(files.results, scores)
    return files


def _units_phrase(count: int) -> str:
    """How a number of units reads in a report line."""
    return f"{count} evaluation {'unit' if count == 1 else 'units'}"


def _describe_exit(subject: str, log: Path, exit_code: int | None) -> str:
    """How a child that stopped a run reads: what it was, how it ended, and where to look."""
    if exit_code is None:
        return f"{subject} left no result; its output is in {log}"
    if exit_code < 0:
        return f"{subject} was killed by {_signal_name(-exit_code)}; its output is in {log}"
    return f"{subject} failed with exit code {exit_code}; its output is in {log}"


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"signal {number}"


def _replace_with_json(path: Path, payload: Any) -> None:
    from lm_eval.utils import handle_non_serializable

    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, default=handle_non_serializable, ensure_ascii=False)
    _replace_atomically(path, text)


def _replace_with_json_lines(path: Path, records: list[Mapping[str, Any]]) -> None:
    from lm_eval.utils import handle_non_serializable

    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(record, default=handle_non_serializable, ensure_ascii=False)
        for record in records
    ]
    _replace_atomically(path, "".join(f"{line}\n" for line in lines))


def _replace_atomically(path: Path, text: str) -> None:
    """Write through a sibling temp file, so an interrupted write cannot pass for a finished one."""
    pending = path.with_name(f"{path.name}.tmp")
    pending.write_text(text, encoding="utf-8")
    os.replace(pending, path)
