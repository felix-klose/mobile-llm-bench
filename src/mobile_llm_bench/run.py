"""Executing a benchmark run: one evaluation unit per child process over one response cache."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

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

# How to launch a unit's child process. A run takes this as an argument so that orchestration can be
# exercised without a device, and so that a test can stand in a child of its own.
ChildCommand = Callable[["Plan", str], list[str]]


@dataclass(frozen=True)
class UnitFiles:
    """Where one evaluation unit's artifacts live inside a run's results directory."""

    results: Path
    samples: Path
    log: Path


@dataclass(frozen=True)
class UnitFailure:
    """The unit that stopped a run, and where to read why."""

    unit: str
    log: Path
    # `None` when the child exited cleanly but left no result behind.
    exit_code: int | None
    # The exact command that produced the failure, so the unit can be run again by hand.
    command: list[str]

    def describe(self) -> str:
        if self.exit_code is None:
            return f"{self.unit} left no result; its output is in {self.log}"
        if self.exit_code < 0:
            killed_by = _signal_name(-self.exit_code)
            return f"{self.unit} was killed by {killed_by}; its output is in {self.log}"
        return f"{self.unit} failed with exit code {self.exit_code}; its output is in {self.log}"


@dataclass(frozen=True)
class RunOutcome:
    """What a run got through, and what it did not."""

    completed: tuple[str, ...]
    failure: UnitFailure | None


def run_benchmark(
    plan: Plan,
    *,
    child_command: ChildCommand | None = None,
    report: Callable[[str], None] | None = None,
) -> RunOutcome:
    """Evaluate every unit of a run in a child process of its own, stopping at the first failure."""
    child_command = child_command or build_child_command
    results_dir = plan.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    # The fingerprint goes down before any inference, so even an interrupted directory says what
    # it is.
    write_fingerprint(plan, results_dir)

    environment = child_environment()
    completed: list[str] = []
    for position, unit in enumerate(plan.units, start=1):
        files = unit_files(results_dir, unit)
        if report is not None:
            report(f"[{position}/{len(plan.units)}] {unit}")
        command = child_command(plan, unit)
        with files.log.open("w", encoding="utf-8") as log:
            # One unit at a time, each in a process that has exited before the next one starts:
            # bitsandbytes VRAM does not come back reliably within one process.
            child = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
                check=False,
            )
        if child.returncode != 0:
            return _halted(completed, unit, files.log, child.returncode, command)
        # The results file is what says a unit finished, so it is what has to be there.
        if not files.results.exists():
            return _halted(completed, unit, files.log, None, command)
        completed.append(unit)
    return RunOutcome(completed=tuple(completed), failure=None)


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


def _halted(
    completed: list[str],
    unit: str,
    log: Path,
    exit_code: int | None,
    command: list[str],
) -> RunOutcome:
    failure = UnitFailure(unit=unit, log=log, exit_code=exit_code, command=command)
    return RunOutcome(completed=tuple(completed), failure=failure)


def cache_prefix(results_dir: Path) -> Path:
    """What the harness is handed as `use_cache`, which it opens as `<prefix>_rank<rank>.db`."""
    return Path(results_dir) / CACHE_PREFIX


def unit_files(results_dir: Path, unit: str) -> UnitFiles:
    results_dir = Path(results_dir)
    return UnitFiles(
        results=results_dir / f"{unit}.json",
        samples=results_dir / f"{unit}.samples.jsonl",
        log=results_dir / f"{unit}.log",
    )


def write_fingerprint(plan: Plan, results_dir: Path) -> Path:
    """Record what this invocation is about to put in a results directory."""
    path = Path(results_dir) / FINGERPRINT_NAME
    _replace_with_json(
        path,
        {
            "model": plan.model,
            "precision": plan.precision,
            "runner": plan.runner,
            "model_args": dict(plan.model_args),
            "harness": {"version": plan.harness.version, "commit": plan.harness.commit},
        },
    )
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
