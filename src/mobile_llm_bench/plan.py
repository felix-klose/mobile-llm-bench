"""What a benchmark run will do, resolved from the installed harness without touching a device."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata
from pathlib import Path, PurePosixPath
from typing import Any

LEADERBOARD_GROUP = "leaderboard"

# The runner the plugin in `plugins/lm-eval-bnb` registers with the harness.
RUNNER = "hf-bnb"

# Precision label -> the legacy quantization flag that asks the runner for it.
PRECISION_FLAGS = {"4bit": "load_in_4bit", "8bit": "load_in_8bit"}

# Keys the benchmark run itself decides; a `--model-args` passthrough may not restate them.
RESERVED_MODEL_ARGS = ("pretrained", *PRECISION_FLAGS.values())

# The harness distribution, under the name it publishes itself as.
HARNESS_NAME = "lm-eval"


@dataclass(frozen=True)
class HarnessIdentity:
    """The evaluation harness a plan was resolved against."""

    version: str
    commit: str | None

    def describe(self) -> str:
        if self.commit is None:
            return f"{HARNESS_NAME} {self.version}"
        return f"{HARNESS_NAME} {self.version} ({self.commit})"


@dataclass(frozen=True)
class Plan:
    """One benchmark run, before anything is loaded or downloaded."""

    model: str
    precision: str
    runner: str
    model_args: dict[str, str]
    results_dir: Path
    units: tuple[str, ...]
    # The taskgroup whose aggregate scores this run reports, or `None` when the run was narrowed to
    # some of its units: a taskgroup that was never evaluated as a whole would have to generate the
    # responses of the units left out.
    taskgroup: str | None
    harness: HarnessIdentity


def harness_identity() -> HarnessIdentity:
    """Identify the installed harness, including the commit when it came from git."""
    distribution = metadata.distribution(HARNESS_NAME)
    commit = None
    try:
        direct_url = json.loads(distribution.read_text("direct_url.json") or "{}")
    except (FileNotFoundError, json.JSONDecodeError):
        direct_url = {}
    vcs_info = direct_url.get("vcs_info")
    if isinstance(vcs_info, dict):
        commit = vcs_info.get("commit_id")
    return HarnessIdentity(version=distribution.version, commit=commit)


def resolve_units(task_manager: Any = None) -> tuple[str, ...]:
    """The evaluation units of the leaderboard taskgroup, read from the harness's own index."""
    if task_manager is None:
        task_manager = _task_manager()
    cfg = task_manager.task_index[LEADERBOARD_GROUP].cfg
    return _members(cfg)


def unit_children(unit: str, task_manager: Any = None) -> tuple[str, ...]:
    """The evaluation units a group unit is made of, or nothing for a unit that is a task.

    A unit that dies is retried as these, so this is what recursion down to leaf tasks follows.
    """
    if task_manager is None:
        task_manager = _task_manager()
    cfg = task_manager.task_index[unit].cfg
    # The index also holds tasks whose yaml was never loaded; those say nothing about being a group,
    # and a task is where splitting has to stop anyway.
    if not isinstance(cfg, Mapping) or "group" not in cfg:
        return ()
    members = _members(cfg)
    # A group whose only part is itself would be split into another process forever.
    return () if members == (unit,) else members


def _members(cfg: Mapping[str, Any]) -> tuple[str, ...]:
    members = cfg["task"]
    if isinstance(members, str):
        members = [members]
    return tuple(members)


def parse_model_args(raw: str | None) -> dict[str, str]:
    """Parse a `key=value,key=value` passthrough into a mapping."""
    if raw is None or not raw.strip():
        return {}
    parsed: dict[str, str] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        key, sep, value = entry.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"model argument {entry!r} is not of the form key=value (in {raw!r})")
        parsed[key.strip()] = value.strip()
    return parsed


def resolve_model_args(
    model: str, precision: str, overrides: Mapping[str, str] | None = None
) -> dict[str, str]:
    """The model arguments the runner will receive for this target model at this precision label."""
    _check_precision(precision)
    overrides = dict(overrides or {})
    reserved = sorted(key for key in overrides if key in RESERVED_MODEL_ARGS)
    if reserved:
        raise ValueError(
            f"{', '.join(reserved)} may not appear in model arguments: "
            "the benchmark run sets them from the target model and precision label"
        )
    model_args = {"pretrained": model, PRECISION_FLAGS[precision]: "true"}
    model_args.update(overrides)
    return model_args


def results_dir(results_root: str | Path, model: str, precision: str) -> Path:
    """The directory a benchmark run occupies: the model id's slashes, then the precision label."""
    _check_precision(precision)
    # A local model path and a hub id both name directories; drop the rooted prefix so an absolute
    # path cannot escape the results root.
    parts = [
        part for part in PurePosixPath(model.replace("\\", "/")).parts if part not in ("", "/")
    ]
    if not parts:
        raise ValueError(f"target model {model!r} does not name a directory")
    if any(part in (".", "..") for part in parts):
        raise ValueError(f"target model {model!r} must not contain '.' or '..' path segments")
    return Path(results_root).joinpath(*parts, precision)


def build_plan(
    model: str,
    precision: str,
    *,
    results_root: str | Path = "results",
    model_args: Mapping[str, str] | None = None,
    tasks: Sequence[str] | None = None,
    task_manager: Any = None,
) -> Plan:
    """Resolve everything a run will do, without a device, a weight load or a dataset download."""
    if task_manager is None:
        task_manager = _task_manager()
    taskgroup_units = resolve_units(task_manager)
    units = taskgroup_units
    if tasks:
        requested = set(tasks)
        unknown = [task for task in tasks if task not in units]
        if unknown:
            raise ValueError(
                f"{', '.join(unknown)} is not a unit of the {LEADERBOARD_GROUP} taskgroup; "
                f"its units are {', '.join(units)}"
            )
        units = tuple(unit for unit in units if unit in requested)
    return Plan(
        model=model,
        precision=precision,
        runner=RUNNER,
        model_args=resolve_model_args(model, precision, model_args),
        results_dir=results_dir(results_root, model, precision),
        units=units,
        taskgroup=LEADERBOARD_GROUP if units == taskgroup_units else None,
        harness=harness_identity(),
    )


def _check_precision(precision: str) -> None:
    if precision not in PRECISION_FLAGS:
        raise ValueError(
            f"precision label must be one of {sorted(PRECISION_FLAGS)}, got {precision!r}"
        )


@lru_cache(maxsize=1)
def _task_manager() -> Any:
    """The harness's task index, built once per process: scanning every task yaml is costly."""
    from lm_eval.tasks import TaskManager

    return TaskManager()
