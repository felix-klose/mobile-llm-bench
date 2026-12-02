"""Command line entry point: thin wrappers over the importable plan and run functions."""

from __future__ import annotations

import argparse
import shlex
import sys
from collections.abc import Sequence

from mobile_llm_bench import plan as planning
from mobile_llm_bench.plan import PRECISION_FLAGS, Plan
from mobile_llm_bench.run import (
    AggregateFailure,
    FingerprintMismatch,
    UnitFailure,
    run_aggregate,
    run_benchmark,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mobile_llm_bench",
        description="Benchmark a target model over cached evaluation units.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    run = subcommands.add_parser(
        "run", help="plan a benchmark run and, unless --dry-run, execute it"
    )
    _add_plan_arguments(run)
    _add_run_arguments(run)

    aggregate = subcommands.add_parser(
        "aggregate",
        help="score a benchmark run's whole taskgroup again from its response cache",
    )
    _add_plan_arguments(aggregate)
    return parser


def _add_plan_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        required=True,
        help="target model: a hub id such as Qwen/Qwen2.5-0.5B, or a local path",
    )
    parser.add_argument(
        "--precision",
        required=True,
        choices=sorted(PRECISION_FLAGS),
        help="precision label this run is filed under",
    )
    parser.add_argument(
        "--model-args",
        default=None,
        metavar="KEY=VALUE,...",
        help="runner arguments passed through as-is and recorded in the run's fingerprint",
    )
    parser.add_argument(
        "--results-root",
        default="results",
        metavar="DIR",
        help="directory the benchmark run's results directory is created under",
    )


def _add_run_arguments(run: argparse.ArgumentParser) -> None:
    run.add_argument(
        "--tasks",
        nargs="+",
        metavar="UNIT",
        help="evaluate only these evaluation units of the taskgroup",
    )
    run.add_argument(
        "--force",
        action="store_true",
        help=(
            "evaluate units that are already done again, and reuse a results directory that "
            "recorded a different model, revision, precision label or set of model arguments"
        ),
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan without loading weights, touching a device or downloading datasets",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "aggregate":
        return _aggregate(args)
    return _run(args)


def _planned(args: argparse.Namespace) -> Plan:
    return planning.build_plan(
        args.model,
        args.precision,
        results_root=args.results_root,
        model_args=planning.parse_model_args(args.model_args),
        tasks=getattr(args, "tasks", None),
    )


def _run(args: argparse.Namespace) -> int:
    try:
        plan = _planned(args)
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(render_plan(plan))
        return 0
    return _execute(plan, force=args.force)


def _aggregate(args: argparse.Namespace) -> int:
    try:
        plan = _planned(args)
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        outcome = run_aggregate(plan, report=lambda line: print(line, flush=True))
    except FingerprintMismatch as refusal:
        print(f"error: {refusal.describe()}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"\ninterrupted; {plan.results_dir} keeps what was answered", file=sys.stderr)
        return 130
    if outcome.failure is not None:
        return _report_failure(outcome.failure)
    print(f"group scores in {outcome.files.results}")
    return 0


def _execute(plan: Plan, *, force: bool) -> int:
    try:
        outcome = run_benchmark(plan, force=force, report=lambda line: print(line, flush=True))
    except FingerprintMismatch as refusal:
        # Nothing has been evaluated: the directory belongs to a different configuration.
        print(f"error: {refusal.describe()}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        # The response cache keeps every request answered so far; saying so is the useful part.
        print(f"\ninterrupted; {plan.results_dir} keeps what was answered", file=sys.stderr)
        return 130
    failure = outcome.failure
    if failure is not None:
        return _report_failure(failure)
    evaluated, skipped = len(outcome.completed), len(outcome.skipped)
    if evaluated:
        print(f"evaluated {evaluated} evaluation {_unit_word(evaluated)} in {plan.results_dir}")
        if skipped:
            print(f"skipped {skipped} already evaluated {_unit_word(skipped)}")
    elif skipped:
        print(
            f"nothing to evaluate: {skipped} evaluation {_unit_word(skipped)} "
            f"already in {plan.results_dir}"
        )
    else:
        print(f"nothing to evaluate in {plan.results_dir}")
    if outcome.aggregate is not None:
        print(f"group scores in {outcome.aggregate.files.results}")
    return 0


def _report_failure(failure: UnitFailure | AggregateFailure) -> int:
    print(f"error: {failure.describe()}", file=sys.stderr)
    print(f"rerun it with: {shlex.join(failure.command)}", file=sys.stderr)
    return 1


def _unit_word(count: int) -> str:
    return "unit" if count == 1 else "units"


def render_plan(plan: Plan) -> str:
    model_args = ", ".join(f"{key}={plan.model_args[key]}" for key in sorted(plan.model_args))
    lines = [
        "benchmark run plan",
        f"  target model:  {plan.model}",
        f"  precision:     {plan.precision}",
        f"  runner:        {plan.runner}",
        f"  results:       {plan.results_dir}",
        f"  harness:       {plan.harness.describe()}",
        f"  model args:    {model_args}",
        f"  aggregate:     {_aggregate_line(plan)}",
        f"  evaluation {_unit_word(len(plan.units))} ({len(plan.units)}):",
    ]
    lines.extend(f"    - {unit}" for unit in plan.units)
    return "\n".join(lines)


def _aggregate_line(plan: Plan) -> str:
    if plan.group is None:
        return "none (--tasks narrowed this run to some of the taskgroup's units)"
    return f"{plan.group} (the whole taskgroup, scored again from the response cache)"
