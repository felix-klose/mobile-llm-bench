"""Command line entry point: thin wrappers over the importable plan functions."""

from __future__ import annotations

import argparse
import shlex
import sys
from collections.abc import Sequence

from mobile_llm_bench import plan as planning
from mobile_llm_bench.plan import PRECISION_FLAGS, Plan
from mobile_llm_bench.run import build_child_command, run_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mobile_llm_bench",
        description="Benchmark a target model over cached evaluation units.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    run = subcommands.add_parser(
        "run", help="plan a benchmark run and, unless --dry-run, execute it"
    )
    _add_run_arguments(run)
    return parser


def _add_run_arguments(run: argparse.ArgumentParser) -> None:
    run.add_argument(
        "--model",
        required=True,
        help="target model: a hub id such as Qwen/Qwen2.5-0.5B, or a local path",
    )
    run.add_argument(
        "--precision",
        required=True,
        choices=sorted(PRECISION_FLAGS),
        help="precision label this run is filed under",
    )
    run.add_argument(
        "--model-args",
        default=None,
        metavar="KEY=VALUE,...",
        help="runner arguments passed through as-is and recorded in the run's fingerprint",
    )
    run.add_argument(
        "--results-root",
        default="results",
        metavar="DIR",
        help="directory the benchmark run's results directory is created under",
    )
    run.add_argument(
        "--tasks",
        nargs="+",
        metavar="UNIT",
        help="evaluate only these evaluation units of the taskgroup",
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan without loading weights, touching a device or downloading datasets",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return _run(args)


def _run(args: argparse.Namespace) -> int:
    try:
        plan = planning.build_plan(
            args.model,
            args.precision,
            results_root=args.results_root,
            model_args=planning.parse_model_args(args.model_args),
            tasks=args.tasks,
        )
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(render_plan(plan))
        return 0
    return _execute(plan)


def _execute(plan: Plan) -> int:
    try:
        outcome = run_benchmark(plan, report=lambda line: print(line, flush=True))
    except KeyboardInterrupt:
        # The response cache keeps every request answered so far; saying so is the useful part.
        print(f"\ninterrupted; {plan.results_dir} keeps what was answered", file=sys.stderr)
        return 130
    if outcome.failure is not None:
        print(f"error: {outcome.failure.describe()}", file=sys.stderr)
        command = build_child_command(plan, outcome.failure.unit, plan.results_dir)
        print(f"rerun it with: {shlex.join(command)}", file=sys.stderr)
        return 1
    unit_word = "unit" if len(outcome.completed) == 1 else "units"
    print(f"evaluated {len(outcome.completed)} evaluation {unit_word} in {plan.results_dir}")
    return 0


def render_plan(plan: Plan) -> str:
    model_args = ", ".join(f"{key}={plan.model_args[key]}" for key in sorted(plan.model_args))
    unit_word = "unit" if len(plan.units) == 1 else "units"
    lines = [
        "benchmark run plan",
        f"  target model:  {plan.model}",
        f"  precision:     {plan.precision}",
        f"  runner:        {plan.runner}",
        f"  results:       {plan.results_dir}",
        f"  harness:       {plan.harness.describe()}",
        f"  model args:    {model_args}",
        f"  evaluation {unit_word} ({len(plan.units)}):",
    ]
    lines.extend(f"    - {unit}" for unit in plan.units)
    return "\n".join(lines)
