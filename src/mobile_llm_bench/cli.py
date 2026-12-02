"""Command line entry point: thin wrappers over the importable plan functions."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from mobile_llm_bench import plan as planning
from mobile_llm_bench.plan import PRECISION_FLAGS, Plan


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
    if args.command == "run":
        return _run(args)
    parser.error(f"unknown command {args.command!r}")
    return 2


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

    print(
        "error: executing a benchmark run is not implemented yet; "
        "pass --dry-run to inspect the plan",
        file=sys.stderr,
    )
    return 2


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
