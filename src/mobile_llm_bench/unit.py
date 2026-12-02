"""One evaluation unit, evaluated in a process of its own.

`python -m mobile_llm_bench.unit --task <unit> --model-args '<json>' --results-dir <dir>` is the
child a benchmark run spawns, and the command its log makes re-runnable by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from mobile_llm_bench.plan import RUNNER
from mobile_llm_bench.run import cache_prefix, write_unit_results


def evaluate_unit(
    *,
    task: str,
    model_args: Mapping[str, str],
    results_dir: Path,
    runner: str = RUNNER,
) -> None:
    """Evaluate one unit, leaving its scores in the run's results directory and responses cached."""
    from lm_eval import simple_evaluate

    results = simple_evaluate(
        model=runner,
        model_args=dict(model_args),
        tasks=[task],
        use_cache=str(cache_prefix(results_dir)),
        log_samples=True,
    )
    if results is None:
        raise RuntimeError(f"{task} produced no results in this process")
    write_unit_results(results, results_dir, task)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mobile_llm_bench.unit",
        description="Evaluate one unit of a benchmark run.",
    )
    parser.add_argument("--task", required=True, help="evaluation unit to evaluate")
    parser.add_argument(
        "--model-args",
        required=True,
        metavar="JSON",
        help="model arguments, as recorded in the run's fingerprint",
    )
    parser.add_argument(
        "--results-dir",
        required=True,
        metavar="DIR",
        help="the benchmark run's results directory; the response cache lives inside it",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        model_args = json.loads(args.model_args)
    except json.JSONDecodeError as exc:
        print(f"error: --model-args is not JSON: {exc}", file=sys.stderr)
        return 2
    evaluate_unit(task=args.task, model_args=model_args, results_dir=Path(args.results_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
