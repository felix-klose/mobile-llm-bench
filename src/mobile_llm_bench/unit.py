"""One evaluation unit, evaluated in a process of its own.

`python -m mobile_llm_bench.unit --task <unit> --model-args '<json>' --results-dir <dir>` is the
child a benchmark run spawns, and the command its log makes re-runnable by hand.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

from mobile_llm_bench.child import child_main, child_parser, evaluate_over_cache
from mobile_llm_bench.run import write_unit_results


def evaluate_unit(*, task: str, model_args: Mapping[str, str], results_dir: Path) -> None:
    """Evaluate one unit, leaving its scores in the run's results directory and responses cached."""
    results = evaluate_over_cache(
        tasks=[task], model_args=model_args, results_dir=results_dir, log_samples=True
    )
    write_unit_results(results, results_dir, task)


def build_parser() -> argparse.ArgumentParser:
    return child_parser(
        prog="mobile_llm_bench.unit",
        description="Evaluate one unit of a benchmark run.",
        subject_flag="--task",
        subject_help="evaluation unit to evaluate",
    )


def main(argv: Sequence[str] | None = None) -> int:
    def evaluate(args: argparse.Namespace) -> None:
        evaluate_unit(
            task=args.task, model_args=args.model_args, results_dir=Path(args.results_dir)
        )

    return child_main(argv, build_parser(), evaluate)


if __name__ == "__main__":
    raise SystemExit(main())
