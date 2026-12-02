"""The whole taskgroup, scored again with every response served from the response cache.

`python -m mobile_llm_bench.aggregate --taskgroup <name> --model-args '<json>' --results-dir <dir>`
is the child a run spawns as its closing phase, and the command its log makes re-runnable by
hand.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

from mobile_llm_bench.child import child_main, child_parser, evaluate_over_cache
from mobile_llm_bench.run import write_aggregate_results


def evaluate_taskgroup(
    *, taskgroup: str, model_args: Mapping[str, str], results_dir: Path
) -> None:
    """Score every unit of a taskgroup again, reusing the responses the units already got.

    The numbers this leaves behind are the harness's own aggregation of the taskgroup's members —
    weighted means and pooled standard errors — never an arithmetic of ours.
    """
    results = evaluate_over_cache(
        tasks=[taskgroup], model_args=model_args, results_dir=results_dir, log_samples=False
    )
    # Per-sample scores for a whole taskgroup are gigabytes of data nobody aggregates from, so the
    # child never asks the harness for them.
    write_aggregate_results(results, results_dir, taskgroup)


def build_parser() -> argparse.ArgumentParser:
    return child_parser(
        prog="mobile_llm_bench.aggregate",
        description="Score a benchmark run's whole taskgroup again from its response cache.",
        subject_flag="--taskgroup",
        subject_help="taskgroup to score as a whole",
    )


def main(argv: Sequence[str] | None = None) -> int:
    def evaluate(args: argparse.Namespace) -> None:
        evaluate_taskgroup(
            taskgroup=args.taskgroup,
            model_args=args.model_args,
            results_dir=Path(args.results_dir),
        )

    return child_main(argv, build_parser(), evaluate)


if __name__ == "__main__":
    raise SystemExit(main())
