"""The whole taskgroup, scored again with every response served from the response cache.

`python -m mobile_llm_bench.aggregate --taskgroup <name> --model-args '<json>' --results-dir <dir>`
is the child a run spawns as its closing phase, and the command its log makes re-runnable by
hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from mobile_llm_bench.plan import RUNNER
from mobile_llm_bench.run import cache_prefix, write_aggregate_results


def evaluate_taskgroup(
    *, taskgroup: str, model_args: Mapping[str, str], results_dir: Path
) -> None:
    """Score every unit of a taskgroup again, reusing the responses the units already got.

    The numbers this leaves behind are the harness's own aggregation of the taskgroup's members —
    weighted means and pooled standard errors — never an arithmetic of ours.
    """
    from lm_eval import simple_evaluate

    results = simple_evaluate(
        model=RUNNER,
        model_args=dict(model_args),
        tasks=[taskgroup],
        use_cache=str(cache_prefix(results_dir)),
        # Per-sample scores for a whole taskgroup are gigabytes of data nobody aggregates from.
        log_samples=False,
    )
    if results is None:
        raise RuntimeError(f"{taskgroup} produced no results in this process")
    write_aggregate_results(results, results_dir, taskgroup)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mobile_llm_bench.aggregate",
        description="Score a benchmark run's whole taskgroup again from its response cache.",
    )
    parser.add_argument("--taskgroup", required=True, help="taskgroup to score as a whole")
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
    evaluate_taskgroup(
        taskgroup=args.taskgroup, model_args=model_args, results_dir=Path(args.results_dir)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
