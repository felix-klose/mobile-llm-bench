"""The scaffolding the two child processes of a benchmark run share.

Both children a run spawns — the one that evaluates a single evaluation unit and the one that
scores a whole taskgroup again — read the same command line, evaluate through one `simple_evaluate`
call over the run's response cache, and report malformed arguments the same way. Only what they
evaluate and which scores they keep differ, which is each child's own module.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mobile_llm_bench.plan import RUNNER
from mobile_llm_bench.run import cache_prefix


def evaluate_over_cache(
    *,
    tasks: Sequence[str],
    model_args: Mapping[str, str],
    results_dir: Path,
    log_samples: bool,
) -> Mapping[str, Any]:
    """One `simple_evaluate` call over the run's response cache, in the child process that makes it."""
    from lm_eval import simple_evaluate
    from lm_eval.utils import setup_logging

    # The harness's own entry point configures its logging, and a child that calls it directly has
    # to as well: unconfigured, every record below WARNING is dropped and the child log holds little
    # more than progress bars. The level stays the harness's own default; `LMEVAL_LOG_LEVEL`
    # overrides it, and the child inherits the parent's environment.
    setup_logging()

    results = simple_evaluate(
        model=RUNNER,
        model_args=dict(model_args),
        tasks=list(tasks),
        use_cache=str(cache_prefix(results_dir)),
        log_samples=log_samples,
    )
    if results is None:
        raise RuntimeError(f"{', '.join(tasks)} produced no results in this process")
    return results


def child_parser(
    *,
    prog: str,
    description: str,
    subject_flag: str,
    subject_help: str,
) -> argparse.ArgumentParser:
    """The command line every child of a run reads: its subject, model args, results directory."""
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument(subject_flag, required=True, help=subject_help)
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


def child_main(
    argv: Sequence[str] | None,
    parser: argparse.ArgumentParser,
    evaluate: Callable[[argparse.Namespace], None],
) -> int:
    """Read the command line a run built for its child, then run the child it names."""
    args = parser.parse_args(argv)
    try:
        args.model_args = json.loads(args.model_args)
    except json.JSONDecodeError as exc:
        print(f"error: --model-args is not JSON: {exc}", file=sys.stderr)
        return 2
    evaluate(args)
    return 0
