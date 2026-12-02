"""``python -m lm_eval_bnb`` — report whether the installed harness can see this plugin."""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, version


def main() -> int:
    try:
        harness = version("lm_eval")
    except PackageNotFoundError:
        print("lm_eval is not installed in this environment", file=sys.stderr)
        return 1

    from lm_eval_bnb._compat import require_plugin_support

    try:
        require_plugin_support()
    except ImportError as exc:
        print(f"UNSUPPORTED harness lm_eval {harness}: {exc}", file=sys.stderr)
        return 1

    from lm_eval.api.registry import get_model

    try:
        get_model("hf-bnb")
    except ValueError as exc:
        print(
            f"lm_eval {harness} supports plugins but does not see this one; "
            f"reinstall the plugin package. {exc}",
            file=sys.stderr,
        )
        return 1

    print(f"ok: lm_eval {harness} resolves --model hf-bnb")
    return 0


if __name__ == "__main__":
    sys.exit(main())
