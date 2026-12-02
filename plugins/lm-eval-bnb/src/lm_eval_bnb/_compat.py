"""Version check for the harness feature this plugin is built on."""

from __future__ import annotations


def require_plugin_support() -> None:
    """Fail once, with an actionable message, when the installed harness predates plugins.

    Plugin entry points land in lm-eval 0.4.14; the last release without them is 0.4.13.
    """
    try:
        from lm_eval.api.registry import load_plugins  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "lm-eval-bnb requires lm-eval>=0.4.14 for model plugin support. "
            "Install the harness from source: "
            "pip install git+https://github.com/EleutherAI/lm-evaluation-harness"
        ) from exc
