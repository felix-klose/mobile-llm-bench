"""lm-eval model plugin that applies BitsAndBytes quantization from legacy model arguments."""

from __future__ import annotations

try:
    from lm_eval_bnb.models.hf_bnb import MODEL_NAME, HFBitsAndBytesLM
except ImportError as exc:
    raise ImportError(
        f"lm-eval-bnb could not be imported: {exc}. The runner imports the harness's HuggingFace "
        "model, which needs the dependencies the harness keeps in its `hf` extra. Install them, or "
        "reinstall this plugin so its own dependencies are resolved: "
        "pip install -e path/to/plugins/lm-eval-bnb"
    ) from exc

__all__ = ["MODEL_NAME", "HFBitsAndBytesLM"]
