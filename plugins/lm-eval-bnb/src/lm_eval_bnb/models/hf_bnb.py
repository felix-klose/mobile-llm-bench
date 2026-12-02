"""The ``hf-bnb`` runner: HFLM plus a BitsAndBytes quantization config derived from legacy flags."""

from __future__ import annotations

from typing import Any

import torch
from lm_eval.api.registry import register_model
from lm_eval.models.huggingface import HFLM

from lm_eval_bnb._compat import require_plugin_support
from lm_eval_bnb.quantization import split_bitsandbytes_args

MODEL_NAME = "hf-bnb"

require_plugin_support()


def require_cuda(device: Any) -> None:
    """Refuse to run anywhere the quantization kernels are not the ones we asked for."""
    if isinstance(device, str) and not device.startswith("cuda"):
        raise ValueError(
            f"{MODEL_NAME} requires a CUDA device, but device={device!r} does not name one. "
            "Use --model hf for an unquantized run elsewhere."
        )
    if not torch.cuda.is_available():
        raise ValueError(
            f"{MODEL_NAME} requires a CUDA device, but torch.cuda.is_available() is False. "
            "Use --model hf for an unquantized run on this host."
        )


@register_model(MODEL_NAME)
class HFBitsAndBytesLM(HFLM):
    """HFLM that accepts the legacy quantization flags and builds a quantization config from them.

    transformers 5 removed ``load_in_4bit``/``load_in_8bit`` as ``from_pretrained`` arguments, while
    the harness forwards unknown model arguments verbatim. Translating them here keeps the familiar
    command line working without leaving the keys to reach the model constructor.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        require_cuda(kwargs.get("device", "cuda"))
        super().__init__(*args, **kwargs)

    def _create_model(
        self,
        *,
        dtype: Any = "auto",
        quantization_config: Any = None,
        **kwargs: Any,
    ) -> None:
        config, remaining = split_bitsandbytes_args(kwargs, dtype=dtype)
        if config is not None:
            if quantization_config is not None:
                raise ValueError(
                    "the checkpoint already declares a quantization config, so load_in_4bit/"
                    "load_in_8bit cannot be applied on top of it. Evaluate the checkpoint as it "
                    "is, or point --model_args pretrained= at an unquantized copy."
                )
            quantization_config = config
        super()._create_model(dtype=dtype, quantization_config=quantization_config, **remaining)
