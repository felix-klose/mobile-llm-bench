"""Translation of legacy quantization arguments into a BitsAndBytes quantization config.

transformers 4.x accepted ``load_in_4bit``/``load_in_8bit`` (and the ``bnb_4bit_*`` knobs) directly
as ``from_pretrained`` arguments, warned that they were deprecated, and removed them in 5.x. The
harness forwards unrecognised ``--model_args`` keys verbatim, so on 5.x those keys reach the model
class constructor and raise ``TypeError``.

This module is the single place that knows the legacy spelling. It splits a model-argument mapping
into the derived config plus the arguments that should still be forwarded, so nothing downstream has
to guess.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from transformers import BitsAndBytesConfig

LEGACY_FLAGS = ("load_in_4bit", "load_in_8bit")

FOUR_BIT_KNOBS = (
    "bnb_4bit_quant_type",
    "bnb_4bit_compute_dtype",
    "bnb_4bit_use_double_quant",
    "bnb_4bit_quant_storage",
)

DEFAULT_QUANT_TYPE = "nf4"
DEFAULT_DOUBLE_QUANT = True
DEFAULT_COMPUTE_DTYPE = torch.float16

SUPPORTED_ARGUMENTS = LEGACY_FLAGS + FOUR_BIT_KNOBS

_TRUE_LITERALS = frozenset({"true", "1"})
_FALSE_LITERALS = frozenset({"false", "0"})
_QUANT_TYPES = frozenset({"nf4", "fp4"})

_DTYPE_ALIASES = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
    "float64": torch.float64,
    "fp64": torch.float64,
    "uint8": torch.uint8,
}


def parse_flag(name: str, value: Any) -> bool:
    """Interpret one legacy flag, accepting only unambiguous boolean literals."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        literal = value.strip().lower()
        if literal in _TRUE_LITERALS:
            return True
        if literal in _FALSE_LITERALS:
            return False
    elif isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise TypeError(
        f"{name} must be a boolean (true/false or 1/0), got {value!r}. "
        "Notes such as 'yes' are rejected rather than guessed at."
    )


def parse_torch_dtype(name: str, value: Any) -> torch.dtype:
    """Interpret a dtype argument, which may already be a ``torch.dtype``."""
    if isinstance(value, torch.dtype):
        return value
    if isinstance(value, str):
        try:
            return _DTYPE_ALIASES[value.strip().lower()]
        except KeyError:
            pass
        raise ValueError(f"{name} must be one of {sorted(_DTYPE_ALIASES)}, got {value!r}")
    raise TypeError(f"{name} must be a string or torch.dtype, got {type(value).__name__}")


def _parse_quant_type(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"bnb_4bit_quant_type must be a string, got {type(value).__name__}")
    quant_type = value.strip().lower()
    if quant_type not in _QUANT_TYPES:
        raise ValueError(
            f"bnb_4bit_quant_type must be one of {sorted(_QUANT_TYPES)}, got {value!r}"
        )
    return quant_type


def _derived_compute_dtype(dtype: Any) -> torch.dtype:
    """Follow the dtype the caller asked the model for, when it names a concrete one."""
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str) and dtype.strip().lower() in _DTYPE_ALIASES:
        return parse_torch_dtype("dtype", dtype)
    return DEFAULT_COMPUTE_DTYPE


def split_bitsandbytes_args(
    params: Mapping[str, Any], *, dtype: Any = "auto"
) -> tuple[BitsAndBytesConfig | None, dict[str, Any]]:
    """Split model arguments into a quantization config and the arguments left to forward.

    Returns ``(None, params)`` when no legacy flag asks for quantization. ``dtype`` is the dtype the
    caller requested for the model; it seeds the 4-bit compute dtype when that knob is absent, since
    a benchmark's precision should follow the dtype the run asked for.
    """
    remaining = dict(params)

    flags = {
        name: parse_flag(name, remaining.pop(name)) for name in LEGACY_FLAGS if name in remaining
    }
    knobs = {name: remaining.pop(name) for name in FOUR_BIT_KNOBS if name in remaining}

    unknown = sorted(key for key in remaining if key.startswith(("bnb_", "load_in_")))
    if unknown:
        raise TypeError(
            f"unrecognised bitsandbytes argument(s): {', '.join(unknown)}. "
            f"Supported arguments are: {', '.join(SUPPORTED_ARGUMENTS)}"
        )

    load_in_4bit = flags.get("load_in_4bit", False)
    load_in_8bit = flags.get("load_in_8bit", False)

    if load_in_4bit and load_in_8bit:
        raise ValueError(
            "load_in_4bit and load_in_8bit are both true, but only one precision can be used "
            "at a time"
        )

    if not load_in_4bit and not load_in_8bit:
        if knobs:
            raise ValueError(
                f"{', '.join(sorted(knobs))} only apply to 4-bit quantization, "
                "but neither load_in_4bit nor load_in_8bit was set to true"
            )
        return None, remaining

    if load_in_8bit:
        if knobs:
            raise ValueError(
                f"{', '.join(sorted(knobs))} only apply to 4-bit quantization, "
                "but load_in_8bit is set"
            )
        return BitsAndBytesConfig(load_in_8bit=True), remaining

    compute_dtype = (
        parse_torch_dtype("bnb_4bit_compute_dtype", knobs["bnb_4bit_compute_dtype"])
        if "bnb_4bit_compute_dtype" in knobs
        else _derived_compute_dtype(dtype)
    )
    quant_storage = (
        parse_torch_dtype("bnb_4bit_quant_storage", knobs["bnb_4bit_quant_storage"])
        if "bnb_4bit_quant_storage" in knobs
        else None
    )
    use_double_quant = (
        parse_flag("bnb_4bit_use_double_quant", knobs["bnb_4bit_use_double_quant"])
        if "bnb_4bit_use_double_quant" in knobs
        else DEFAULT_DOUBLE_QUANT
    )
    quant_type = (
        _parse_quant_type(knobs["bnb_4bit_quant_type"])
        if "bnb_4bit_quant_type" in knobs
        else DEFAULT_QUANT_TYPE
    )

    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=use_double_quant,
        **({"bnb_4bit_quant_storage": quant_storage} if quant_storage is not None else {}),
    )
    return config, remaining
