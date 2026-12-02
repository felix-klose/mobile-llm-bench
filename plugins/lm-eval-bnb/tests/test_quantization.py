"""The translator is the plugin's real logic, so it is tested without torch models or a GPU."""

import pytest
import torch
from transformers import BitsAndBytesConfig

from lm_eval_bnb.quantization import split_bitsandbytes_args

FORWARDED = {"pretrained": "org/model", "batch_size": 4}


def test_no_flags_returns_no_config_and_forwards_everything():
    config, remaining = split_bitsandbytes_args(dict(FORWARDED))

    assert config is None
    assert remaining == FORWARDED


def test_explicit_false_flags_do_not_quantize():
    config, remaining = split_bitsandbytes_args(
        {**FORWARDED, "load_in_4bit": False, "load_in_8bit": "false"}
    )

    assert config is None
    assert remaining == FORWARDED


def test_4bit_defaults_are_reproducible_across_machines():
    config, _ = split_bitsandbytes_args({**FORWARDED, "load_in_4bit": True})

    assert isinstance(config, BitsAndBytesConfig)
    assert config.load_in_4bit is True
    assert config.load_in_8bit is False
    assert config.bnb_4bit_quant_type == "nf4"
    assert config.bnb_4bit_use_double_quant is True
    assert config.bnb_4bit_compute_dtype == torch.float16


@pytest.mark.parametrize(
    ("requested", "expected"),
    [("bfloat16", torch.bfloat16), ("bf16", torch.bfloat16), (torch.bfloat16, torch.bfloat16)],
)
def test_compute_dtype_follows_the_requested_model_dtype(requested, expected):
    config, _ = split_bitsandbytes_args({**FORWARDED, "load_in_4bit": "true"}, dtype=requested)

    assert config.bnb_4bit_compute_dtype == expected


@pytest.mark.parametrize("requested", ["auto", None, "float8"])
def test_unresolvable_model_dtype_falls_back_to_float16(requested):
    config, _ = split_bitsandbytes_args({**FORWARDED, "load_in_4bit": True}, dtype=requested)

    assert config.bnb_4bit_compute_dtype == torch.float16


def test_explicit_knobs_override_defaults_and_dtype_inference():
    config, _ = split_bitsandbytes_args(
        {
            **FORWARDED,
            "load_in_4bit": "TRUE",
            "bnb_4bit_compute_dtype": "float32",
            "bnb_4bit_quant_type": "fp4",
            "bnb_4bit_use_double_quant": "false",
            "bnb_4bit_quant_storage": "uint8",
        },
        dtype="bfloat16",
    )

    assert config.bnb_4bit_compute_dtype == torch.float32
    assert config.bnb_4bit_quant_type == "fp4"
    assert config.bnb_4bit_use_double_quant is False
    assert config.bnb_4bit_quant_storage == torch.uint8


def test_quantization_arguments_are_never_forwarded():
    config, remaining = split_bitsandbytes_args(
        {
            **FORWARDED,
            "load_in_4bit": 1,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": "float16",
        }
    )

    assert config is not None
    assert remaining == FORWARDED
    assert not {"load_in_4bit", "load_in_8bit", "bnb_4bit_quant_type"} & remaining.keys()


def test_arguments_survive_the_harness_model_args_parser():
    from lm_eval.utils import simple_parse_args_string

    params = simple_parse_args_string(
        "pretrained=org/model,load_in_4bit=true,bnb_4bit_compute_dtype=bfloat16"
    )

    config, remaining = split_bitsandbytes_args(params, dtype="auto")

    assert config.load_in_4bit is True
    assert config.bnb_4bit_compute_dtype == torch.bfloat16
    assert remaining == {"pretrained": "org/model"}


def test_8bit_builds_an_8bit_config():
    config, remaining = split_bitsandbytes_args({**FORWARDED, "load_in_8bit": True})

    assert config.load_in_8bit is True
    assert config.load_in_4bit is False
    assert remaining == FORWARDED


def test_both_precisions_are_rejected():
    with pytest.raises(ValueError, match="only one precision"):
        split_bitsandbytes_args({**FORWARDED, "load_in_4bit": True, "load_in_8bit": True})


def test_4bit_knobs_with_8bit_are_rejected():
    with pytest.raises(ValueError, match="only apply to 4-bit"):
        split_bitsandbytes_args({**FORWARDED, "load_in_8bit": True, "bnb_4bit_quant_type": "nf4"})


def test_4bit_knobs_without_quantization_are_rejected():
    with pytest.raises(ValueError, match="only apply to 4-bit"):
        split_bitsandbytes_args({**FORWARDED, "bnb_4bit_quant_type": "nf4"})


def test_misspelled_knob_is_rejected_rather_than_forwarded():
    with pytest.raises(TypeError, match="bnb_4bit_quant_typee"):
        split_bitsandbytes_args({**FORWARDED, "load_in_4bit": True, "bnb_4bit_quant_typee": "nf4"})


@pytest.mark.parametrize("value", ["yes", "on", 2, None, 1.0])
def test_ambiguous_flag_values_are_rejected(value):
    with pytest.raises(TypeError, match="must be a boolean"):
        split_bitsandbytes_args({**FORWARDED, "load_in_4bit": value})


def test_unknown_compute_dtype_is_rejected():
    with pytest.raises(ValueError, match="bnb_4bit_compute_dtype"):
        split_bitsandbytes_args(
            {**FORWARDED, "load_in_4bit": True, "bnb_4bit_compute_dtype": "fp8"}
        )


def test_unknown_quant_type_is_rejected():
    with pytest.raises(ValueError, match="bnb_4bit_quant_type"):
        split_bitsandbytes_args({**FORWARDED, "load_in_4bit": True, "bnb_4bit_quant_type": "int4"})


def test_input_mapping_is_not_mutated():
    params = {**FORWARDED, "load_in_4bit": True}

    split_bitsandbytes_args(params)

    assert params["load_in_4bit"] is True
