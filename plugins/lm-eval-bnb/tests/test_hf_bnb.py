"""The subclass is thin glue: registration, the CUDA gate, and what reaches HFLM."""

from importlib.metadata import entry_points

import pytest
import torch
from lm_eval.api.registry import get_model
from lm_eval.models.huggingface import HFLM
from transformers import BitsAndBytesConfig

from lm_eval_bnb.models.hf_bnb import MODEL_NAME, HFBitsAndBytesLM


def bare_runner() -> HFBitsAndBytesLM:
    """An instance without __init__, so tests never need CUDA or a tokenizer."""
    return object.__new__(HFBitsAndBytesLM)


@pytest.fixture
def captured_create_model(monkeypatch):
    captured: dict = {}

    def fake_create_model(self, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(HFLM, "_create_model", fake_create_model)
    return captured


def test_the_runner_is_registered_under_its_model_name():
    assert get_model(MODEL_NAME) is HFBitsAndBytesLM


def test_the_entry_point_declares_the_same_target():
    declared = {ep.name: ep.value for ep in entry_points(group="lm_eval.models")}

    assert declared[MODEL_NAME] == "lm_eval_bnb.models.hf_bnb:HFBitsAndBytesLM"


def test_a_host_without_cuda_is_refused_before_anything_loads(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(ValueError, match="torch.cuda.is_available"):
        HFBitsAndBytesLM(pretrained="org/model")


def test_a_non_cuda_device_is_refused(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    with pytest.raises(ValueError, match="does not name one"):
        HFBitsAndBytesLM(pretrained="org/model", device="mps")


def test_derived_config_is_handed_to_hflm(captured_create_model):
    bare_runner()._create_model(
        pretrained="org/model",
        revision="main",
        dtype="bfloat16",
        batch_size=2,
        load_in_4bit="true",
        bnb_4bit_quant_type="nf4",
    )

    config = captured_create_model["quantization_config"]
    assert isinstance(config, BitsAndBytesConfig)
    assert config.load_in_4bit is True
    assert config.bnb_4bit_quant_type == "nf4"
    assert config.bnb_4bit_compute_dtype == torch.bfloat16
    assert captured_create_model["pretrained"] == "org/model"
    assert captured_create_model["dtype"] == "bfloat16"
    assert captured_create_model["batch_size"] == 2
    assert "load_in_4bit" not in captured_create_model
    assert "bnb_4bit_quant_type" not in captured_create_model


def test_plain_runs_get_no_quantization_config(captured_create_model):
    bare_runner()._create_model(pretrained="org/model", revision="main", dtype="auto")

    assert captured_create_model["quantization_config"] is None


def test_a_checkpoint_config_is_passed_through_untouched(captured_create_model):
    declared = object()

    bare_runner()._create_model(pretrained="org/model", quantization_config=declared)

    assert captured_create_model["quantization_config"] is declared


def test_legacy_flags_cannot_stack_on_a_quantized_checkpoint():
    with pytest.raises(ValueError, match="already declares a quantization config"):
        bare_runner()._create_model(
            pretrained="org/model", quantization_config=object(), load_in_8bit=True
        )
