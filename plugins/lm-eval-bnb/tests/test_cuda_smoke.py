"""End-to-end check that only means anything on the CUDA host the benchmarks run on."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="hf-bnb refuses non-CUDA hosts, so this cannot run here",
)


@pytest.mark.parametrize("flag", ["load_in_4bit", "load_in_8bit"])
def test_a_real_quantized_run_finishes(flag):
    from lm_eval import simple_evaluate

    results = simple_evaluate(
        model="hf-bnb",
        model_args=f"pretrained=Qwen/Qwen2.5-0.5B,{flag}=true",
        tasks=["hellaswag"],
        limit=2,
        device="cuda",
    )

    assert results["results"]["hellaswag"]["acc,none"] >= 0.0
