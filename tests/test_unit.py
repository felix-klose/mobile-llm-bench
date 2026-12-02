import json

import pytest
from fakes import fake_results

from mobile_llm_bench.unit import evaluate_unit

MODEL_ARGS = {"pretrained": "Qwen/Qwen2.5-0.5B", "load_in_4bit": "true"}


@pytest.fixture
def harness(monkeypatch):
    """Stand in for the harness at the boundary this project calls it through."""
    calls = []

    def simple_evaluate(**kwargs):
        calls.append(kwargs)
        return fake_results(*kwargs["tasks"])

    monkeypatch.setattr("lm_eval.simple_evaluate", simple_evaluate)
    return calls


def test_a_unit_is_one_evaluation_call_on_the_planned_runner(harness, tmp_path):
    evaluate_unit(task="leaderboard_bbh", model_args=MODEL_ARGS, results_dir=tmp_path)

    assert len(harness) == 1
    assert harness[0]["model"] == "hf-bnb"
    assert harness[0]["tasks"] == ["leaderboard_bbh"]
    assert harness[0]["model_args"] == MODEL_ARGS


def test_a_units_responses_are_cached_inside_the_results_directory(harness, tmp_path):
    evaluate_unit(task="leaderboard_bbh", model_args=MODEL_ARGS, results_dir=tmp_path)

    # The harness turns the prefix it is given into `responses_rank0.db`.
    assert f"{harness[0]['use_cache']}_rank0.db" == str(tmp_path / "responses_rank0.db")


def test_every_unit_of_a_run_shares_the_one_cache(harness, tmp_path):
    evaluate_unit(task="leaderboard_bbh", model_args=MODEL_ARGS, results_dir=tmp_path)
    evaluate_unit(task="leaderboard_gpqa", model_args=MODEL_ARGS, results_dir=tmp_path)

    assert harness[0]["use_cache"] == harness[1]["use_cache"]


def test_a_unit_leaves_its_scores_and_per_sample_scores_behind(harness, tmp_path):
    evaluate_unit(task="leaderboard_bbh", model_args=MODEL_ARGS, results_dir=tmp_path)

    scores = json.loads((tmp_path / "leaderboard_bbh.json").read_text())
    assert scores["results"]["leaderboard_bbh"]["acc,none"] == 0.5
    sample_lines = (tmp_path / "leaderboard_bbh.samples.jsonl").read_text().splitlines()
    assert [json.loads(line)["doc_id"] for line in sample_lines] == [0]


def test_a_unit_the_harness_could_not_score_leaves_no_result(monkeypatch, tmp_path):
    monkeypatch.setattr("lm_eval.simple_evaluate", lambda **kwargs: None)

    with pytest.raises(RuntimeError, match="leaderboard_bbh"):
        evaluate_unit(task="leaderboard_bbh", model_args=MODEL_ARGS, results_dir=tmp_path)

    assert not (tmp_path / "leaderboard_bbh.json").exists()
