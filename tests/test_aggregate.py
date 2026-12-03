import json

import pytest
from fakes import fake_aggregate_results

from mobile_llm_bench.aggregate import evaluate_taskgroup, main
from mobile_llm_bench.run import cache_prefix

MODEL_ARGS = {"pretrained": "Qwen/Qwen2.5-0.5B", "load_in_4bit": "true"}


@pytest.fixture
def harness(monkeypatch):
    """Stand in for the harness at the boundary this project calls it through."""
    calls = []

    def simple_evaluate(**kwargs):
        calls.append(kwargs)
        return fake_aggregate_results()

    monkeypatch.setattr("lm_eval.simple_evaluate", simple_evaluate)
    return calls


def test_the_aggregate_pass_is_one_evaluation_call_on_the_whole_group(harness, tmp_path):
    evaluate_taskgroup(taskgroup="leaderboard", model_args=MODEL_ARGS, results_dir=tmp_path)

    assert len(harness) == 1
    assert harness[0]["model"] == "hf-bnb"
    assert harness[0]["tasks"] == ["leaderboard"]
    # The same arguments a unit was run with, read the way the harness reads them.
    assert harness[0]["model_args"] == {"pretrained": "Qwen/Qwen2.5-0.5B", "load_in_4bit": True}


def test_the_aggregate_pass_answers_from_the_runs_own_cache(harness, tmp_path):
    evaluate_taskgroup(taskgroup="leaderboard", model_args=MODEL_ARGS, results_dir=tmp_path)

    # The same prefix every unit of the run was handed, which is what makes the pass cost no
    # generation: the requests it issues were already answered.
    assert harness[0]["use_cache"] == str(cache_prefix(tmp_path))
    assert harness[0]["log_samples"] is False


def test_the_aggregate_pass_leaves_the_groups_scores_behind(harness, tmp_path):
    evaluate_taskgroup(taskgroup="leaderboard", model_args=MODEL_ARGS, results_dir=tmp_path)

    scores = json.loads((tmp_path / "leaderboard.json").read_text())
    assert scores["groups"]["leaderboard"]["acc,none"] == 0.7314
    assert scores["results"]["leaderboard_gpqa"]["acc,none"] == 0.5
    assert not (tmp_path / "leaderboard.samples.jsonl").exists()


def test_a_group_the_harness_could_not_score_leaves_no_aggregate_file(monkeypatch, tmp_path):
    monkeypatch.setattr("lm_eval.simple_evaluate", lambda **kwargs: None)

    with pytest.raises(RuntimeError, match="leaderboard"):
        evaluate_taskgroup(taskgroup="leaderboard", model_args=MODEL_ARGS, results_dir=tmp_path)

    assert not (tmp_path / "leaderboard.json").exists()


def test_the_entry_point_runs_the_aggregate_pass_for_a_group(harness, tmp_path):
    exit_code = main(
        [
            "--taskgroup",
            "leaderboard",
            "--model-args",
            json.dumps(MODEL_ARGS),
            "--results-dir",
            str(tmp_path),
        ]
    )

    assert exit_code == 0
    assert harness[0]["tasks"] == ["leaderboard"]
    assert json.loads((tmp_path / "leaderboard.json").read_text())["groups"]


def test_the_entry_point_rejects_model_args_that_are_not_json(tmp_path, capsys):
    exit_code = main(
        [
            "--taskgroup",
            "leaderboard",
            "--model-args",
            "{device: cpu",
            "--results-dir",
            str(tmp_path),
        ]
    )

    assert exit_code == 2
    assert "--model-args" in capsys.readouterr().err
    assert not (tmp_path / "leaderboard.json").exists()
