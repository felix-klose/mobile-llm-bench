import importlib
import types
from pathlib import Path

import pytest

from mobile_llm_bench.plan import (
    LEADERBOARD_GROUP,
    RUNNER,
    build_plan,
    harness_identity,
    parse_model_args,
    resolve_model_args,
    resolve_units,
    results_dir,
    unit_children,
)

# The six units the leaderboard reports on, taken from the spec's decision table rather than from
# the installed harness, so a drift between the two fails this test instead of agreeing with itself.
LEADERBOARD_UNITS = (
    "leaderboard_mmlu_pro",
    "leaderboard_bbh",
    "leaderboard_gpqa",
    "leaderboard_math_hard",
    "leaderboard_ifeval",
    "leaderboard_musr",
)


def test_units_are_the_leaderboard_groups_own_members():
    assert resolve_units() == LEADERBOARD_UNITS


def test_units_come_from_the_groups_config_not_a_constant():
    index = {
        LEADERBOARD_GROUP: types.SimpleNamespace(
            cfg={"group": LEADERBOARD_GROUP, "task": ["leaderboard_stub_a", "leaderboard_stub_b"]}
        )
    }
    task_manager = types.SimpleNamespace(task_index=index)

    assert resolve_units(task_manager) == ("leaderboard_stub_a", "leaderboard_stub_b")


def test_a_group_unit_names_the_smaller_units_it_is_made_of():
    parts = unit_children("leaderboard_bbh")

    assert len(parts) == 24
    assert "leaderboard_bbh_causal_judgement" in parts
    assert "leaderboard_bbh_web_of_lies" in parts


def test_a_unit_that_is_a_task_has_no_smaller_units():
    assert unit_children("leaderboard_bbh_causal_judgement") == ()
    assert unit_children("leaderboard_ifeval") == ()


def test_units_of_a_group_come_from_its_config_not_a_constant():
    index = {
        "some_group": types.SimpleNamespace(cfg={"group": "some_group", "task": ["a", "b"]}),
        "a": types.SimpleNamespace(cfg={"task": "a"}),
    }
    task_manager = types.SimpleNamespace(task_index=index)

    assert unit_children("some_group", task_manager) == ("a", "b")
    assert unit_children("a", task_manager) == ()


def test_a_group_whose_only_part_is_itself_has_no_smaller_units():
    # The harness's index holds groups like `scrolls_contractnli`, whose task of the same name is
    # defined elsewhere: splitting one would never reach a task, only spawn another process.
    index = {
        "scrolls_contractnli": types.SimpleNamespace(
            cfg={"group": "scrolls_contractnli", "task": "scrolls_contractnli"}
        ),
        "not_loaded": types.SimpleNamespace(cfg=None),
    }
    task_manager = types.SimpleNamespace(task_index=index)

    assert unit_children("scrolls_contractnli", task_manager) == ()
    assert unit_children("not_loaded", task_manager) == ()


def test_resolved_model_args_carry_the_precisions_legacy_flag():
    assert resolve_model_args("Qwen/Qwen2.5-0.5B", "4bit") == {
        "pretrained": "Qwen/Qwen2.5-0.5B",
        "load_in_4bit": "true",
    }
    assert resolve_model_args("Qwen/Qwen2.5-0.5B", "8bit") == {
        "pretrained": "Qwen/Qwen2.5-0.5B",
        "load_in_8bit": "true",
    }


def test_passthrough_model_args_are_merged_over_the_defaults():
    assert resolve_model_args(
        "Qwen/Qwen2.5-0.5B",
        "4bit",
        {"dtype": "bfloat16", "batch_size": "auto", "bnb_4bit_quant_type": "fp4"},
    ) == {
        "pretrained": "Qwen/Qwen2.5-0.5B",
        "load_in_4bit": "true",
        "dtype": "bfloat16",
        "batch_size": "auto",
        "bnb_4bit_quant_type": "fp4",
    }


def test_passthrough_may_not_restate_what_the_run_owns():
    for key in ("pretrained", "load_in_4bit", "load_in_8bit"):
        with pytest.raises(ValueError, match=key):
            resolve_model_args("Qwen/Qwen2.5-0.5B", "4bit", {key: "x"})


def test_unknown_precision_label_is_rejected():
    with pytest.raises(ValueError, match="4bit"):
        resolve_model_args("Qwen/Qwen2.5-0.5B", "3bit")


def test_model_args_flag_is_parsed_into_a_mapping():
    assert parse_model_args("dtype=bfloat16,batch_size=auto") == {
        "dtype": "bfloat16",
        "batch_size": "auto",
    }
    assert parse_model_args(None) == {}
    assert parse_model_args(" ") == {}


def test_malformed_model_args_flag_is_rejected():
    with pytest.raises(ValueError, match="dtype=bfloat16"):
        parse_model_args("dtype=bfloat16,oops")


def test_results_directory_mirrors_the_model_id_and_ends_with_the_precision_label():
    assert results_dir("results", "Qwen/Qwen2.5-0.5B", "4bit") == Path(
        "results/Qwen/Qwen2.5-0.5B/4bit"
    )


def test_results_directory_keeps_two_precision_labels_apart():
    four = results_dir("results", "Qwen/Qwen2.5-0.5B", "4bit")
    eight = results_dir("results", "Qwen/Qwen2.5-0.5B", "8bit")

    assert four.parent == eight.parent
    assert four != eight


def test_results_directory_handles_a_local_model_path():
    assert results_dir("results", "/home/someone/models/my-model/", "4bit") == Path(
        "results/home/someone/models/my-model/4bit"
    )


def test_harness_identity_names_the_harness_the_plan_was_resolved_against():
    identity = harness_identity()

    assert identity.version
    assert "lm-eval" in identity.describe()
    # The harness is pinned to a git commit, so the plan can say which one it was resolved against.
    assert identity.commit is not None
    assert len(identity.commit) == 40
    assert identity.commit in identity.describe()


def test_the_taskgroups_own_dependencies_are_installed():
    """Without these the harness cannot score leaderboard_math_hard, leaderboard_ifeval or
    leaderboard_mmlu_pro: they live in its `math`, `ifeval` and `sentencepiece` extras."""
    for module in ("math_verify", "sentencepiece", "langdetect", "immutabledict", "sympy"):
        importlib.import_module(module)


def test_a_plan_carries_everything_the_run_needs():
    plan = build_plan("Qwen/Qwen2.5-0.5B", "8bit", results_root="results")

    assert plan.model == "Qwen/Qwen2.5-0.5B"
    assert plan.precision == "8bit"
    assert plan.runner == RUNNER
    assert plan.model_args == {
        "pretrained": "Qwen/Qwen2.5-0.5B",
        "load_in_8bit": "true",
    }
    assert plan.results_dir == Path("results/Qwen/Qwen2.5-0.5B/8bit")
    assert plan.units == LEADERBOARD_UNITS
    assert plan.harness.version


def test_a_plan_can_narrow_the_run_to_named_units_in_the_groups_order():
    plan = build_plan(
        "Qwen/Qwen2.5-0.5B",
        "4bit",
        tasks=("leaderboard_ifeval", "leaderboard_bbh"),
    )

    assert plan.units == ("leaderboard_bbh", "leaderboard_ifeval")


def test_a_plan_of_the_whole_taskgroup_has_an_aggregate_step():
    plan = build_plan("Qwen/Qwen2.5-0.5B", "4bit", results_root="results")

    assert plan.taskgroup == LEADERBOARD_GROUP


def test_a_plan_narrowed_to_some_units_has_no_aggregate_step():
    # The group was never evaluated as a whole, so scoring it again would generate responses no
    # unit of this run answered.
    plan = build_plan("Qwen/Qwen2.5-0.5B", "4bit", tasks=("leaderboard_bbh",))

    assert plan.taskgroup is None


def test_a_plan_naming_every_unit_still_covers_the_whole_taskgroup():
    plan = build_plan("Qwen/Qwen2.5-0.5B", "4bit", tasks=LEADERBOARD_UNITS)

    assert plan.taskgroup == LEADERBOARD_GROUP


def test_a_plan_rejects_a_unit_the_group_does_not_declare():
    with pytest.raises(ValueError, match="leaderboard_bbh_causal_judgement"):
        build_plan(
            "Qwen/Qwen2.5-0.5B",
            "4bit",
            tasks=("leaderboard_bbh_causal_judgement",),
        )


def test_results_directory_refuses_to_walk_out_of_the_results_root():
    with pytest.raises(ValueError, match=r"\.\."):
        results_dir("results", "../somewhere/else", "4bit")
