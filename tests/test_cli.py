import os
import subprocess
import sys
import tomllib
from importlib import import_module
from pathlib import Path

import pytest

from mobile_llm_bench.cli import main
from mobile_llm_bench.plan import build_plan
from mobile_llm_bench.run import (
    AggregateFailure,
    AggregateOutcome,
    RunOutcome,
    aggregate_files,
    write_fingerprint,
)

SRC = Path(__file__).resolve().parents[1] / "src"
ROOT = SRC.parent


def dry_run(capsys, *args):
    exit_code = main(["run", "--model", "Qwen/Qwen2.5-0.5B", "--precision", "4bit", *args])
    captured = capsys.readouterr()
    return exit_code, captured.out, captured.err


def test_dry_run_prints_the_plan_and_succeeds(capsys):
    exit_code, out, _ = dry_run(capsys, "--dry-run")

    assert exit_code == 0
    assert "results/Qwen/Qwen2.5-0.5B/4bit" in out
    assert "load_in_4bit=true" in out
    assert "pretrained=Qwen/Qwen2.5-0.5B" in out
    assert "lm-eval" in out


def test_dry_run_names_every_evaluation_unit(capsys):
    _, out, _ = dry_run(capsys, "--dry-run")

    for unit in (
        "leaderboard_mmlu_pro",
        "leaderboard_bbh",
        "leaderboard_gpqa",
        "leaderboard_math_hard",
        "leaderboard_ifeval",
        "leaderboard_musr",
    ):
        assert unit in out
    assert "6" in out


def test_dry_run_shows_the_eight_bit_label_and_its_flag(capsys):
    exit_code = main(["run", "--model", "Qwen/Qwen2.5-0.5B", "--precision", "8bit", "--dry-run"])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "load_in_8bit=true" in out
    assert "load_in_4bit" not in out
    assert "results/Qwen/Qwen2.5-0.5B/8bit" in out


def test_dry_run_passes_model_args_through(capsys):
    _, out, _ = dry_run(capsys, "--dry-run", "--model-args", "dtype=bfloat16,batch_size=auto")

    assert "dtype=bfloat16" in out
    assert "batch_size=auto" in out


def test_dry_run_narrows_the_units_to_the_named_tasks(capsys):
    _, out, _ = dry_run(capsys, "--dry-run", "--tasks", "leaderboard_bbh")

    assert "leaderboard_bbh" in out
    assert "leaderboard_mmlu_pro" not in out
    assert "evaluation unit (1)" in out


def test_a_task_outside_the_taskgroup_is_a_usage_error(capsys):
    exit_code, out, err = dry_run(capsys, "--dry-run", "--tasks", "leaderboard_bbh_nope")

    assert exit_code != 0
    assert "leaderboard_bbh_nope" in err
    assert "results/" not in out


def test_an_unknown_precision_label_is_rejected_by_the_parser(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["run", "--model", "Qwen/Qwen2.5-0.5B", "--precision", "3bit", "--dry-run"])

    assert excinfo.value.code == 2


def test_a_run_without_dry_run_evaluates_the_planned_units(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(
        "mobile_llm_bench.cli.run_benchmark",
        lambda plan, **kwargs: RunOutcome(completed=plan.units, failure=None),
    )

    exit_code = main(
        [
            "run",
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--precision",
            "4bit",
            "--results-root",
            str(tmp_path),
            "--tasks",
            "leaderboard_bbh",
        ]
    )
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "1 evaluation unit" in out
    assert str(tmp_path / "Qwen/Qwen2.5-0.5B/4bit") in out


def test_a_unit_that_cannot_be_evaluated_fails_the_run_and_names_the_task_it_got_down_to(
    tmp_path, capsys
):
    """A real child, which cannot load this model: the unit is retried as the units it is made of,
    all of which fail in turn, and the run reports the task recursion reached rather than a
    score."""
    exit_code = main(
        [
            "run",
            "--model",
            str(tmp_path / "no-such-model"),
            "--precision",
            "4bit",
            "--results-root",
            str(tmp_path / "results"),
            "--tasks",
            "leaderboard_bbh",
        ]
    )
    err = capsys.readouterr().err

    assert exit_code != 0
    assert "leaderboard_bbh_boolean_expressions" in err
    [log] = list((tmp_path / "results").rglob("leaderboard_bbh_boolean_expressions.log"))
    assert log.read_text(), "the child's output has to be kept somewhere"
    assert str(log) in err
    assert "mobile_llm_bench.unit" in err, "the failure has to be re-runnable by hand"
    assert not list((tmp_path / "results").rglob("leaderboard_bbh.json"))


def test_the_package_installs_the_console_script():
    """Read from pyproject: an editable install leaves an egg-info in the root that shadows the
    installed distribution's metadata, so `importlib.metadata` cannot answer this from here."""
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]

    assert scripts == {"mobile_llm_bench": "mobile_llm_bench.cli:main"}
    module, _, attribute = scripts["mobile_llm_bench"].partition(":")
    assert getattr(import_module(module), attribute) is main


def test_the_module_entry_point_plans_without_a_cuda_device():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SRC), env.get("PYTHONPATH")]))

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mobile_llm_bench",
            "run",
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--precision",
            "4bit",
            "--dry-run",
        ],
        capture_output=True,
        check=False,
        text=True,
        env=env,
        timeout=600,
    )

    assert result.returncode == 0, result.stderr
    assert "results/Qwen/Qwen2.5-0.5B/4bit" in result.stdout
    assert "leaderboard_math_hard" in result.stdout


def record_a_fingerprint(results_root, *, model_args=None):
    """Put a run.json where the CLI's next invocation will look for it."""
    plan = build_plan("Qwen/Qwen2.5-0.5B", "4bit", results_root=results_root, model_args=model_args)
    write_fingerprint(plan, plan.results_dir)
    return plan


def test_a_directory_that_recorded_another_run_is_refused_before_evaluating(tmp_path, capsys):
    plan = record_a_fingerprint(tmp_path, model_args={"dtype": "bfloat16"})

    exit_code = main(
        [
            "run",
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--precision",
            "4bit",
            "--results-root",
            str(tmp_path),
            "--model-args",
            "dtype=float16",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code != 0
    assert "model_args.dtype: bfloat16 -> float16" in captured.err
    assert "--force" in captured.err
    assert not list(plan.results_dir.glob("*.log")), "no unit may be evaluated before a refusal"


def test_the_cli_forces_the_run_only_when_asked(tmp_path, monkeypatch):
    seen = []

    def fake_run(plan, **kwargs):
        seen.append(kwargs)
        return RunOutcome(completed=(), failure=None)

    monkeypatch.setattr("mobile_llm_bench.cli.run_benchmark", fake_run)
    base = [
        "run",
        "--model",
        "Qwen/Qwen2.5-0.5B",
        "--precision",
        "4bit",
        "--results-root",
        str(tmp_path),
    ]

    assert main(base) == 0
    assert main([*base, "--force"]) == 0

    assert [kwargs.get("force") for kwargs in seen] == [False, True]


def test_verbose_shows_what_children_say_and_only_when_asked(tmp_path, capsys, monkeypatch):
    seen = []

    def fake_run(plan, **kwargs):
        seen.append(kwargs.get("echo"))
        return RunOutcome(completed=(), failure=None)

    monkeypatch.setattr("mobile_llm_bench.cli.run_benchmark", fake_run)
    base = [
        "run",
        "--model",
        "Qwen/Qwen2.5-0.5B",
        "--precision",
        "4bit",
        "--results-root",
        str(tmp_path),
    ]

    assert main(base) == 0
    assert seen == [None], "a plain run says nothing but its own report"

    assert main([*base, "-v"]) == 0
    echo = seen[1]
    assert echo is not None
    started = capsys.readouterr()
    # Watching says nothing until a child speaks, which a run that has nothing to do never does.
    assert "verbose: echoing what each child says, on stderr" in started.out
    echo("\r 50%|#####     | 1/3\n")
    err = capsys.readouterr().err

    assert " 50%|#####     | 1/3" in err
    assert "\r" not in err, "a console that cannot redraw gets lines, not carriage returns"


def test_the_aggregate_command_shows_what_its_child_says_only_when_asked(
    tmp_path, capsys, monkeypatch
):
    seen = []

    def fake_aggregate(plan, **kwargs):
        seen.append(kwargs.get("echo"))
        return AggregateOutcome(
            files=aggregate_files(plan.results_dir, "leaderboard"), failure=None
        )

    monkeypatch.setattr("mobile_llm_bench.cli.run_aggregate", fake_aggregate)
    base = [
        "aggregate",
        "--model",
        "Qwen/Qwen2.5-0.5B",
        "--precision",
        "4bit",
        "--results-root",
        str(tmp_path),
    ]

    assert main(base) == 0
    assert main([*base, "--verbose"]) == 0

    assert seen[0] is None
    assert seen[1] is not None


def test_an_interrupted_run_exits_130_and_says_where_what_it_got_is(tmp_path, capsys, monkeypatch):
    def interrupted(plan, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("mobile_llm_bench.cli.run_benchmark", interrupted)

    exit_code = main(
        [
            "run",
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--precision",
            "4bit",
            "--results-root",
            str(tmp_path),
        ]
    )
    err = capsys.readouterr().err

    assert exit_code == 130
    assert "keeps what was answered" in err


def test_a_run_with_nothing_left_to_evaluate_succeeds(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(
        "mobile_llm_bench.cli.run_benchmark",
        lambda plan, **kwargs: RunOutcome(completed=(), failure=None, skipped=plan.units),
    )

    exit_code = main(
        [
            "run",
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--precision",
            "4bit",
            "--results-root",
            str(tmp_path),
        ]
    )
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "nothing to evaluate" in out
    assert "6" in out


def test_dry_run_names_the_aggregate_step_the_run_ends_with(capsys):
    exit_code, out, _ = dry_run(capsys, "--dry-run")

    assert exit_code == 0
    assert "aggregate:" in out
    assert "leaderboard" in out.split("aggregate:")[1]


def test_dry_run_of_a_narrowed_run_names_no_aggregate_step(capsys):
    _, out, _ = dry_run(capsys, "--dry-run", "--tasks", "leaderboard_bbh")

    assert "aggregate:" in out
    assert "none" in out.split("aggregate:")[1]


def test_a_run_reports_where_the_group_scores_landed(tmp_path, capsys, monkeypatch):
    results = tmp_path / "Qwen/Qwen2.5-0.5B/4bit"

    def fake_run(plan, **kwargs):
        return RunOutcome(
            completed=plan.units,
            failure=None,
            aggregate=AggregateOutcome(
                files=aggregate_files(plan.results_dir, "leaderboard"), failure=None
            ),
        )

    monkeypatch.setattr("mobile_llm_bench.cli.run_benchmark", fake_run)

    exit_code = main(
        [
            "run",
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--precision",
            "4bit",
            "--results-root",
            str(tmp_path),
        ]
    )
    out = capsys.readouterr().out

    assert exit_code == 0
    assert f"group scores in {results / 'leaderboard.json'}" in out


def test_an_aggregate_step_that_dies_fails_the_run(tmp_path, capsys, monkeypatch):
    def fake_run(plan, **kwargs):
        return RunOutcome(
            completed=plan.units,
            failure=AggregateFailure(
                taskgroup="leaderboard",
                log=plan.results_dir / "leaderboard.log",
                exit_code=137,
                command=["python", "-m", "mobile_llm_bench.aggregate"],
            ),
        )

    monkeypatch.setattr("mobile_llm_bench.cli.run_benchmark", fake_run)

    exit_code = main(
        [
            "run",
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--precision",
            "4bit",
            "--results-root",
            str(tmp_path),
        ]
    )
    err = capsys.readouterr().err

    assert exit_code != 0
    assert "the aggregate step for leaderboard failed with exit code 137" in err
    assert "mobile_llm_bench.aggregate" in err, "the failure has to be re-runnable by hand"


def test_the_aggregate_command_writes_the_group_scores_for_a_run(tmp_path, capsys, monkeypatch):
    written = []

    def fake_aggregate(plan, **kwargs):
        files = aggregate_files(plan.results_dir, plan.taskgroup)
        written.append(files.results)
        return AggregateOutcome(files=files, failure=None)

    monkeypatch.setattr("mobile_llm_bench.cli.run_aggregate", fake_aggregate)

    exit_code = main(
        [
            "aggregate",
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--precision",
            "4bit",
            "--results-root",
            str(tmp_path),
        ]
    )
    out = capsys.readouterr().out

    assert exit_code == 0
    assert written == [tmp_path / "Qwen/Qwen2.5-0.5B/4bit/leaderboard.json"]
    assert f"group scores in {written[0]}" in out


def test_the_aggregate_command_refuses_a_directory_that_recorded_another_run(tmp_path, capsys):
    plan = record_a_fingerprint(tmp_path, model_args={"dtype": "bfloat16"})

    exit_code = main(
        [
            "aggregate",
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--precision",
            "4bit",
            "--results-root",
            str(tmp_path),
            "--model-args",
            "dtype=float16",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code != 0
    assert "model_args.dtype: bfloat16 -> float16" in captured.err
    assert not (plan.results_dir / "leaderboard.json").exists()
    assert not (plan.results_dir / "leaderboard.log").exists()


def test_the_aggregate_command_refuses_a_directory_a_narrowed_run_filled(tmp_path, capsys):
    plan = build_plan(
        "Qwen/Qwen2.5-0.5B", "4bit", results_root=tmp_path, tasks=("leaderboard_bbh",)
    )
    write_fingerprint(plan, plan.results_dir)

    exit_code = main(
        [
            "aggregate",
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--precision",
            "4bit",
            "--results-root",
            str(tmp_path),
        ]
    )
    err = capsys.readouterr().err

    assert exit_code != 0
    assert "does not hold the whole leaderboard taskgroup" in err
    assert "leaderboard_bbh" in err
    assert not (plan.results_dir / "leaderboard.json").exists()
    assert not (plan.results_dir / "leaderboard.log").exists()


def test_the_aggregate_command_fails_loudly_when_the_group_cannot_be_scored(tmp_path, capsys):
    """A real child, which cannot load this model: no scores, and a command to run it by hand."""
    model, root = str(tmp_path / "no-such-model"), tmp_path / "results"
    plan = build_plan(model, "4bit", results_root=root)
    write_fingerprint(plan, plan.results_dir)

    exit_code = main(
        [
            "aggregate",
            "--model",
            model,
            "--precision",
            "4bit",
            "--results-root",
            str(root),
        ]
    )
    err = capsys.readouterr().err

    assert exit_code != 0
    assert "the aggregate step for leaderboard" in err
    assert "mobile_llm_bench.aggregate" in err
    [log] = list(root.rglob("leaderboard.log"))
    assert log.read_text(), "the child's output has to be kept somewhere"
    assert not list(root.rglob("leaderboard.json"))
