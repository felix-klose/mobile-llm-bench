import json
import signal
import sqlite3
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from fakes import fake_aggregate_results, fake_results

from mobile_llm_bench import unit
from mobile_llm_bench.plan import LEADERBOARD_GROUP, build_plan, harness_identity
from mobile_llm_bench.run import (
    FingerprintMismatch,
    IncompleteTaskgroup,
    build_aggregate_command,
    build_child_command,
    cache_prefix,
    run_aggregate,
    run_benchmark,
    unit_files,
    write_aggregate_results,
    write_fingerprint,
    write_unit_results,
)


def test_a_finished_unit_leaves_its_scores_in_the_results_directory(tmp_path):
    files = write_unit_results(fake_results(), tmp_path, "leaderboard_bbh")

    assert files.results == tmp_path / "leaderboard_bbh.json"
    scores = json.loads(files.results.read_text())
    assert scores["results"]["leaderboard_bbh"]["acc,none"] == 0.5
    # Numpy scalars reach us from the harness; they have to land as JSON numbers, not strings.
    assert scores["results"]["leaderboard_bbh"]["acc_stderr,none"] == 0.25
    assert "samples" not in scores


def test_a_finished_unit_leaves_one_line_of_per_sample_scores(tmp_path):
    files = write_unit_results(fake_results(), tmp_path, "leaderboard_bbh")

    assert files.samples == tmp_path / "leaderboard_bbh.samples.jsonl"
    lines = [json.loads(line) for line in files.samples.read_text().splitlines()]
    assert len(lines) == 1
    assert lines[0]["task"] == "leaderboard_bbh"
    assert lines[0]["doc_id"] == 0
    assert lines[0]["acc"] == 1.0


def test_a_unit_of_several_tasks_names_the_task_of_each_sample(tmp_path):
    results = fake_results("bbh_causal_judgement", "bbh_date_understanding")

    files = write_unit_results(results, tmp_path, "leaderboard_bbh")

    lines = [json.loads(line) for line in files.samples.read_text().splitlines()]
    assert [line["task"] for line in lines] == ["bbh_causal_judgement", "bbh_date_understanding"]
    assert set(json.loads(files.results.read_text())["results"]) == {
        "bbh_causal_judgement",
        "bbh_date_understanding",
    }


def test_a_unit_without_its_per_sample_scores_does_not_look_finished(tmp_path):
    # Anything that stops the second file from being written has to leave no result behind, or a
    # later invocation would skip a unit whose per-sample scores were never dumped.
    (tmp_path / "leaderboard_bbh.samples.jsonl").mkdir()

    with pytest.raises(OSError):
        write_unit_results(fake_results(), tmp_path, "leaderboard_bbh")

    assert not (tmp_path / "leaderboard_bbh.json").exists()


def test_the_aggregate_file_carries_the_group_scores_the_harness_reported(tmp_path):
    files = write_aggregate_results(fake_aggregate_results(), tmp_path, "leaderboard")

    assert files.results == tmp_path / "leaderboard.json"
    scores = json.loads(files.results.read_text())
    # The weighted mean and pooled stderr the harness pooled across the group's members, not a
    # number this project worked out for itself.
    assert scores["groups"]["leaderboard"]["acc,none"] == 0.7314
    assert scores["groups"]["leaderboard"]["acc_stderr,none"] == 0.0042
    assert scores["results"]["leaderboard_bbh"]["acc,none"] == 0.5
    assert scores["group_subtasks"]["leaderboard"] == ["leaderboard_bbh", "leaderboard_gpqa"]
    assert "samples" not in scores, "the aggregate pass has no per-sample scores to keep"


def test_the_aggregate_file_is_never_one_of_the_units_results_files(tmp_path):
    plan = a_plan(tmp_path)

    files = write_aggregate_results(fake_aggregate_results(), plan.results_dir, plan.taskgroup)

    unit_results = {unit_files(plan.results_dir, name).results for name in plan.units}
    unit_logs = {unit_files(plan.results_dir, name).log for name in plan.units}
    assert files.results not in unit_results
    assert files.log not in unit_logs
    assert not (plan.results_dir / "leaderboard.samples.jsonl").exists()


def test_running_the_aggregate_step_again_replaces_its_file(tmp_path):
    written = write_aggregate_results(fake_aggregate_results(), tmp_path, "leaderboard")
    # An earlier aggregate, with a number this pass no longer reports.
    written.results.write_text('{"groups": {"leaderboard": {"acc,none": 0.1}}}', encoding="utf-8")

    write_aggregate_results(fake_aggregate_results(), tmp_path, "leaderboard")

    scores = json.loads(written.results.read_text())
    assert scores["groups"]["leaderboard"]["acc,none"] == 0.7314
    assert 0.1 not in scores["groups"]["leaderboard"].values()


def a_plan(
    results_root,
    *,
    units=("leaderboard_bbh", "leaderboard_gpqa"),
    model_args=None,
    precision="4bit",
    tasks=None,
):
    """A plan for a stub taskgroup, so no dataset is ever loaded by these tests."""
    index = {
        LEADERBOARD_GROUP: SimpleNamespace(cfg={"group": LEADERBOARD_GROUP, "task": list(units)})
    }
    return build_plan(
        "Qwen/Qwen2.5-0.5B",
        precision,
        tasks=tasks,
        results_root=results_root,
        model_args=model_args,
        task_manager=SimpleNamespace(task_index=index),
    )


def test_a_run_records_its_fingerprint_beside_the_cache(tmp_path):
    plan = a_plan(tmp_path, model_args={"dtype": "bfloat16"})

    recorded = write_fingerprint(plan, plan.results_dir)

    assert recorded == plan.results_dir / "run.json"
    fingerprint = json.loads(recorded.read_text())
    assert fingerprint["model"] == "Qwen/Qwen2.5-0.5B"
    assert fingerprint["precision"] == "4bit"
    assert fingerprint["model_args"] == {
        "pretrained": "Qwen/Qwen2.5-0.5B",
        "load_in_4bit": "true",
        "dtype": "bfloat16",
    }
    assert fingerprint["harness"]["version"]
    assert fingerprint["harness"]["commit"] == harness_identity().commit


def test_the_child_command_names_the_unit_and_the_parents_model_args(tmp_path):
    plan = a_plan(tmp_path, model_args={"dtype": "bfloat16"})

    command = build_child_command(plan, "leaderboard_gpqa")

    assert command[:3] == [sys.executable, "-m", "mobile_llm_bench.unit"]
    assert command[command.index("--task") + 1] == "leaderboard_gpqa"
    assert json.loads(command[command.index("--model-args") + 1]) == {
        "pretrained": "Qwen/Qwen2.5-0.5B",
        "load_in_4bit": "true",
        "dtype": "bfloat16",
    }
    assert command[command.index("--results-dir") + 1] == str(plan.results_dir)


def test_a_units_child_command_rebuilds_that_units_files_on_its_own(monkeypatch, tmp_path):
    """The command is the whole recipe: no parent state, only the plan's own arguments."""
    plan = a_plan(tmp_path, units=("leaderboard_bbh",))
    command = build_child_command(plan, "leaderboard_bbh")
    monkeypatch.setattr("lm_eval.simple_evaluate", lambda **kwargs: fake_results(*kwargs["tasks"]))

    assert unit.main(command[3:]) == 0

    scores = json.loads((plan.results_dir / "leaderboard_bbh.json").read_text())
    assert scores["results"]["leaderboard_bbh"]["acc,none"] == 0.5
    assert (plan.results_dir / "leaderboard_bbh.samples.jsonl").exists()


@pytest.fixture(autouse=True)
def children_of(monkeypatch):
    """Which smaller units each unit is made of.

    A unit is retried as its children when it dies, and which children a group has is the harness's
    business: no test here may scan its task index, so each one declares the children it cares
    about.
    """
    parts = {}
    monkeypatch.setattr("mobile_llm_bench.run.unit_children", lambda unit: parts.get(unit, ()))
    return parts


STUB_CHILD = """\
import json, os, sys

args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
task, results = args["--task"], args["--results-dir"]
with open(os.environ["STUB_TRACE"], "a", encoding="utf-8") as trace:
    trace.write(f"start {task} {os.getpid()}\\n")
print(f"pretending to evaluate {task}")
if task in os.environ.get("STUB_FAIL", "").split(","):
    sys.stderr.write(f"{task} ran out of memory\\n")
    sys.exit(137)
if task not in os.environ.get("STUB_NO_RESULT", "").split(","):
    with open(os.path.join(results, task + ".json"), "w", encoding="utf-8") as written:
        json.dump({"results": {task: {"name": task}}}, written)
with open(os.environ["STUB_TRACE"], "a", encoding="utf-8") as trace:
    trace.write(f"end {task} {os.getpid()}\\n")
"""


@pytest.fixture
def stub_child(tmp_path, monkeypatch):
    """A stand-in for a unit's child process: records what ran, writes a result, can die on cue."""
    script = tmp_path / "stub_child.py"
    script.write_text(STUB_CHILD)
    trace = tmp_path / "trace.txt"
    monkeypatch.setenv("STUB_TRACE", str(trace))

    def build(plan, unit):
        return [
            sys.executable,
            str(script),
            "--task",
            unit,
            "--results-dir",
            str(plan.results_dir),
        ]

    return SimpleNamespace(build=build, trace=trace, script=script, dir=tmp_path)


def stub_events(stub_child):
    return [tuple(line.split()) for line in stub_child.trace.read_text().splitlines()]


def test_each_unit_is_evaluated_in_a_process_of_its_own(stub_child, tmp_path):
    plan = a_plan(tmp_path)

    outcome = run_benchmark(plan, child_command=stub_child.build)

    assert outcome.failure is None
    assert outcome.completed == plan.units
    events = stub_events(stub_child)
    assert [event[0] for event in events] == ["start", "end", "start", "end"]
    assert [event[1] for event in events] == [
        unit_name for unit_name in plan.units for _ in ("start", "end")
    ]
    # Each unit's process has exited before the next one starts.
    assert len({event[2] for event in events}) == len(plan.units)


def test_every_unit_leaves_a_log_of_what_its_child_said(stub_child, tmp_path):
    plan = a_plan(tmp_path)

    run_benchmark(plan, child_command=stub_child.build)

    for unit_name in plan.units:
        log = plan.results_dir / f"{unit_name}.log"
        assert f"pretending to evaluate {unit_name}" in log.read_text()


BAR_CHILD = """\
import json, os, sys

args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
task, results = args["--task"], args["--results-dir"]
if task in os.environ.get("STUB_FAIL", "").split(","):
    # A bar the process never got to close, which is what a dead unit leaves behind.
    sys.stderr.write("\\r 50%|#####     | 1/3")
    sys.exit(137)
# The harness redraws its progress bar with a carriage return per refresh, then closes the line.
for redraw in ("  0%|          | 0/3", " 33%|###       | 1/3", "100%|##########| 3/3"):
    sys.stderr.write("\\r" + redraw)
sys.stderr.write("\\n")
print(f"pretending to evaluate {task}")
with open(os.path.join(results, task + ".json"), "w", encoding="utf-8") as written:
    json.dump({"results": {task: {"name": task}}}, written)
"""


@pytest.fixture
def bar_child(tmp_path):
    """A child that draws a progress bar the way the harness does, and can die mid-bar."""
    script = tmp_path / "bar_child.py"
    script.write_text(BAR_CHILD)
    return lambda plan, unit: [
        sys.executable,
        str(script),
        "--task",
        unit,
        "--results-dir",
        str(plan.results_dir),
    ]


def test_a_progress_bar_reaches_the_log_only_where_it_ended_up(bar_child, tmp_path):
    plan = a_plan(tmp_path)

    run_benchmark(plan, child_command=bar_child)

    log = (plan.results_dir / "leaderboard_bbh.log").read_text()
    assert "\r" not in log, "a bar's redraws must not reach the log as carriage returns"
    assert "100%|##########| 3/3" in log.splitlines(), "the bar's last redraw is a line of its own"
    assert "33%|###" not in log, "the redraws before it are not worth a line each"
    assert "pretending to evaluate leaderboard_bbh" in log


def test_a_child_that_died_mid_bar_leaves_where_it_got_to(bar_child, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_FAIL", "leaderboard_bbh")
    plan = a_plan(tmp_path)

    outcome = run_benchmark(plan, child_command=bar_child)

    assert outcome.failure is not None
    # A process killed mid-bar never closed its line; what it drew last is all the log can show.
    assert " 50%|#####     | 1/3" in outcome.failure.log.read_text().splitlines()


WAITING_CHILD = """\
import os, sys, time

args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
sys.stderr.write("loading weights\\n")
sys.stderr.write("\\rbar 1/9")
sys.stderr.flush()
# Wait until the test has read the log, so nothing here depends on timing.
while not os.path.exists(os.environ["STUB_RELEASE"]):
    time.sleep(0.01)
sys.exit(137)
"""


def test_the_log_says_what_a_child_is_doing_while_it_is_still_running(tmp_path, monkeypatch):
    """A log read while the unit runs has to hold what the child has said so far, not nothing."""
    script = tmp_path / "waiting_child.py"
    script.write_text(WAITING_CHILD)
    release = tmp_path / "release"
    monkeypatch.setenv("STUB_RELEASE", str(release))
    plan = a_plan(tmp_path, units=("leaderboard_bbh",))
    log = unit_files(plan.results_dir, "leaderboard_bbh").log

    def command(plan, unit):
        return [
            sys.executable,
            str(script),
            "--task",
            unit,
            "--results-dir",
            str(plan.results_dir),
        ]

    runner = threading.Thread(target=run_benchmark, args=(plan,), kwargs={"child_command": command})
    runner.start()
    try:
        said = ""
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            said = log.read_text() if log.exists() else ""
            if "bar 1/9" in said:
                break
            time.sleep(0.02)
    finally:
        release.write_text("go", encoding="utf-8")
        runner.join(60)

    assert "loading weights" in said, "a message the child already wrote has to be in the log"
    assert "bar 1/9" in said, "so does the state of the bar it is in the middle of drawing"


HALF_LINE_CHILD = """\
import json, os, sys, time

args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
task, results = args["--task"], args["--results-dir"]
# The child's own text, with the line it started still unfinished when a bar begins drawing.
sys.stderr.write("half a line a person needs")
sys.stderr.flush()
for redraw in (" 33%|###      | 1/3", " 66%|######   | 2/3", "100%|##########| 3/3"):
    sys.stderr.write("\\r" + redraw)
    sys.stderr.flush()
sys.stderr.write("\\n")
with open(os.path.join(results, task + ".json"), "w", encoding="utf-8") as written:
    json.dump({"results": {task: {"name": task}}}, written)
"""


def test_a_line_the_child_had_not_finished_survives_a_bar(tmp_path):
    script = tmp_path / "half_line_child.py"
    script.write_text(HALF_LINE_CHILD)
    plan = a_plan(tmp_path, units=("leaderboard_bbh",))

    run_benchmark(
        plan,
        child_command=lambda plan, unit: [
            sys.executable,
            str(script),
            "--task",
            unit,
            "--results-dir",
            str(plan.results_dir),
        ],
    )

    lines = (plan.results_dir / "leaderboard_bbh.log").read_text().splitlines()
    assert "half a line a person needs" in lines, "a redraw must not take it with it"
    assert lines[-1] == "100%|##########| 3/3"


SPLIT_CHARACTER_CHILD = """\
import os, sys, time

args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
task, results = args["--task"], args["--results-dir"]
# One character written a byte at a time, so a read can end in the middle of it.
for byte in "\\u2588".encode():
    sys.stderr.buffer.write(bytes([byte]))
    sys.stderr.buffer.flush()
    time.sleep(0.02)
sys.stderr.write("\\ndone\\n")
sys.stderr.flush()
with open(os.path.join(results, task + ".json"), "w", encoding="utf-8") as written:
    written.write('{"results": {}}')
"""


def test_a_character_split_between_reads_survives_the_log(tmp_path):
    script = tmp_path / "split_character_child.py"
    script.write_text(SPLIT_CHARACTER_CHILD)
    plan = a_plan(tmp_path, units=("leaderboard_bbh",))

    run_benchmark(
        plan,
        child_command=lambda plan, unit: [
            sys.executable,
            str(script),
            "--task",
            unit,
            "--results-dir",
            str(plan.results_dir),
        ],
    )

    log = (plan.results_dir / "leaderboard_bbh.log").read_text()
    assert "\u2588\ndone" in log, "a character is not a read's business"
    assert "\ufffd" not in log, "no replacement characters may be invented at a chunk boundary"


INTERRUPTING_CHILD = """\
import os, signal, sys, time

args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
sys.stderr.write("started work\\n")
sys.stderr.flush()
# What Ctrl-C in the terminal does, mid-unit: the signal reaches the parent that spawned this child.
time.sleep(0.2)
os.kill(os.getppid(), signal.SIGINT)
time.sleep(60)
"""


def test_an_interrupted_run_keeps_what_the_child_had_said(tmp_path):
    script = tmp_path / "interrupting_child.py"
    script.write_text(INTERRUPTING_CHILD)
    plan = a_plan(tmp_path, units=("leaderboard_bbh",))
    log = unit_files(plan.results_dir, "leaderboard_bbh").log

    with pytest.raises(KeyboardInterrupt):
        run_benchmark(
            plan,
            child_command=lambda plan, unit: [
                sys.executable,
                str(script),
                "--task",
                unit,
                "--results-dir",
                str(plan.results_dir),
            ],
        )

    assert "started work" in log.read_text(), "the log is all an interrupted run leaves behind"


def test_watching_a_run_shows_what_a_child_says_as_it_says_it(bar_child, tmp_path):
    plan = a_plan(tmp_path)
    said = []

    run_benchmark(plan, child_command=bar_child, echo=said.append)

    stream = "".join(said)
    assert "\r" in stream, "the console gets a bar verbatim, so a terminal can redraw it in place"
    assert "100%|##########| 3/3" in stream
    assert "pretending to evaluate leaderboard_bbh" in stream


RETRY_CHILD = """\
import json, os, sys

args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
task, results = args["--task"], args["--results-dir"]
sys.stderr.write(f"saying hello from {task}\\n")
sys.stderr.flush()
if task == "leaderboard_bbh":
    sys.exit(137)
with open(os.path.join(results, task + ".json"), "w", encoding="utf-8") as written:
    json.dump({"results": {task: {"name": task}}}, written)
"""


def test_watching_a_run_follows_a_unit_retried_as_its_children(tmp_path, children_of):
    """A unit that dies is retried as its children, and each attempt is watched as it happens."""
    children_of["leaderboard_bbh"] = ("leaderboard_bbh_causal_judgement",)
    script = tmp_path / "retry_child.py"
    script.write_text(RETRY_CHILD)
    plan = a_plan(tmp_path, tasks=("leaderboard_bbh",))
    said = []

    outcome = run_benchmark(
        plan,
        child_command=lambda plan, unit: [
            sys.executable,
            str(script),
            "--task",
            unit,
            "--results-dir",
            str(plan.results_dir),
        ],
        echo=said.append,
    )

    assert outcome.failure is None
    stream = "".join(said)
    assert "saying hello from leaderboard_bbh\n" in stream
    assert "saying hello from leaderboard_bbh_causal_judgement\n" in stream


def test_a_failed_unit_fails_the_run_and_names_itself(stub_child, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_FAIL", "leaderboard_bbh")
    plan = a_plan(tmp_path)

    outcome = run_benchmark(plan, child_command=stub_child.build)

    assert outcome.failure is not None
    assert outcome.failure.unit == "leaderboard_bbh"
    assert outcome.failure.exit_code != 0
    assert "ran out of memory" in outcome.failure.log.read_text()
    # A unit that did not finish leaves no result, and the run does not go on pretending.
    assert not (plan.results_dir / "leaderboard_bbh.json").exists()
    assert outcome.completed == ()
    assert [event[1] for event in stub_events(stub_child)] == ["leaderboard_bbh"]


def test_the_fingerprint_records_the_units_the_directory_covers(tmp_path):
    plan = a_plan(tmp_path, tasks=("leaderboard_bbh",))

    record = json.loads(write_fingerprint(plan, plan.results_dir).read_text())

    assert record["units"] == ["leaderboard_bbh"]


def test_a_later_run_wider_than_the_recorded_one_is_not_refused(stub_child, tmp_path):
    # Extending a narrowed directory into the whole taskgroup is what an interrupted run does, so
    # the units a directory covers are recorded but not gated.
    run_benchmark(a_plan(tmp_path, tasks=("leaderboard_bbh",)), child_command=stub_child.build)
    plan = a_plan(tmp_path)

    outcome = run_benchmark(plan, child_command=stub_child.build)

    assert outcome.completed == ("leaderboard_gpqa",)
    assert outcome.skipped == ("leaderboard_bbh",)
    assert json.loads((plan.results_dir / "run.json").read_text())["units"] == list(plan.units)


def test_the_fingerprint_is_recorded_before_the_first_unit(stub_child, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_FAIL", "leaderboard_bbh")
    plan = a_plan(tmp_path)

    run_benchmark(plan, child_command=stub_child.build)

    assert json.loads((plan.results_dir / "run.json").read_text())["model"] == "Qwen/Qwen2.5-0.5B"


def test_a_child_that_leaves_no_result_fails_the_run(stub_child, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_NO_RESULT", "leaderboard_gpqa")
    plan = a_plan(tmp_path)

    outcome = run_benchmark(plan, child_command=stub_child.build)

    assert outcome.failure.unit == "leaderboard_gpqa"
    assert outcome.completed == ("leaderboard_bbh",)


def test_a_run_reports_each_unit_as_it_starts(stub_child, tmp_path):
    plan = a_plan(tmp_path)
    reported = []

    run_benchmark(plan, child_command=stub_child.build, report=reported.append)

    # Units are numbered progress lines; the closing aggregate pass reports itself as one.
    assert [line.split()[1] for line in reported if line.startswith("[")] == list(plan.units)
    assert reported[-1] == "aggregate step: leaderboard"


INTERRUPTED_CHILD = """\
import os, signal, sqlite3, sys

args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
results = args["--results-dir"]
with sqlite3.connect(os.path.join(results, "responses_rank0.db")) as db:
    db.execute("CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT)")
    db.execute("INSERT OR REPLACE INTO kv VALUES ('answered-request', 'a response')")
print("answered one request, then died")
sys.stdout.flush()
os.kill(os.getpid(), signal.SIGKILL)
"""

RESUMING_CHILD = """\
import json, os, sqlite3, sys

args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
task, results = args["--task"], args["--results-dir"]
with sqlite3.connect(os.path.join(results, "responses_rank0.db")) as db:
    answered = db.execute("SELECT value FROM kv WHERE key = 'answered-request'").fetchall()
if answered != [("a response",)]:
    print(f"the interrupted run's answer is gone: {answered}", file=sys.stderr)
    sys.exit(3)
with open(os.path.join(results, task + ".json"), "w", encoding="utf-8") as written:
    json.dump({"results": {task: {"name": task}}}, written)
"""


def a_child_command(script):
    def build(plan, unit):
        return [
            sys.executable,
            str(script),
            "--task",
            unit,
            "--results-dir",
            str(plan.results_dir),
        ]

    return build


def test_a_child_killed_part_way_through_leaves_a_cache_the_next_run_builds_on(tmp_path):
    interrupted = tmp_path / "interrupted_child.py"
    interrupted.write_text(INTERRUPTED_CHILD)
    resuming = tmp_path / "resuming_child.py"
    resuming.write_text(RESUMING_CHILD)
    plan = a_plan(tmp_path, units=("leaderboard_bbh",))

    first = run_benchmark(plan, child_command=a_child_command(interrupted))

    assert first.failure is not None
    assert first.failure.exit_code == -signal.SIGKILL
    assert "SIGKILL" in first.failure.describe()
    assert "answered one request, then died" in first.failure.log.read_text()
    cache = plan.results_dir / "responses_rank0.db"
    with sqlite3.connect(cache) as db:
        assert db.execute("SELECT value FROM kv WHERE key = 'answered-request'").fetchall() == [
            ("a response",)
        ]

    # A later invocation of the same run finds that answer where the dead child left it, and
    # finishes the unit; the cache lives in the run's own directory, nowhere else.
    second = run_benchmark(plan, child_command=a_child_command(resuming))

    assert second.failure is None
    assert second.completed == ("leaderboard_bbh",)


def test_re_invoking_a_finished_run_evaluates_nothing(stub_child, tmp_path):
    plan = a_plan(tmp_path)
    run_benchmark(plan, child_command=stub_child.build)
    stub_child.trace.unlink()

    outcome = run_benchmark(plan, child_command=stub_child.build)

    assert outcome.failure is None
    assert outcome.completed == ()
    assert outcome.skipped == plan.units
    assert not stub_child.trace.exists(), "no child process should have been started"


def test_re_invoking_a_partly_finished_run_evaluates_only_what_is_missing(
    stub_child, tmp_path, monkeypatch
):
    plan = a_plan(tmp_path)
    monkeypatch.setenv("STUB_FAIL", "leaderboard_gpqa")
    first = run_benchmark(plan, child_command=stub_child.build)
    assert first.completed == ("leaderboard_bbh",)
    monkeypatch.delenv("STUB_FAIL")
    stub_child.trace.unlink()

    second = run_benchmark(plan, child_command=stub_child.build)

    assert second.failure is None
    assert second.completed == ("leaderboard_gpqa",)
    assert second.skipped == ("leaderboard_bbh",)
    assert [event[1] for event in stub_events(stub_child)] == [
        "leaderboard_gpqa",
        "leaderboard_gpqa",
    ]


def test_forcing_a_rerun_evaluates_the_finished_units_again(stub_child, tmp_path):
    plan = a_plan(tmp_path)
    run_benchmark(plan, child_command=stub_child.build)
    stub_child.trace.unlink()

    outcome = run_benchmark(plan, child_command=stub_child.build, force=True)

    assert outcome.skipped == ()
    assert outcome.completed == plan.units
    assert stub_child.trace.exists(), "every unit has to be evaluated again"


def test_a_directory_holding_a_different_run_is_refused_before_any_inference(stub_child, tmp_path):
    plan = a_plan(tmp_path)
    run_benchmark(plan, child_command=stub_child.build)
    stub_child.trace.unlink()
    # The same directory, now asked for a different revision of the same model.
    reinterpreted = a_plan(tmp_path, model_args={"revision": "1a2b3c4"})

    with pytest.raises(FingerprintMismatch) as excinfo:
        run_benchmark(reinterpreted, child_command=stub_child.build)

    assert "revision" in excinfo.value.describe()
    assert "1a2b3c4" in excinfo.value.describe()
    assert not stub_child.trace.exists(), "nothing may be evaluated before the refusal"


def test_a_different_model_argument_is_named_in_the_refusal(stub_child, tmp_path):
    plan = a_plan(tmp_path, model_args={"dtype": "bfloat16"})
    run_benchmark(plan, child_command=stub_child.build)
    stub_child.trace.unlink()

    with pytest.raises(FingerprintMismatch) as excinfo:
        run_benchmark(
            a_plan(tmp_path, model_args={"dtype": "float16"}), child_command=stub_child.build
        )

    assert "model_args.dtype: bfloat16 -> float16" in excinfo.value.describe()
    recorded = json.loads((plan.results_dir / "run.json").read_text())
    assert recorded["model_args"]["dtype"] == "bfloat16", "a refusal must leave the record alone"


def test_a_fingerprint_recording_another_precision_label_is_refused(stub_child, tmp_path):
    plan = a_plan(tmp_path)
    # The record a directory would carry if an 8-bit run had written into it.
    write_fingerprint(a_plan(tmp_path / "elsewhere", precision="8bit"), plan.results_dir)

    with pytest.raises(FingerprintMismatch) as excinfo:
        run_benchmark(plan, child_command=stub_child.build)

    assert "precision label: 8bit -> 4bit" in excinfo.value.describe()


def test_forcing_past_a_mismatch_records_what_the_directory_now_holds(stub_child, tmp_path):
    recorded = a_plan(tmp_path, model_args={"revision": "1a2b3c4"})
    run_benchmark(recorded, child_command=stub_child.build)
    current = a_plan(tmp_path)

    run_benchmark(current, child_command=stub_child.build, force=True)

    record = json.loads((current.results_dir / "run.json").read_text())
    assert record["revision"] is None
    # The directory now belongs to the current configuration, so a further invocation is free.
    assert run_benchmark(current, child_command=stub_child.build).skipped == current.units


def test_two_precision_labels_never_share_a_results_directory_or_a_cache(stub_child, tmp_path):
    four_bit, eight_bit = a_plan(tmp_path), a_plan(tmp_path, precision="8bit")

    run_benchmark(four_bit, child_command=stub_child.build)
    outcome = run_benchmark(eight_bit, child_command=stub_child.build)

    assert not four_bit.results_dir.is_relative_to(eight_bit.results_dir)
    assert outcome.skipped == (), "the 4-bit units are not done for the 8-bit run"
    assert cache_prefix(four_bit.results_dir) != cache_prefix(eight_bit.results_dir)
    for plan in (four_bit, eight_bit):
        record = json.loads((plan.results_dir / "run.json").read_text())
        assert record["precision"] == plan.precision


def test_a_record_that_cannot_be_read_is_refused_and_force_replaces_it(stub_child, tmp_path):
    plan = a_plan(tmp_path)
    plan.results_dir.mkdir(parents=True)
    (plan.results_dir / "run.json").write_text("{ half a record", encoding="utf-8")

    with pytest.raises(FingerprintMismatch) as excinfo:
        run_benchmark(plan, child_command=stub_child.build)
    assert "run.json" in excinfo.value.describe()

    outcome = run_benchmark(plan, child_command=stub_child.build, force=True)

    assert outcome.completed == plan.units
    assert json.loads((plan.results_dir / "run.json").read_text())["model"] == "Qwen/Qwen2.5-0.5B"


def test_a_forced_run_that_dies_leaves_the_old_record_in_place(stub_child, tmp_path, monkeypatch):
    recorded = a_plan(tmp_path, model_args={"dtype": "bfloat16"})
    run_benchmark(recorded, child_command=stub_child.build)
    current = a_plan(tmp_path, model_args={"dtype": "float16"})
    monkeypatch.setenv("STUB_FAIL", "leaderboard_gpqa")

    outcome = run_benchmark(current, child_command=stub_child.build, force=True)

    assert outcome.failure is not None
    # Only some of the units were replaced, so the newer configuration may not claim the directory:
    # the next invocation has to be refused rather than skip the untouched units.
    record = json.loads((current.results_dir / "run.json").read_text())
    assert record["model_args"]["dtype"] == "bfloat16"
    with pytest.raises(FingerprintMismatch):
        run_benchmark(current, child_command=stub_child.build)


def test_a_unit_that_dies_is_retried_as_the_units_it_is_made_of(
    stub_child, children_of, tmp_path, monkeypatch
):
    children_of["leaderboard_bbh"] = ("leaderboard_bbh_a", "leaderboard_bbh_b")
    monkeypatch.setenv("STUB_FAIL", "leaderboard_bbh")
    plan = a_plan(tmp_path)

    outcome = run_benchmark(plan, child_command=stub_child.build)

    assert outcome.failure is None
    # The unit itself was never scored, and the run went on after it.
    assert not (plan.results_dir / "leaderboard_bbh.json").exists()
    assert outcome.completed == ("leaderboard_bbh_a", "leaderboard_bbh_b", "leaderboard_gpqa")
    assert [event[1] for event in stub_events(stub_child)] == [
        "leaderboard_bbh",
        "leaderboard_bbh_a",
        "leaderboard_bbh_a",
        "leaderboard_bbh_b",
        "leaderboard_bbh_b",
        "leaderboard_gpqa",
        "leaderboard_gpqa",
    ]
    process_of = {event[1]: event[2] for event in stub_events(stub_child)}
    assert len(set(process_of.values())) == len(process_of), "every unit gets a process of its own"


def test_a_child_that_dies_in_turn_is_retried_as_its_own_children(
    stub_child, children_of, tmp_path, monkeypatch
):
    children_of["leaderboard_bbh"] = ("leaderboard_bbh_a", "leaderboard_bbh_b")
    children_of["leaderboard_bbh_a"] = ("leaderboard_bbh_a_one", "leaderboard_bbh_a_two")
    monkeypatch.setenv("STUB_FAIL", "leaderboard_bbh,leaderboard_bbh_a")
    plan = a_plan(tmp_path)

    outcome = run_benchmark(plan, child_command=stub_child.build)

    assert outcome.failure is None
    assert outcome.completed == (
        "leaderboard_bbh_a_one",
        "leaderboard_bbh_a_two",
        "leaderboard_bbh_b",
        "leaderboard_gpqa",
    )
    for split in ("leaderboard_bbh", "leaderboard_bbh_a"):
        assert not (plan.results_dir / f"{split}.json").exists()


def test_a_unit_that_fails_as_a_task_fails_the_run_and_names_itself(
    stub_child, children_of, tmp_path, monkeypatch
):
    children_of["leaderboard_bbh"] = ("leaderboard_bbh_a", "leaderboard_bbh_b")
    monkeypatch.setenv("STUB_FAIL", "leaderboard_bbh,leaderboard_bbh_a")
    plan = a_plan(tmp_path)

    outcome = run_benchmark(plan, child_command=stub_child.build)

    assert outcome.failure is not None
    assert outcome.failure.unit == "leaderboard_bbh_a"
    assert outcome.failure.exit_code == 137
    assert "ran out of memory" in outcome.failure.log.read_text()
    # A task has nothing smaller to retry, so the run stops rather than invent a score.
    assert outcome.completed == ()
    assert not (plan.results_dir / "leaderboard_bbh_b.json").exists()
    assert not (plan.results_dir / "leaderboard_gpqa.json").exists()


def test_a_child_that_already_finished_is_not_evaluated_again(
    stub_child, children_of, tmp_path, monkeypatch
):
    children_of["leaderboard_bbh"] = ("leaderboard_bbh_a", "leaderboard_bbh_b")
    monkeypatch.setenv("STUB_FAIL", "leaderboard_bbh")
    plan = a_plan(tmp_path)
    # An earlier attempt got one child through before its sibling died.
    plan.results_dir.mkdir(parents=True)
    (plan.results_dir / "leaderboard_bbh_a.json").write_text('{"results": {}}', encoding="utf-8")

    outcome = run_benchmark(plan, child_command=stub_child.build)

    assert outcome.failure is None
    assert outcome.skipped == ("leaderboard_bbh_a",)
    assert outcome.completed == ("leaderboard_bbh_b", "leaderboard_gpqa")
    assert [event[1] for event in stub_events(stub_child)] == [
        "leaderboard_bbh",
        "leaderboard_bbh_b",
        "leaderboard_bbh_b",
        "leaderboard_gpqa",
        "leaderboard_gpqa",
    ]


def test_a_unit_that_fails_loses_the_result_an_earlier_attempt_left(
    stub_child, children_of, tmp_path, monkeypatch
):
    children_of["leaderboard_bbh"] = ("leaderboard_bbh_a", "leaderboard_bbh_b")
    monkeypatch.setenv("STUB_FAIL", "leaderboard_bbh,leaderboard_bbh_a")
    plan = a_plan(tmp_path)
    plan.results_dir.mkdir(parents=True)
    # What a forced rerun finds already in the directory: scores no process of this attempt wrote.
    for unit_name in ("leaderboard_bbh", "leaderboard_bbh_a"):
        (plan.results_dir / f"{unit_name}.json").write_text('{"results": {}}', encoding="utf-8")
        (plan.results_dir / f"{unit_name}.samples.jsonl").write_text("", encoding="utf-8")

    outcome = run_benchmark(plan, child_command=stub_child.build, force=True)

    assert outcome.failure is not None
    assert outcome.failure.unit == "leaderboard_bbh_a"
    for unit_name in ("leaderboard_bbh", "leaderboard_bbh_a"):
        assert not (plan.results_dir / f"{unit_name}.json").exists()
        assert not (plan.results_dir / f"{unit_name}.samples.jsonl").exists()


AGGREGATE_STUB = """\
import json, os, sys

args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
taskgroup, results = args["--taskgroup"], args["--results-dir"]
trace = os.environ.get("STUB_AGGREGATE_TRACE")
if trace:
    with open(trace, "a", encoding="utf-8") as written:
        written.write(f"start {taskgroup} {os.getpid()}\\n")
print(f"scoring {taskgroup} again")
if os.environ.get("STUB_AGGREGATE_FAIL"):
    sys.stderr.write(f"{taskgroup} ran out of memory\\n")
    sys.exit(137)
with open(os.path.join(results, taskgroup + ".json"), "w", encoding="utf-8") as written:
    json.dump({"results": {}, "groups": {taskgroup: {"acc,none": 0.5}}}, written)
"""


def _stub_aggregate_command(script, plan, taskgroup):
    return [
        sys.executable,
        str(script),
        "--taskgroup",
        taskgroup,
        "--model-args",
        json.dumps(dict(plan.model_args), sort_keys=True),
        "--results-dir",
        str(plan.results_dir),
    ]


@pytest.fixture(autouse=True)
def aggregate_step(tmp_path, monkeypatch):
    """Stand in for the aggregate step's child, so no test pays for a weight load."""
    script = tmp_path / "stub_aggregate.py"
    script.write_text(AGGREGATE_STUB)
    monkeypatch.setattr(
        "mobile_llm_bench.run.build_aggregate_command",
        lambda plan, taskgroup: _stub_aggregate_command(script, plan, taskgroup),
    )
    return script


@pytest.fixture
def aggregate_child(aggregate_step, tmp_path, monkeypatch):
    """The same stand-in, recording the processes it was started in."""
    trace = tmp_path / "aggregate_trace.txt"
    monkeypatch.setenv("STUB_AGGREGATE_TRACE", str(trace))
    return SimpleNamespace(
        build=lambda plan, taskgroup: _stub_aggregate_command(aggregate_step, plan, taskgroup),
        trace=trace,
        script=aggregate_step,
    )


def a_recorded(plan):
    """A plan whose directory already holds the record a run leaves for it.

    That is what the aggregate step finds: it reports on a directory a run filled, and refuses one
    that nothing describes.
    """
    write_fingerprint(plan, plan.results_dir)
    return plan


def aggregate_events(aggregate_child):
    return [tuple(line.split()) for line in aggregate_child.trace.read_text().splitlines()]


def test_the_aggregate_command_names_the_group_and_the_parents_model_args(tmp_path):
    plan = a_plan(tmp_path, model_args={"dtype": "bfloat16"})

    command = build_aggregate_command(plan, LEADERBOARD_GROUP)

    assert command[:3] == [sys.executable, "-m", "mobile_llm_bench.aggregate"]
    assert command[command.index("--taskgroup") + 1] == LEADERBOARD_GROUP
    assert json.loads(command[command.index("--model-args") + 1]) == {
        "pretrained": "Qwen/Qwen2.5-0.5B",
        "load_in_4bit": "true",
        "dtype": "bfloat16",
    }
    assert command[command.index("--results-dir") + 1] == str(plan.results_dir)


def test_watching_the_aggregate_step_shows_what_its_child_said(aggregate_child, tmp_path):
    said = []

    run_aggregate(
        a_recorded(a_plan(tmp_path)), aggregate_command=aggregate_child.build, echo=said.append
    )

    assert "scoring leaderboard again" in "".join(said)


def test_the_aggregate_step_scores_the_group_in_a_process_of_its_own(aggregate_child, tmp_path):
    plan = a_plan(tmp_path)

    outcome = run_aggregate(a_recorded(plan), aggregate_command=aggregate_child.build)

    assert outcome.failure is None
    assert outcome.files.results == plan.results_dir / "leaderboard.json"
    assert "scoring leaderboard again" in outcome.files.log.read_text()
    assert json.loads(outcome.files.results.read_text())["groups"][LEADERBOARD_GROUP]
    assert [event[1] for event in aggregate_events(aggregate_child)] == [LEADERBOARD_GROUP]


def test_the_aggregate_step_names_itself_when_its_child_dies(
    aggregate_child, tmp_path, monkeypatch
):
    monkeypatch.setenv("STUB_AGGREGATE_FAIL", "1")
    plan = a_plan(tmp_path)

    outcome = run_aggregate(a_recorded(plan), aggregate_command=aggregate_child.build)

    assert outcome.failure.exit_code == 137
    assert (
        "the aggregate step for leaderboard failed with exit code 137"
        in outcome.failure.describe()
    )
    assert str(outcome.failure.log) in outcome.failure.describe()
    assert "ran out of memory" in outcome.failure.log.read_text()
    assert not outcome.files.results.exists()


def test_the_aggregate_step_keeps_the_earlier_pass_behind_when_its_child_dies(
    aggregate_child, tmp_path, monkeypatch
):
    monkeypatch.setenv("STUB_AGGREGATE_FAIL", "1")
    plan = a_plan(tmp_path)
    earlier = write_aggregate_results(fake_aggregate_results(), plan.results_dir, plan.taskgroup)

    outcome = run_aggregate(a_recorded(plan), aggregate_command=aggregate_child.build)

    assert outcome.failure is not None
    assert earlier.results.exists(), "a dead re-run must not take the last good scores with it"


def test_the_aggregate_step_fails_when_its_child_leaves_no_scores(aggregate_child, tmp_path):
    plan = a_recorded(a_plan(tmp_path))

    outcome = run_aggregate(
        plan, aggregate_command=lambda plan, taskgroup: [sys.executable, "-c", "pass"]
    )

    assert outcome.failure.exit_code is None
    assert outcome.failure.describe() == (
        f"the aggregate step for leaderboard left no result; its output is in {outcome.files.log}"
    )


def test_the_aggregate_step_refuses_a_directory_that_recorded_another_run(
    aggregate_child, tmp_path
):
    recorded = a_plan(tmp_path, model_args={"revision": "1a2b3c4"})
    write_fingerprint(recorded, recorded.results_dir)

    with pytest.raises(FingerprintMismatch) as excinfo:
        run_aggregate(a_plan(tmp_path), aggregate_command=aggregate_child.build)

    assert "revision" in excinfo.value.describe()
    assert not aggregate_child.trace.exists(), "nothing may be scored before the refusal"


def test_the_aggregate_step_refuses_a_directory_a_narrowed_run_filled(aggregate_child, tmp_path):
    # The directory holds one unit of the taskgroup: scoring the group as a whole would generate
    # the other five units' responses instead of reading answers.
    a_recorded(a_plan(tmp_path, tasks=("leaderboard_bbh",)))

    with pytest.raises(IncompleteTaskgroup) as excinfo:
        run_aggregate(a_plan(tmp_path), aggregate_command=aggregate_child.build)

    assert "does not hold the whole leaderboard taskgroup" in excinfo.value.describe()
    assert "leaderboard_bbh" in excinfo.value.describe()
    assert not aggregate_child.trace.exists(), "nothing may be scored before the refusal"


def test_the_aggregate_step_refuses_a_directory_no_run_has_filled(aggregate_child, tmp_path):
    with pytest.raises(IncompleteTaskgroup) as excinfo:
        run_aggregate(a_plan(tmp_path), aggregate_command=aggregate_child.build)

    assert "no run has recorded what filled it" in excinfo.value.describe()
    assert not aggregate_child.trace.exists()


def test_the_aggregate_step_refuses_a_plan_narrowed_to_some_units(aggregate_child, tmp_path):
    plan = a_plan(tmp_path, tasks=("leaderboard_bbh",))

    with pytest.raises(ValueError, match="--tasks"):
        run_aggregate(a_recorded(plan), aggregate_command=aggregate_child.build)

    assert not aggregate_child.trace.exists()


def test_a_finished_run_ends_with_the_aggregate_step(aggregate_child, stub_child, tmp_path):
    plan = a_plan(tmp_path)

    outcome = run_benchmark(
        plan, child_command=stub_child.build, aggregate_command=aggregate_child.build
    )

    assert outcome.failure is None
    assert outcome.completed == plan.units
    assert outcome.aggregate.files.results == plan.results_dir / "leaderboard.json"
    assert outcome.aggregate.failure is None
    assert aggregate_child.trace.exists()


def test_a_run_whose_units_are_all_done_still_reports_the_group_scores(
    aggregate_child, stub_child, tmp_path
):
    plan = a_plan(tmp_path)
    run_benchmark(plan, child_command=stub_child.build, aggregate_command=aggregate_child.build)
    stub_child.trace.unlink()
    aggregate_child.trace.unlink()

    outcome = run_benchmark(
        plan, child_command=stub_child.build, aggregate_command=aggregate_child.build
    )

    assert outcome.skipped == plan.units
    assert not stub_child.trace.exists(), "no unit may be evaluated a second time"
    # The aggregate pass runs anyway, replacing its own file rather than reading it back.
    assert [event[1] for event in aggregate_events(aggregate_child)] == [LEADERBOARD_GROUP]
    assert outcome.aggregate.files.results.exists()


def test_a_run_that_stopped_at_a_unit_never_reaches_the_aggregate_step(
    aggregate_child, stub_child, tmp_path, monkeypatch
):
    monkeypatch.setenv("STUB_FAIL", "leaderboard_gpqa")
    plan = a_plan(tmp_path)

    outcome = run_benchmark(
        plan, child_command=stub_child.build, aggregate_command=aggregate_child.build
    )

    assert outcome.failure.unit == "leaderboard_gpqa"
    assert outcome.aggregate is None
    assert not aggregate_child.trace.exists()
    assert not (plan.results_dir / "leaderboard.json").exists()


def test_a_narrowed_run_has_no_aggregate_step(aggregate_child, stub_child, tmp_path):
    plan = a_plan(tmp_path, tasks=("leaderboard_bbh",))

    outcome = run_benchmark(
        plan, child_command=stub_child.build, aggregate_command=aggregate_child.build
    )

    assert outcome.completed == ("leaderboard_bbh",)
    assert outcome.aggregate is None
    assert not aggregate_child.trace.exists()


def test_an_aggregate_step_that_dies_fails_the_run_after_every_unit_finished(
    aggregate_child, stub_child, tmp_path, monkeypatch
):
    monkeypatch.setenv("STUB_AGGREGATE_FAIL", "1")
    plan = a_plan(tmp_path)

    outcome = run_benchmark(
        plan, child_command=stub_child.build, aggregate_command=aggregate_child.build
    )

    assert outcome.completed == plan.units
    assert "ran out of memory" in outcome.failure.log.read_text()
    assert not (plan.results_dir / "leaderboard.json").exists()
