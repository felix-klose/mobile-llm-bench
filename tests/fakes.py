"""Fakes for what the evaluation harness hands back, so no test needs a device or a dataset."""

import numpy as np


def fake_results(*tasks):
    """What `simple_evaluate` returns for one unit: metric scores and per-sample scores."""
    tasks = tasks or ("leaderboard_bbh",)
    return {
        "results": {
            task: {
                "name": task,
                "alias": task,
                "sample_len": 1,
                "acc,none": 0.5,
                "acc_stderr,none": np.float64(0.25),
            }
            for task in tasks
        },
        "groups": {},
        "configs": {task: {"task": task, "num_fewshot": 3} for task in tasks},
        "n-shot": {task: 3 for task in tasks},
        "samples": {
            task: [
                {
                    "doc_id": 0,
                    "target": "A",
                    "arguments": [("context", " A")],
                    "resps": [["A"]],
                    "filtered_resps": ["A"],
                    "acc": np.float64(1.0),
                }
            ]
            for task in tasks
        },
    }


def fake_aggregate_results(taskgroup="leaderboard"):
    """What `simple_evaluate` returns for the whole taskgroup.

    `groups` holds the harness's own arithmetic — the weighted means and pooled standard errors it
    pools across the group's members. They are literals from outside this project so that a test
    can check they are carried through untouched rather than recomputed the way the code computes
    them.
    """
    tasks = ("leaderboard_bbh", "leaderboard_gpqa")
    scores = {"acc,none": 0.7314, "acc_stderr,none": np.float64(0.0042)}
    return {
        "results": {**fake_results(*tasks)["results"], taskgroup: dict(scores)},
        "groups": {taskgroup: dict(scores)},
        "group_subtasks": {taskgroup: list(tasks)},
        "n-shot": {task: 3 for task in tasks},
        "n-samples": {task: {"original": 30, "effective": 30} for task in tasks},
        "samples": {task: [{"doc_id": 0, "acc": np.float64(1.0)}] for task in tasks},
    }
