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
