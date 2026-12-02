"""The version and dependency guards have to fail in a way a person can act on."""

import os
import subprocess
import sys

import pytest

from lm_eval_bnb._compat import require_plugin_support


def test_a_harness_without_plugin_support_is_reported(monkeypatch):
    from lm_eval.api import registry

    monkeypatch.delattr(registry, "load_plugins", raising=False)

    with pytest.raises(ImportError, match="requires lm-eval>=0.4.14"):
        require_plugin_support()


def test_supporting_harnesses_pass_the_guard():
    require_plugin_support()


def test_a_missing_harness_hf_dependency_is_explained(tmp_path):
    # A stub on PYTHONPATH shadows the real package, mimicking a harness installed without its
    # `hf` extra: lm_eval.models.huggingface imports accelerate at module scope.
    (tmp_path / "accelerate.py").write_text("raise ImportError(\"No module named 'accelerate'\")\n")

    completed = subprocess.run(
        [sys.executable, "-c", "import lm_eval_bnb"],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
    )

    assert completed.returncode != 0
    assert "which needs the dependencies the harness keeps in its `hf` extra" in completed.stderr


def test_the_doctor_command_confirms_a_working_install():
    completed = subprocess.run(
        [sys.executable, "-m", "lm_eval_bnb"], capture_output=True, text=True, check=False
    )

    assert completed.returncode == 0, completed.stderr
    assert "resolves --model hf-bnb" in completed.stdout
