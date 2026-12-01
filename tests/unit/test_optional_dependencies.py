"""Tests for optional dependency boundaries in the data package."""

import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")


def test_core_data_import_does_not_eagerly_import_tabular_stack() -> None:
    script = """
import builtins

real_import = builtins.__import__

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "pandas" or name.startswith("pandas."):
        raise AssertionError("core data import unexpectedly required pandas")
    if name == "sklearn" or name.startswith("sklearn."):
        raise AssertionError("core data import unexpectedly required scikit-learn")
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = guarded_import
from deep_learning_engineering.data import TensorClassificationDataset
assert TensorClassificationDataset.__name__ == "TensorClassificationDataset"
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
