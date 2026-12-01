"""Smoke tests for the installable package."""

from importlib.metadata import version

import deep_learning_engineering


def test_package_version_matches_distribution_metadata() -> None:
    assert deep_learning_engineering.__version__ == version("deep-learning-engineering")


def test_package_exposes_a_version() -> None:
    assert deep_learning_engineering.__version__ == "0.1.0"
