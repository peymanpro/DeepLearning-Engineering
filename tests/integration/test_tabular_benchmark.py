"""Tests for the repeated-seed tabular benchmark runner."""

from __future__ import annotations

import json

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")
torch = pytest.importorskip("torch")

from benchmarks.tabular_classification.run import (  # noqa: E402
    _aggregate,
    run_repeated_seed_benchmark,
)


def make_frame(rows: int = 120) -> pd.DataFrame:
    generator = np.random.default_rng(411)
    signal = generator.normal(size=rows)
    auxiliary = generator.normal(size=rows)
    labels = (signal + 0.35 * auxiliary > 0.0).astype(int)
    return pd.DataFrame(
        {
            "signal": signal,
            "auxiliary": auxiliary,
            "category": np.where(auxiliary > 0.0, "upper", "lower"),
            "target": labels,
        }
    )


def test_aggregate_reports_sample_standard_deviation_and_student_interval() -> None:
    result = _aggregate([0.75, 0.80, 0.85, 0.90, 0.95])

    assert result["mean"] == pytest.approx(0.85)
    assert result["sample_standard_deviation"] == pytest.approx(0.0790569, abs=1e-6)
    interval = result["confidence_interval_95"]
    assert interval is not None
    assert interval["confidence_level"] == 0.95
    assert interval["lower"] < result["mean"] < interval["upper"]


def test_repeated_seed_benchmark_writes_provenance_results_and_artifacts(tmp_path) -> None:
    torch.set_num_threads(1)
    frame = make_frame()
    payload = run_repeated_seed_benchmark(
        frame,
        target_column="target",
        dataset_identity={"name": "synthetic-smoke", "version": "test-v1"},
        output_dir=tmp_path,
        seeds=(13, 29),
        epochs=2,
        batch_size=16,
        learning_rate=0.01,
        hidden_dims=(8,),
        dropout=0.0,
        validation_fraction=0.15,
        test_fraction=0.20,
        code_revision="test-revision",
    )

    assert payload["protocol"]["seeds"] == [13, 29]
    assert payload["protocol"]["test_evaluation"] == "once_after_restoring_selected_checkpoint"
    assert len(payload["runs"]) == 2
    assert payload["dataset"]["fingerprint_sha256"]
    assert payload["runs"][0]["train_samples"] == 78
    assert payload["runs"][0]["validation_samples"] == 18
    assert payload["runs"][0]["test_samples"] == 24
    assert all(0.0 <= run["test_accuracy"] <= 1.0 for run in payload["runs"])
    assert all((tmp_path / run["artifact"]).is_file() for run in payload["runs"])
    assert (tmp_path / "results.csv").is_file()
    assert (tmp_path / "report.md").is_file()

    decoded = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert decoded["code_revision"] == "test-revision"
    assert decoded["runtime"]["torch"]
    assert len(decoded["runs"]) == 2


def test_repeated_seed_benchmark_rejects_duplicate_seeds(tmp_path) -> None:
    with pytest.raises(ValueError, match="unique"):
        run_repeated_seed_benchmark(
            make_frame(),
            target_column="target",
            dataset_identity={"name": "synthetic"},
            output_dir=tmp_path,
            seeds=(3, 3),
        )
