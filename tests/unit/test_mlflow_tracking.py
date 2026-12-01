"""Tests for the optional MLflow tracking adapter without a server."""

import sys
import types

import pytest

torch = pytest.importorskip("torch")

from deep_learning_engineering.training.engine import EpochMetrics, EpochRecord  # noqa: E402


class FakeMLflow(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("mlflow")
        self.current_run = None
        self.experiment_name = None
        self.started = []
        self.ended = []
        self.params = []
        self.metrics = []
        self.dicts = []
        self.artifacts = []

    def set_tracking_uri(self, uri: str) -> None:
        self.tracking_uri = uri

    def set_experiment(self, name: str) -> None:
        self.experiment_name = name

    def active_run(self):
        return self.current_run

    def start_run(self, *, run_name=None, tags=None, nested=False):
        self.current_run = {"run_name": run_name, "tags": tags, "nested": nested}
        self.started.append(self.current_run)
        return self.current_run

    def end_run(self, *, status):
        self.ended.append(status)
        self.current_run = None

    def log_params(self, params):
        self.params.append(params)

    def log_metrics(self, metrics, *, step):
        self.metrics.append((metrics, step))

    def log_dict(self, value, *, artifact_file):
        self.dicts.append((value, artifact_file))

    def log_artifact(self, path, *, artifact_path=None):
        self.artifacts.append((path, artifact_path))


@pytest.fixture
def fake_mlflow(monkeypatch):
    module = FakeMLflow()
    monkeypatch.setitem(sys.modules, "mlflow", module)
    return module


def test_mlflow_tracker_logs_run_configuration_and_training_epochs(fake_mlflow) -> None:
    from deep_learning_engineering.experiments import MLflowTracker

    tracker = MLflowTracker(
        experiment_name="unit-tests",
        tracking_uri="file:///tmp/mlruns",
    )
    record = EpochRecord(
        epoch=2,
        train=EpochMetrics(loss=0.35, accuracy=0.9, samples=80, batches=5),
        validation=EpochMetrics(loss=0.42, accuracy=0.875, samples=20, batches=2),
        learning_rate=0.001,
    )

    with tracker.start_run(run_name="mlp-baseline", tags={"model": "mlp"}) as run:
        run.log_params({"learning_rate": 0.001, "optimizer": "AdamW"})
        run.log_dict({"seed": 42, "dataset": "synthetic"}, artifact_file="config.json")
        run.log_epoch(record)

    assert fake_mlflow.experiment_name == "unit-tests"
    assert fake_mlflow.tracking_uri == "file:///tmp/mlruns"
    assert fake_mlflow.started[0]["run_name"] == "mlp-baseline"
    assert fake_mlflow.params == [{"learning_rate": "0.001", "optimizer": "AdamW"}]
    metrics, step = fake_mlflow.metrics[0]
    assert step == 2
    assert metrics["train/loss"] == pytest.approx(0.35)
    assert metrics["validation/accuracy"] == pytest.approx(0.875)
    assert fake_mlflow.dicts[0][1] == "config.json"
    assert fake_mlflow.ended == ["FINISHED"]


def test_mlflow_tracker_marks_failed_context_and_does_not_suppress(fake_mlflow) -> None:
    from deep_learning_engineering.experiments import MLflowTracker

    tracker = MLflowTracker(experiment_name="unit-tests")
    with pytest.raises(RuntimeError, match="training failed"), tracker.start_run():
        raise RuntimeError("training failed")

    assert fake_mlflow.ended == ["FAILED"]


def test_mlflow_tracker_rejects_non_finite_metrics(fake_mlflow) -> None:
    from deep_learning_engineering.experiments import MLflowTracker

    tracker = MLflowTracker(experiment_name="unit-tests")
    with tracker.start_run() as run, pytest.raises(ValueError, match="finite"):
        run.log_metrics({"loss": float("nan")}, step=1)


def test_mlflow_tracker_requires_context_for_logging(fake_mlflow) -> None:
    from deep_learning_engineering.experiments import MLflowTracker

    tracker = MLflowTracker(experiment_name="unit-tests")
    run = tracker.start_run()
    with pytest.raises(RuntimeError, match="enter"):
        run.log_params({"seed": 1})


def test_mlflow_tracker_rejects_structured_params_and_unsafe_artifact_paths(
    fake_mlflow,
) -> None:
    from deep_learning_engineering.experiments import MLflowTracker

    tracker = MLflowTracker(experiment_name="unit-tests")
    with tracker.start_run() as run:
        with pytest.raises(TypeError, match="structured"):
            run.log_params({"config": {"seed": 1}})
        with pytest.raises(ValueError, match="escape"):
            run.log_dict({"x": 1}, artifact_file="../outside.json")


def test_mlflow_tracker_rejects_empty_experiment_name(fake_mlflow) -> None:
    from deep_learning_engineering.experiments import MLflowTracker

    with pytest.raises(ValueError, match="experiment_name"):
        MLflowTracker(experiment_name=" ")


def test_experiment_runner_logs_configuration_metrics_and_model_artifact(
    fake_mlflow,
    tmp_path,
) -> None:
    numpy = pytest.importorskip("numpy")
    pandas = pytest.importorskip("pandas")
    pytest.importorskip("sklearn")

    from deep_learning_engineering.data import prepare_tabular_classification
    from deep_learning_engineering.experiments import (
        ExperimentConfig,
        MLflowTracker,
        run_tabular_classification_experiment,
    )
    from deep_learning_engineering.models import MLPClassifier

    config = ExperimentConfig(
        name="tracked-integration-run",
        architecture="mlp-classifier",
        model_config={"input_dim": 3, "hidden_dims": [8], "num_classes": 2},
        epochs=3,
        batch_size=16,
        learning_rate=0.01,
        seed=7,
        split_seed=7,
        validation_fraction=0.15,
        test_fraction=0.15,
    )
    signal = numpy.linspace(-2.0, 2.0, 120, dtype=numpy.float32)
    frame = pandas.DataFrame(
        {
            "signal": signal,
            "signal_abs": numpy.abs(signal),
            "segment": numpy.where(numpy.arange(120) % 2 == 0, "A", "B"),
            "target": numpy.where(signal > 0.0, "positive", "negative"),
        }
    )
    prepared = prepare_tabular_classification(
        frame,
        target_column="target",
        validation_fraction=config.validation_fraction,
        test_fraction=config.test_fraction,
        split_strategy=config.split_strategy,
        seed=config.split_seed,
    )
    tracker = MLflowTracker(experiment_name="runner-tests")
    artifact_path = tmp_path / "tracked-model.pt"

    result = run_tabular_classification_experiment(
        prepared,
        config,
        model_factory=lambda values: MLPClassifier(
            input_dim=int(values["input_dim"]),
            hidden_dims=tuple(values["hidden_dims"]),
            num_classes=int(values["num_classes"]),
        ),
        artifact_path=artifact_path,
        tracker=tracker,
    )

    assert result.artifact_path == artifact_path
    assert artifact_path.is_file()
    assert fake_mlflow.started[0]["run_name"] == config.name
    assert fake_mlflow.ended == ["FINISHED"]
    logged_artifacts = {artifact_file for _, artifact_file in fake_mlflow.dicts}
    assert {
        "experiment-config.json",
        "runtime-metadata.json",
        "final-summary.json",
    }.issubset(logged_artifacts)
    logged_metric_names = {
        name for metrics, _ in fake_mlflow.metrics for name in metrics
    }
    assert "train/loss" in logged_metric_names
    assert "validation/loss" in logged_metric_names
    assert "test/loss" in logged_metric_names
    assert fake_mlflow.artifacts[-1][1] == "model"
