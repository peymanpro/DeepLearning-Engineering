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
    assert fake_mlflow.params == [
        {"learning_rate": "0.001", "optimizer": "AdamW"}
    ]
    metrics, step = fake_mlflow.metrics[0]
    assert step == 2
    assert metrics["train/loss"] == pytest.approx(0.35)
    assert metrics["validation/accuracy"] == pytest.approx(0.875)
    assert fake_mlflow.dicts[0][1] == "config.json"
    assert fake_mlflow.ended == ["FINISHED"]


def test_mlflow_tracker_marks_failed_context_and_does_not_suppress(fake_mlflow) -> None:
    from deep_learning_engineering.experiments import MLflowTracker

    tracker = MLflowTracker(experiment_name="unit-tests")
    with pytest.raises(RuntimeError, match="training failed"):
        with tracker.start_run():
            raise RuntimeError("training failed")

    assert fake_mlflow.ended == ["FAILED"]


def test_mlflow_tracker_rejects_non_finite_metrics(fake_mlflow) -> None:
    from deep_learning_engineering.experiments import MLflowTracker

    tracker = MLflowTracker(experiment_name="unit-tests")
    with tracker.start_run() as run:
        with pytest.raises(ValueError, match="finite"):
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
