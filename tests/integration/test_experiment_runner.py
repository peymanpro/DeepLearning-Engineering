"""End-to-end tests for configuration-driven tabular experiments."""

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from deep_learning_engineering.data import (  # noqa: E402
    TabularPreprocessingBundle,
    prepare_tabular_classification,
)
from deep_learning_engineering.experiments import (  # noqa: E402
    ExperimentConfig,
    run_tabular_classification_experiment,
)
from deep_learning_engineering.models import MLPClassifier  # noqa: E402
from deep_learning_engineering.serving import load_model_artifact  # noqa: E402


def make_config(**overrides) -> ExperimentConfig:
    values = {
        "name": "integration-tabular-mlp",
        "architecture": "mlp-classifier",
        "model_config": {
            "input_dim": 4,
            "hidden_dims": [16],
            "num_classes": 2,
        },
        "epochs": 10,
        "batch_size": 24,
        "learning_rate": 0.02,
        "optimizer": "adam",
        "seed": 17,
        "split_seed": 17,
        "validation_fraction": 0.15,
        "test_fraction": 0.15,
    }
    values.update(overrides)
    return ExperimentConfig(**values)


def make_frame(rows: int = 240) -> pd.DataFrame:
    signal = np.linspace(-3.0, 3.0, rows, dtype=np.float32)
    return pd.DataFrame(
        {
            "signal": signal,
            "signal_abs": np.abs(signal),
            "segment": np.where(np.arange(rows) % 2 == 0, "A", "B"),
            "target": np.where(signal > 0.0, "positive", "negative"),
        }
    )


def build_model(config) -> torch.nn.Module:
    return MLPClassifier(
        input_dim=int(config["input_dim"]),
        hidden_dims=tuple(config["hidden_dims"]),
        num_classes=int(config["num_classes"]),
    )


def test_runner_trains_selects_evaluates_and_saves_inference_artifact(tmp_path) -> None:
    config = make_config()
    prepared = prepare_tabular_classification(
        make_frame(),
        target_column="target",
        validation_fraction=config.validation_fraction,
        test_fraction=config.test_fraction,
        split_strategy=config.split_strategy,
        seed=config.split_seed,
    )

    result = run_tabular_classification_experiment(
        prepared,
        config,
        model_factory=build_model,
        artifact_path=tmp_path / "artifacts" / "classifier.pt",
        code_revision="integration-test-revision",
    )

    assert result.selected_epoch in range(1, config.epochs + 1)
    assert len(result.history) == config.epochs
    assert result.validation_metrics.loss == pytest.approx(
        min(record.validation.loss for record in result.history)
    )
    assert result.test_metrics.samples == len(prepared.test_dataset)
    assert result.test_metrics.accuracy is not None
    assert result.test_metrics.accuracy >= 0.9
    assert result.duration_seconds >= 0.0
    assert result.metadata["project"]["code_revision"] == "integration-test-revision"
    assert result.metadata["dataset"]["split"]["test_samples"] == len(prepared.test_dataset)
    assert result.metadata["selection"]["selected_epoch"] == result.selected_epoch
    assert result.artifact_path.is_file()

    restored = build_model(config.model_config)
    artifact = load_model_artifact(
        result.artifact_path,
        model=restored,
        expected_architecture=config.architecture,
    )
    expected_logits = result.model(prepared.test_dataset.features)
    restored_logits = restored(prepared.test_dataset.features)

    assert torch.equal(expected_logits, restored_logits)
    assert artifact.metadata["selection"]["selected_epoch"] == result.selected_epoch
    assert artifact.model_config == config.to_dict()["model_config"]

    preprocessing = artifact.metadata["preprocessing"]
    bundle = TabularPreprocessingBundle.from_dict(preprocessing["bundle"])
    inference_frame = make_frame().drop(columns=["target"]).iloc[:12]
    sklearn_features = prepared.transform_features(inference_frame)
    portable_features = bundle.transform_features(inference_frame)

    assert bundle.fingerprint == preprocessing["bundle_sha256"]
    assert torch.allclose(portable_features, sklearn_features, rtol=1e-6, atol=1e-6)
    with torch.inference_mode():
        portable_logits = restored(portable_features)
        sklearn_logits = result.model(sklearn_features)
    assert torch.allclose(portable_logits, sklearn_logits, rtol=1e-6, atol=1e-6)
    assert torch.equal(
        bundle.encode_targets(make_frame()["target"].iloc[:12]),
        prepared.encode_targets(make_frame()["target"].iloc[:12]),
    )
    predicted_labels = bundle.decode_predictions(portable_logits.argmax(dim=1).tolist())
    assert len(predicted_labels) == len(inference_frame)


def test_runner_rejects_split_configuration_mismatch_before_training(tmp_path) -> None:
    config = make_config(split_seed=18)
    prepared = prepare_tabular_classification(
        make_frame(),
        target_column="target",
        validation_fraction=config.validation_fraction,
        test_fraction=config.test_fraction,
        split_strategy=config.split_strategy,
        seed=17,
    )

    with pytest.raises(ValueError, match="split seed"):
        run_tabular_classification_experiment(
            prepared,
            config,
            model_factory=build_model,
            artifact_path=tmp_path / "classifier.pt",
        )


def test_runner_requires_a_final_test_partition(tmp_path) -> None:
    config = make_config()
    prepared = prepare_tabular_classification(
        make_frame(),
        target_column="target",
        validation_fraction=config.validation_fraction,
        split_strategy=config.split_strategy,
        seed=config.split_seed,
    )

    with pytest.raises(ValueError, match="final held-out test partition"):
        run_tabular_classification_experiment(
            prepared,
            config,
            model_factory=build_model,
            artifact_path=tmp_path / "classifier.pt",
        )
