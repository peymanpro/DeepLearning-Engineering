"""Tests for safe, versioned inference model artifacts."""

import pytest

torch = pytest.importorskip("torch")

from deep_learning_engineering.serving import load_model_artifact, save_model_artifact  # noqa: E402


def test_model_artifact_round_trip_restores_weights_and_metadata(tmp_path) -> None:
    torch.manual_seed(101)
    original = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.GELU(), torch.nn.Linear(8, 3))
    sample = torch.randn(5, 4)
    expected = original(sample)
    artifact_path = tmp_path / "nested" / "classifier.pt"

    save_model_artifact(
        artifact_path,
        model=original,
        architecture="sequential-mlp",
        model_config={"input_dim": 4, "hidden_dim": 8, "num_classes": 3},
        metadata={"seed": 101, "dataset_sha256": "abc123", "labels": ["a", "b", "c"]},
    )

    restored = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.GELU(),
        torch.nn.Linear(8, 3),
    )
    loaded = load_model_artifact(
        artifact_path,
        model=restored,
        expected_architecture="sequential-mlp",
    )

    assert torch.equal(expected, restored(sample))
    assert loaded.architecture == "sequential-mlp"
    assert loaded.model_config["num_classes"] == 3
    assert loaded.metadata["dataset_sha256"] == "abc123"
    for name, value in original.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name])


def test_model_artifact_rejects_architecture_mismatch(tmp_path) -> None:
    model = torch.nn.Linear(2, 2)
    path = tmp_path / "model.pt"
    save_model_artifact(path, model=model, architecture="linear", model_config={"in": 2})

    with pytest.raises(ValueError, match="architecture mismatch"):
        load_model_artifact(
            path,
            model=torch.nn.Linear(2, 2),
            expected_architecture="resnet18",
        )


@pytest.mark.parametrize(
    ("architecture", "config", "metadata", "message"),
    [
        (" ", {}, {}, "architecture"),
        ("mlp", {"bad": object()}, {}, "model_config"),
        ("mlp", {}, {"bad": float("nan")}, "metadata"),
    ],
)
def test_model_artifact_rejects_invalid_json_metadata(
    tmp_path,
    architecture,
    config,
    metadata,
    message,
) -> None:
    with pytest.raises(ValueError, match=message):
        save_model_artifact(
            tmp_path / "invalid.pt",
            model=torch.nn.Linear(2, 2),
            architecture=architecture,
            model_config=config,
            metadata=metadata,
        )


def test_model_artifact_uses_explicit_metadata_and_strict_state_loading(tmp_path) -> None:
    path = tmp_path / "mlp.pt"
    save_model_artifact(
        path,
        model=torch.nn.Linear(2, 2),
        architecture="linear",
        model_config={"input_dim": 2},
    )

    with pytest.raises(RuntimeError):
        load_model_artifact(path, model=torch.nn.Linear(3, 2))
