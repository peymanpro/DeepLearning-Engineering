"""Tests for schema-versioned experiment configuration."""

import json

import pytest

from deep_learning_engineering.experiments.config import ExperimentConfig


def make_config(**overrides) -> ExperimentConfig:
    values = {
        "name": "tabular-mlp-baseline",
        "architecture": "mlp-classifier",
        "model_config": {
            "input_dim": 8,
            "hidden_dims": [32, 16],
            "num_classes": 3,
        },
    }
    values.update(overrides)
    return ExperimentConfig(**values)


def test_config_round_trips_through_json_and_file(tmp_path) -> None:
    config = make_config(
        epochs=12,
        batch_size=24,
        learning_rate=0.005,
        optimizer="adam",
        split_seed=17,
        validation_fraction=0.2,
        test_fraction=0.15,
    )

    restored = ExperimentConfig.from_json(config.to_json())
    path = tmp_path / "nested" / "experiment.json"
    config.save_json(path)
    restored_from_file = ExperimentConfig.load_json(path)

    assert restored == config
    assert restored_from_file == config
    assert restored.schema_version == 1
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 1


def test_config_detaches_model_configuration_from_caller_mutations() -> None:
    model_config = {"hidden_dims": [32, 16], "num_classes": 2}
    config = make_config(model_config=model_config)
    model_config["hidden_dims"].append(8)
    model_config["num_classes"] = 4

    assert config.model_config["hidden_dims"] == (32, 16)
    assert config.model_config["num_classes"] == 2
    with pytest.raises(TypeError):
        config.model_config["num_classes"] = 4
    with pytest.raises(AttributeError):
        config.model_config["hidden_dims"].append(8)
    assert config.to_dict()["model_config"]["hidden_dims"] == [32, 16]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"name": " "}, "name"),
        ({"architecture": ""}, "architecture"),
        ({"epochs": 0}, "epochs"),
        ({"batch_size": 0}, "batch_size"),
        ({"learning_rate": float("nan")}, "learning_rate"),
        ({"weight_decay": -0.1}, "weight_decay"),
        ({"momentum": 1.0}, "momentum"),
        ({"seed": -1}, "seed"),
        ({"split_seed": -1}, "split_seed"),
        ({"optimizer": "rmsprop"}, "optimizer"),
        ({"precision": "mixed"}, "precision"),
        ({"validation_fraction": 0.8, "test_fraction": 0.2}, "less than one"),
        ({"grad_clip_norm": 0.0}, "grad_clip_norm"),
        ({"accumulate_grad_batches": 0}, "accumulate_grad_batches"),
    ],
)
def test_config_rejects_invalid_values(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        make_config(**overrides)


def test_config_rejects_non_json_model_config() -> None:
    with pytest.raises(ValueError, match="JSON-compatible"):
        make_config(model_config={"callable": object()})
    with pytest.raises(ValueError, match="JSON-compatible"):
        make_config(model_config={"nan": float("nan")})


def test_config_parser_rejects_unknown_version_keys_and_invalid_json() -> None:
    config = make_config()
    payload = config.to_dict()

    payload["schema_version"] = 2
    with pytest.raises(ValueError, match="schema_version"):
        ExperimentConfig.from_dict(payload)

    payload = config.to_dict()
    payload["unexpected"] = True
    with pytest.raises(ValueError, match="unknown"):
        ExperimentConfig.from_dict(payload)

    with pytest.raises(ValueError, match="valid JSON"):
        ExperimentConfig.from_json("{not-json")

    with pytest.raises(ValueError, match="JSON object"):
        ExperimentConfig.from_json("[1, 2, 3]")
