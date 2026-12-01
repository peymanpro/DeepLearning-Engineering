"""Tests for safe, portable tabular preprocessing state."""

import json

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from deep_learning_engineering.data import (  # noqa: E402
    TabularPreprocessingBundle,
    prepare_tabular_classification,
)


def make_frame(rows: int = 120) -> pd.DataFrame:
    signal = np.linspace(-3.0, 3.0, rows)
    return pd.DataFrame(
        {
            "record_id": np.arange(rows),
            "signal": signal,
            "category": np.where(np.arange(rows) % 2 == 0, "east", "west"),
            "target": np.where(signal > 0.0, "positive", "negative"),
        }
    )


def prepare() -> object:
    frame = make_frame()
    frame.loc[3, "signal"] = np.nan
    frame.loc[5, "category"] = None
    return prepare_tabular_classification(
        frame,
        target_column="target",
        validation_fraction=0.2,
        test_fraction=0.2,
        seed=29,
    )


def test_bundle_transform_matches_fitted_sklearn_pipeline() -> None:
    prepared = prepare()
    bundle = prepared.to_preprocessing_bundle()
    inference = pd.DataFrame(
        {
            "record_id": [1001, 1002, 1003],
            "signal": [np.nan, 0.25, -1.5],
            "category": ["new-category", None, "east"],
        }
    )

    expected = prepared.transform_features(inference)
    actual = bundle.transform_features(inference)

    assert torch.allclose(actual, expected, rtol=1e-6, atol=1e-6)
    assert actual.shape == (3, bundle.feature_count)
    assert bundle.feature_count == len(prepared.transformed_feature_names)
    assert bundle.class_count == len(prepared.class_names)


def test_bundle_encodes_and_decodes_labels_with_original_class_order() -> None:
    prepared = prepare()
    bundle = prepared.to_preprocessing_bundle()
    labels = pd.Series(["positive", "negative", "positive"])

    assert torch.equal(bundle.encode_targets(labels), prepared.encode_targets(labels))
    assert bundle.decode_predictions([0, 1]) == prepared.class_names


def test_bundle_json_round_trip_is_atomic_and_preserves_fingerprint(tmp_path) -> None:
    prepared = prepare()
    bundle = prepared.to_preprocessing_bundle()
    path = tmp_path / "nested" / "preprocessing.json"

    bundle.save_json(path)
    restored = TabularPreprocessingBundle.load_json(path)
    encoded = json.loads(path.read_text(encoding="utf-8"))

    assert encoded["schema_version"] == 1
    assert restored == bundle
    assert restored.fingerprint == bundle.fingerprint
    assert restored.source_sha256 == prepared.source_sha256
    assert torch.equal(
        restored.transform_features(make_frame().drop(columns=["target"])),
        bundle.transform_features(make_frame().drop(columns=["target"])),
    )


def test_bundle_rejects_unknown_schema_and_unexpected_fields() -> None:
    bundle = prepare().to_preprocessing_bundle()
    payload = bundle.to_dict()
    payload["schema_version"] = 2

    with pytest.raises(ValueError, match="schema_version"):
        TabularPreprocessingBundle.from_dict(payload)

    payload = bundle.to_dict()
    payload["executable"] = "not-allowed"
    with pytest.raises(ValueError, match="keys mismatch"):
        TabularPreprocessingBundle.from_dict(payload)


def test_bundle_rejects_non_finite_statistics_and_invalid_vocabularies() -> None:
    bundle = prepare().to_preprocessing_bundle()
    payload = bundle.to_dict()
    payload["numeric_features"][0]["mean"] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        TabularPreprocessingBundle.from_dict(payload)

    payload = bundle.to_dict()
    payload["categorical_features"][0]["categories"] = ["east", "east"]
    with pytest.raises(ValueError, match="unique"):
        TabularPreprocessingBundle.from_dict(payload)


def test_bundle_rejects_unseen_target_labels_and_invalid_class_indices() -> None:
    bundle = prepare().to_preprocessing_bundle()

    with pytest.raises(ValueError, match="absent from the training partition"):
        bundle.encode_targets(["not-a-training-class"])

    with pytest.raises(ValueError, match="out of range"):
        bundle.decode_predictions([bundle.class_count])

    with pytest.raises(ValueError, match="integer sequence"):
        bundle.decode_predictions([True, False])
