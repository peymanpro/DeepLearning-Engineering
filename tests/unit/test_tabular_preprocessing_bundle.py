"""Tests for safe, portable tabular preprocessing state."""

import json

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from deep_learning_engineering.data import (  # noqa: E402
    CategoricalFeatureState,
    NumericFeatureState,
    TabularPreprocessingBundle,
    load_tabular_classification_csv,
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

    with pytest.raises(ValueError, match="not present in the training partition"):
        bundle.encode_targets(["not-a-training-class"])

    with pytest.raises(ValueError, match="out of range"):
        bundle.decode_predictions([bundle.class_count])

    with pytest.raises(ValueError, match="integer sequence"):
        bundle.decode_predictions([True, False])


def test_bundle_owns_immutable_snapshots_of_constructor_sequences() -> None:
    categories = ["east", "west"]
    categorical = CategoricalFeatureState(
        column="category",
        impute_value="east",
        categories=categories,
    )
    categories.append("mutated-after-construction")
    feature_columns = ["signal", "category"]
    numeric_features = [NumericFeatureState("signal", 0.0, 1.0, 2.0)]
    categorical_features = [categorical]
    transformed_names = ["signal", "category_east", "category_west"]
    labels = ["negative", "positive"]
    bundle = TabularPreprocessingBundle(
        feature_columns=feature_columns,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        transformed_feature_names=transformed_names,
        target_column="target",
        class_labels=labels,
    )

    feature_columns.append("later")
    numeric_features.clear()
    categorical_features.clear()
    transformed_names.append("later")
    labels.append("later")

    assert bundle.feature_columns == ("signal", "category")
    assert bundle.numeric_features == (NumericFeatureState("signal", 0.0, 1.0, 2.0),)
    assert bundle.categorical_features[0].categories == ("east", "west")
    assert bundle.transformed_feature_names == (
        "signal",
        "category_east",
        "category_west",
    )
    assert bundle.class_labels == ("negative", "positive")


def test_csv_bundle_preserves_source_fingerprint(tmp_path) -> None:
    csv_path = tmp_path / "events.csv"
    make_frame().to_csv(csv_path, index=False)
    prepared = load_tabular_classification_csv(
        csv_path,
        target_column="target",
        validation_fraction=0.2,
        test_fraction=0.2,
        seed=11,
    )
    bundle = prepared.to_preprocessing_bundle()

    import hashlib

    expected_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert bundle.source_sha256 == expected_hash
    assert bundle.to_dict()["source_sha256"] == expected_hash


def test_bundle_rejects_non_string_source_hash_and_boolean_numeric_state() -> None:
    payload = prepare().to_preprocessing_bundle().to_dict()
    payload["source_sha256"] = 123

    with pytest.raises(ValueError, match="source_sha256"):
        TabularPreprocessingBundle.from_dict(payload)

    with pytest.raises(ValueError, match="finite"):
        NumericFeatureState("signal", True, 0.0, 1.0)
