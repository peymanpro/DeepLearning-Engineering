"""Tests for train-only tabular preprocessing and CSV provenance."""

import hashlib

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from deep_learning_engineering.data import (  # noqa: E402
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


def test_preprocessing_is_fitted_only_on_training_rows() -> None:
    frame = make_frame()
    prepared = prepare_tabular_classification(frame, target_column="target", seed=29)
    scaler = prepared.preprocessor.named_transformers_["numeric"].named_steps["scaler"]
    expected_train_mean = frame.iloc[list(prepared.split.train_indices)]["signal"].mean()

    signal_index = prepared.numeric_columns.index("signal")
    assert scaler.mean_[signal_index] == pytest.approx(expected_train_mean)
    assert "record_id" in prepared.feature_columns
    assert len(prepared.class_names) == 2
    assert prepared.train_dataset.features.dtype == torch.float32
    assert prepared.validation_dataset.targets.dtype == torch.int64
    assert torch.isfinite(prepared.train_dataset.features).all()
    assert torch.isfinite(prepared.validation_dataset.features).all()


def test_preprocessor_handles_missing_values_and_unseen_categories() -> None:
    frame = make_frame()
    frame.loc[2, "signal"] = np.nan
    frame.loc[4, "category"] = None
    prepared = prepare_tabular_classification(frame, target_column="target", seed=13)

    inference = pd.DataFrame(
        {
            "record_id": [1000],
            "signal": [1.25],
            "category": ["new-category"],
        }
    )
    transformed = prepared.transform_features(inference)
    assert transformed.shape[1] == len(prepared.transformed_feature_names)
    assert torch.isfinite(transformed).all()


def test_tabular_group_split_excludes_group_key_from_features() -> None:
    frame = make_frame()
    frame["customer_group"] = np.repeat(np.arange(30), 4)
    prepared = prepare_tabular_classification(
        frame,
        target_column="target",
        split_strategy="group",
        group_column="customer_group",
        seed=9,
    )
    train_groups = set(frame.iloc[list(prepared.split.train_indices)]["customer_group"])
    validation_groups = set(frame.iloc[list(prepared.split.validation_indices)]["customer_group"])

    assert train_groups.isdisjoint(validation_groups)
    assert "customer_group" not in prepared.feature_columns


def test_tabular_chronological_split_keeps_latest_rows_for_validation() -> None:
    frame = make_frame()
    frame["event_time"] = pd.date_range("2025-01-01", periods=len(frame), freq="h")
    prepared = prepare_tabular_classification(
        frame,
        target_column="target",
        split_strategy="chronological",
        order_column="event_time",
        validation_fraction=0.2,
    )
    train_times = frame.iloc[list(prepared.split.train_indices)]["event_time"]
    validation_times = frame.iloc[list(prepared.split.validation_indices)]["event_time"]

    assert train_times.max() < validation_times.min()
    assert "event_time" not in prepared.feature_columns


def test_prepared_data_builds_reproducible_torch_loaders() -> None:
    frame = make_frame()
    prepared = prepare_tabular_classification(frame, target_column="target", seed=31)
    first = prepared.create_loaders(batch_size=16, seed=41)
    second = prepared.create_loaders(batch_size=16, seed=41)
    first_features, first_targets = next(iter(first.train))
    second_features, second_targets = next(iter(second.train))

    assert first.train_samples + first.validation_samples == len(frame)
    assert first.train_indices == second.train_indices
    assert torch.equal(first_features, second_features)
    assert torch.equal(first_targets, second_targets)


def test_csv_loader_records_source_fingerprint(tmp_path) -> None:
    csv_path = tmp_path / "classification.csv"
    make_frame().to_csv(csv_path, index=False)
    expected_digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    prepared = load_tabular_classification_csv(csv_path, target_column="target")

    assert prepared.source_sha256 == expected_digest
    assert len(prepared.train_dataset) + len(prepared.validation_dataset) == 120


def test_tabular_preparation_rejects_unknown_validation_labels() -> None:
    frame = make_frame(12)
    frame["target"] = ["known-a"] * 4 + ["known-b"] * 5 + ["unseen"] * 3
    frame["event_time"] = np.arange(len(frame))
    with pytest.raises(ValueError, match="absent from the training split"):
        prepare_tabular_classification(
            frame,
            target_column="target",
            split_strategy="chronological",
            order_column="event_time",
            validation_fraction=0.2,
        )


def test_three_way_preparation_keeps_test_holdout_and_fits_preprocessor_on_train_only() -> None:
    frame = make_frame()
    prepared = prepare_tabular_classification(
        frame,
        target_column="target",
        validation_fraction=0.2,
        test_fraction=0.2,
        seed=29,
    )
    assert prepared.test_dataset is not None
    assert (
        len(prepared.train_dataset)
        + len(prepared.validation_dataset)
        + len(prepared.test_dataset)
        == len(frame)
    )
    assert len(prepared.split.train_indices) == 72
    assert len(prepared.split.validation_indices) == 24
    assert len(prepared.split.test_indices) == 24

    train_rows = set(prepared.split.train_indices)
    validation_rows = set(prepared.split.validation_indices)
    test_rows = set(prepared.split.test_indices)
    assert train_rows.isdisjoint(validation_rows)
    assert train_rows.isdisjoint(test_rows)
    assert validation_rows.isdisjoint(test_rows)
    assert train_rows | validation_rows | test_rows == set(range(len(frame)))

    scaler = prepared.preprocessor.named_transformers_["numeric"].named_steps["scaler"]
    expected_train_mean = frame.iloc[list(prepared.split.train_indices)]["signal"].mean()
    signal_index = prepared.numeric_columns.index("signal")
    assert scaler.mean_[signal_index] == pytest.approx(expected_train_mean)

    loaders = prepared.create_loaders(batch_size=16, seed=41)
    assert loaders.test is not None
    assert loaders.test_samples == 24
    assert loaders.test_indices == prepared.split.test_indices
    test_features, test_targets = next(iter(loaders.test))
    assert test_features.shape[1] == len(prepared.transformed_feature_names)
    assert test_targets.dtype == torch.int64


def test_three_way_chronological_tabular_pipeline_keeps_latest_test_rows() -> None:
    frame = make_frame()
    frame["event_time"] = pd.date_range("2025-01-01", periods=len(frame), freq="h")
    prepared = prepare_tabular_classification(
        frame,
        target_column="target",
        split_strategy="chronological",
        order_column="event_time",
        validation_fraction=0.15,
        test_fraction=0.15,
    )
    train_times = frame.iloc[list(prepared.split.train_indices)]["event_time"]
    validation_times = frame.iloc[list(prepared.split.validation_indices)]["event_time"]
    test_times = frame.iloc[list(prepared.split.test_indices)]["event_time"]

    assert train_times.max() < validation_times.min()
    assert validation_times.max() < test_times.min()
    assert prepared.test_dataset is not None
