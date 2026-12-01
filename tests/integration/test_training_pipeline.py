"""End-to-end CPU tests for data, model, training, evaluation, and recovery."""

import pytest

torch = pytest.importorskip("torch")

from deep_learning_engineering.data import (  # noqa: E402
    TensorClassificationDataset,
    create_classification_loaders,
)
from deep_learning_engineering.models import MLPClassifier  # noqa: E402
from deep_learning_engineering.training import (  # noqa: E402
    Trainer,
    load_checkpoint,
    save_checkpoint,
)


def build_pipeline():
    torch.manual_seed(23)
    features = torch.randn(320, 2)
    targets = (features[:, 0] + 0.8 * features[:, 1] > 0).long()
    dataset = TensorClassificationDataset(features, targets)
    loaders = create_classification_loaders(
        dataset,
        batch_size=32,
        validation_fraction=0.2,
        seed=23,
    )
    model = MLPClassifier(input_dim=2, num_classes=2, hidden_dims=(16,))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(), device="cpu")
    return trainer, loaders.train, loaders.validation


def test_cpu_training_pipeline_learns_and_evaluates() -> None:
    trainer, train_loader, validation_loader = build_pipeline()
    initial = trainer.evaluate(validation_loader)
    history = trainer.fit(train_loader, validation_loader, epochs=12)
    final = history[-1].validation

    assert len(history) == 12
    assert final.samples == initial.samples
    assert final.accuracy is not None and final.accuracy > 0.9
    assert final.loss < initial.loss


def test_checkpoint_resume_matches_uninterrupted_training(tmp_path) -> None:
    reference, reference_train, reference_validation = build_pipeline()
    reference.fit(reference_train, reference_validation, epochs=3)
    generator = reference_train.generator
    assert generator is not None
    checkpoint_path = tmp_path / "nested" / "latest.pt"
    save_checkpoint(
        checkpoint_path,
        model=reference.model,
        optimizer=reference.optimizer,
        epoch=3,
        metadata={"run_id": "resume-regression", "completed_epochs": 3},
        data_loader_generator=generator,
    )

    reference.fit(reference_train, reference_validation, epochs=1, start_epoch=4)
    expected_state = {
        name: tensor.detach().clone() for name, tensor in reference.model.state_dict().items()
    }

    resumed, resumed_train, resumed_validation = build_pipeline()
    resumed_generator = resumed_train.generator
    assert resumed_generator is not None
    loaded = load_checkpoint(
        checkpoint_path,
        model=resumed.model,
        optimizer=resumed.optimizer,
        data_loader_generator=resumed_generator,
    )
    assert loaded.epoch == 3
    assert loaded.metadata["run_id"] == "resume-regression"

    resumed.fit(resumed_train, resumed_validation, epochs=1, start_epoch=4)
    for name, tensor in resumed.model.state_dict().items():
        assert torch.equal(expected_state[name], tensor)


def test_tabular_training_uses_validation_and_preserves_final_test_holdout() -> None:
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    pytest.importorskip("sklearn")

    from deep_learning_engineering.data import prepare_tabular_classification

    row_count = 240
    signal = np.linspace(-3.0, 3.0, row_count, dtype=np.float32)
    frame = pd.DataFrame(
        {
            "signal": signal,
            "signal_abs": np.abs(signal),
            "segment": np.where(np.arange(row_count) % 2 == 0, "A", "B"),
            "target": np.where(signal > 0.0, "positive", "negative"),
        }
    )
    prepared = prepare_tabular_classification(
        frame,
        target_column="target",
        validation_fraction=0.15,
        test_fraction=0.15,
        seed=17,
    )
    loaders = prepared.create_loaders(batch_size=24, seed=17)
    assert loaders.test is not None
    assert prepared.test_dataset is not None

    torch.manual_seed(17)
    model = MLPClassifier(
        input_dim=len(prepared.transformed_feature_names),
        num_classes=len(prepared.class_names),
        hidden_dims=(16,),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(), device="cpu")
    history = trainer.fit(loaders.train, loaders.validation, epochs=8)
    final_test_metrics = trainer.evaluate(loaders.test)

    assert len(history) == 8
    assert final_test_metrics.samples == len(prepared.test_dataset)
    assert final_test_metrics.accuracy is not None
    assert final_test_metrics.accuracy >= 0.9
