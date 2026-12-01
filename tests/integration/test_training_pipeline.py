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


def test_checkpoint_restores_model_optimizer_and_loader_state(tmp_path) -> None:
    trainer, train_loader, validation_loader = build_pipeline()
    trainer.fit(train_loader, validation_loader, epochs=2)
    generator = train_loader.generator
    assert generator is not None
    checkpoint_path = tmp_path / "nested" / "latest.pt"
    save_checkpoint(
        checkpoint_path,
        model=trainer.model,
        optimizer=trainer.optimizer,
        epoch=2,
        metadata={"run_id": "integration-test", "best_validation_loss": 0.12},
        data_loader_generator=generator,
    )
    saved_state = {
        name: tensor.detach().clone() for name, tensor in trainer.model.state_dict().items()
    }
    saved_generator_state = generator.get_state().clone()

    trainer.train_epoch(train_loader)
    assert any(
        not torch.equal(saved_state[name], tensor)
        for name, tensor in trainer.model.state_dict().items()
    )

    loaded = load_checkpoint(
        checkpoint_path,
        model=trainer.model,
        optimizer=trainer.optimizer,
        data_loader_generator=generator,
    )

    assert loaded.epoch == 2
    assert loaded.metadata["run_id"] == "integration-test"
    assert torch.equal(generator.get_state(), saved_generator_state)
    for name, tensor in trainer.model.state_dict().items():
        assert torch.equal(saved_state[name], tensor)
