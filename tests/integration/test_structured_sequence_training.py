"""End-to-end tests for structured batches and sequence training."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from torch import Tensor  # noqa: E402
from torch.utils.data import DataLoader, Dataset, Subset  # noqa: E402

from deep_learning_engineering.models import (  # noqa: E402
    RecurrentSequenceClassifier,
    TransformerSequenceClassifier,
)
from deep_learning_engineering.training import (  # noqa: E402
    Batch,
    Trainer,
    load_checkpoint,
    save_checkpoint,
)


class StructuredSequenceDataset(Dataset[tuple[dict[str, Tensor], Tensor]]):
    """Small deterministic sequence dataset with per-example valid lengths."""

    def __init__(self) -> None:
        generator = torch.Generator().manual_seed(307)
        self.sequences = torch.randn(24, 6, 3, generator=generator)
        self.lengths = torch.tensor(
            [2, 3, 4, 5, 6, 3, 5, 4, 2, 6, 3, 5] * 2,
            dtype=torch.int64,
        )
        for index, length in enumerate(self.lengths.tolist()):
            self.sequences[index, length:] = 0.0
        self.targets = (self.sequences.sum(dim=(1, 2)) > 0.0).to(torch.int64)

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(self, index: int) -> tuple[dict[str, Tensor], Tensor]:
        return (
            {
                "sequences": self.sequences[index],
                "lengths": self.lengths[index],
            },
            self.targets[index],
        )


def make_loaders() -> tuple[DataLoader[object], DataLoader[object]]:
    dataset = StructuredSequenceDataset()
    generator = torch.Generator().manual_seed(991)
    train = DataLoader(
        Subset(dataset, range(18)),
        batch_size=6,
        shuffle=True,
        generator=generator,
    )
    validation = DataLoader(Subset(dataset, range(18, 24)), batch_size=3)
    return train, validation


def make_model(kind: str):
    if kind == "gru":
        return RecurrentSequenceClassifier(
            input_size=3,
            hidden_size=8,
            num_classes=2,
            cell="gru",
            bidirectional=True,
        )
    if kind == "lstm":
        return RecurrentSequenceClassifier(
            input_size=3,
            hidden_size=8,
            num_classes=2,
            cell="lstm",
            bidirectional=True,
        )
    return TransformerSequenceClassifier(
        input_size=3,
        model_dim=12,
        num_heads=3,
        num_layers=1,
        num_classes=2,
        max_sequence_length=6,
        dropout=0.0,
    )


def test_batch_preserves_legacy_tensor_pair_and_validates_named_inputs() -> None:
    features = torch.randn(4, 3)
    targets = torch.tensor([0, 1, 0, 1])
    legacy = Batch.from_data_loader_output((features, targets))
    assert legacy.inputs is features
    assert legacy.targets is targets

    structured = Batch(
        inputs={"features": features, "auxiliary": torch.randn(4, 2)},
        targets=targets,
    )
    moved = structured.to("cpu")
    assert set(moved.inputs) == {"features", "auxiliary"}
    assert moved.targets.shape == (4,)

    with pytest.raises(ValueError, match="same batch size"):
        Batch(inputs={"sequences": torch.randn(3, 5, 2)}, targets=targets)
    with pytest.raises(ValueError, match="must not be empty"):
        Batch(inputs={}, targets=targets)


@pytest.mark.parametrize("kind", ["gru", "lstm", "transformer"])
def test_trainer_fits_structured_variable_length_sequence_batches(
    kind: str,
    tmp_path,
) -> None:
    torch.manual_seed(71)
    train_loader, validation_loader = make_loaders()
    model = make_model(kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    trainer = Trainer(
        model,
        optimizer,
        torch.nn.CrossEntropyLoss(),
        device="cpu",
        accumulate_grad_batches=2,
    )

    history = trainer.fit(train_loader, validation_loader, epochs=2)
    metrics = trainer.evaluate(validation_loader)

    assert len(history) == 2
    assert history[-1].train.samples == 18
    assert metrics.samples == 6
    assert metrics.accuracy is not None
    assert torch.isfinite(torch.tensor(metrics.loss))

    checkpoint_path = tmp_path / f"{kind}.pt"
    save_checkpoint(
        checkpoint_path,
        model=trainer.model,
        optimizer=trainer.optimizer,
        epoch=2,
        metadata={"model": kind, "input_contract": "named-sequence"},
    )
    restored_model = make_model(kind)
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=0.01)
    loaded = load_checkpoint(
        checkpoint_path,
        model=restored_model,
        optimizer=restored_optimizer,
    )
    assert loaded.epoch == 2
    assert loaded.metadata["input_contract"] == "named-sequence"
    for name, value in trainer.model.state_dict().items():
        assert torch.equal(value, restored_model.state_dict()[name])
