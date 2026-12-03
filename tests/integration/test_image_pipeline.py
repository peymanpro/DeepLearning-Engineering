"""Integration tests for the TorchVision-backed RGB image data path."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
PIL = pytest.importorskip("PIL")

from PIL import Image, ImageDraw  # noqa: E402

from deep_learning_engineering.data.images import (  # noqa: E402
    ImageClassificationDataset,
    build_resnet18_image_transforms,
    prepare_image_classification,
    split_image_indices,
)
from deep_learning_engineering.models import ResNet18Classifier  # noqa: E402
from deep_learning_engineering.training import Trainer  # noqa: E402


def make_rgb_images(
    directory,
    *,
    samples_per_class: int = 8,
    size: tuple[int, int] = (40, 36),
) -> tuple[list[str], list[int]]:
    paths: list[str] = []
    labels: list[int] = []
    for label in range(3):
        for sample in range(samples_per_class):
            image = Image.new(
                "RGB",
                size,
                (
                    (label * 61 + sample * 7) % 255,
                    (label * 37 + sample * 11) % 255,
                    (label * 83 + sample * 13) % 255,
                ),
            )
            draw = ImageDraw.Draw(image)
            draw.rectangle(
                (2 + label, 2 + sample % 5, 15 + label, 20 + sample % 5),
                fill=(255 - label * 20, sample * 17, label * 40),
            )
            path = directory / f"class-{label}-sample-{sample}.png"
            image.save(path)
            paths.append(str(path))
            labels.append(label)
    return paths, labels


def test_image_split_is_reproducible_stratified_and_disjoint() -> None:
    labels = [label for label in range(3) for _ in range(10)]
    first = split_image_indices(
        labels,
        validation_fraction=0.2,
        test_fraction=0.2,
        seed=17,
    )
    second = split_image_indices(
        labels,
        validation_fraction=0.2,
        test_fraction=0.2,
        seed=17,
    )

    assert first == second
    train = set(first.train_indices)
    validation = set(first.validation_indices)
    test = set(first.test_indices)
    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)
    assert train | validation | test == set(range(len(labels)))
    for partition in (first.train_indices, first.validation_indices, first.test_indices):
        assert {labels[index] for index in partition} == {0, 1, 2}


def test_image_pipeline_uses_rgb_chw_and_deterministic_evaluation_transforms(tmp_path) -> None:
    image_paths, labels = make_rgb_images(tmp_path)
    transform_set = build_resnet18_image_transforms(
        weights=None,
        image_size=32,
        augment=True,
    )
    prepared = prepare_image_classification(
        image_paths,
        labels,
        transforms=transform_set,
        validation_fraction=0.2,
        test_fraction=0.2,
        split_seed=23,
    )
    loaders = prepared.create_loaders(batch_size=4, seed=29)

    train_images, train_targets = next(iter(loaders.train))
    validation_image, _ = prepared.validation_dataset[0]
    validation_image_again, _ = prepared.validation_dataset[0]
    test_images, test_targets = next(iter(loaders.test))

    assert train_images.shape == (4, 3, 32, 32)
    assert test_images.shape[1:] == (3, 32, 32)
    assert train_targets.dtype == torch.int64
    assert test_targets.dtype == torch.int64
    assert torch.isfinite(train_images).all()
    assert torch.equal(validation_image, validation_image_again)
    assert len(loaders.train_indices) + len(loaders.validation_indices) + len(
        loaders.test_indices
    ) == len(image_paths)
    assert prepared.source_sha256
    assert prepared.preprocessing.to_dict()["color_mode"] == "RGB"
    assert prepared.preprocessing.to_dict()["tensor_layout"] == "CHW"
    assert len(prepared.preprocessing.fingerprint) == 64


def test_pretrained_resnet_transform_metadata_matches_selected_weights() -> None:
    from torchvision.models import ResNet18_Weights

    weights = ResNet18_Weights.DEFAULT
    transform_set = build_resnet18_image_transforms(
        weights=weights.name,
        augment=False,
    )

    assert transform_set.contract.weights_identifier == f"ResNet18_Weights.{weights.name}"
    assert transform_set.contract.mean == tuple(float(value) for value in weights.transforms().mean)
    assert transform_set.contract.std == tuple(float(value) for value in weights.transforms().std)
    assert transform_set.train is transform_set.validation


def test_corrupt_image_fails_with_the_source_path(tmp_path) -> None:
    broken = tmp_path / "corrupt.png"
    broken.write_bytes(b"not an image")
    transforms = build_resnet18_image_transforms(
        weights=None,
        image_size=32,
        augment=False,
    )
    dataset = ImageClassificationDataset([broken], [0], transform=transforms.inference)

    with pytest.raises(ValueError, match="unable to load or transform RGB image"):
        dataset[0]


def test_image_loader_trains_the_existing_resnet_on_cpu(tmp_path) -> None:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        image_paths, labels = make_rgb_images(tmp_path, samples_per_class=4)
        transform_set = build_resnet18_image_transforms(
            weights=None,
            image_size=32,
            augment=False,
        )
        prepared = prepare_image_classification(
            image_paths,
            labels,
            transforms=transform_set,
            validation_fraction=0.25,
            test_fraction=0.25,
            split_seed=31,
        )
        loaders = prepared.create_loaders(batch_size=3, seed=37)
        model = ResNet18Classifier(num_classes=3, pretrained=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        trainer = Trainer(
            model,
            optimizer,
            torch.nn.CrossEntropyLoss(),
            device="cpu",
        )

        train_metrics = trainer.train_epoch(loaders.train)
        validation_metrics = trainer.evaluate(loaders.validation)
        test_metrics = trainer.evaluate(loaders.test)

        assert model.weights_identifier is None
        assert train_metrics.samples == loaders.train_samples
        assert validation_metrics.samples == loaders.validation_samples
        assert test_metrics.samples == loaders.test_samples
        assert validation_metrics.accuracy is not None
        assert test_metrics.accuracy is not None
    finally:
        torch.set_num_threads(previous_threads)
