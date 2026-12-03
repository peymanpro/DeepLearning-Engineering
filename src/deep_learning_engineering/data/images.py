"""TorchVision-backed image datasets, preprocessing contracts, and reproducible splits."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True, slots=True)
class ImagePreprocessingContract:
    """JSON-only description of the image transform expected by a model artifact."""

    schema_version: int
    color_mode: str
    tensor_layout: str
    input_range: str
    crop_size: tuple[int, int]
    resize_size: tuple[int, int]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    interpolation: str
    weights_identifier: str | None

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported image preprocessing contract version")
        if self.color_mode != "RGB" or self.tensor_layout != "CHW":
            raise ValueError("image contract must use RGB color and CHW tensor layout")
        if self.input_range != "normalized":
            raise ValueError("image contract input_range must be 'normalized'")
        if any(value < 1 for value in (*self.crop_size, *self.resize_size)):
            raise ValueError("crop_size and resize_size must contain positive dimensions")
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("mean and std must contain one value per RGB channel")
        if any(not math.isfinite(value) for value in (*self.mean, *self.std)):
            raise ValueError("normalization values must be finite")
        if any(value <= 0.0 for value in self.std):
            raise ValueError("normalization standard deviations must be positive")
        if not self.interpolation:
            raise ValueError("interpolation must not be empty")

    def to_dict(self) -> dict[str, Any]:
        """Return portable JSON-compatible preprocessing metadata."""

        return {
            "schema_version": self.schema_version,
            "color_mode": self.color_mode,
            "tensor_layout": self.tensor_layout,
            "input_range": self.input_range,
            "crop_size": list(self.crop_size),
            "resize_size": list(self.resize_size),
            "mean": list(self.mean),
            "std": list(self.std),
            "interpolation": self.interpolation,
            "weights_identifier": self.weights_identifier,
        }

    @property
    def fingerprint(self) -> str:
        """Fingerprint the canonical preprocessing contract."""

        import json

        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ImageTransformSet:
    """Separate transform functions for training, validation, test, and inference."""

    train: Callable[[Any], Tensor]
    validation: Callable[[Any], Tensor]
    test: Callable[[Any], Tensor]
    inference: Callable[[Any], Tensor]
    contract: ImagePreprocessingContract


def _pair(value: int | Sequence[int], *, name: str) -> tuple[int, int]:
    if isinstance(value, bool):
        raise ValueError(f"{name} must use integer dimensions, not booleans")
    if isinstance(value, int):
        result = (value, value)
    else:
        normalized = tuple(int(item) for item in value)
        if any(isinstance(item, bool) for item in value):
            raise ValueError(f"{name} must use integer dimensions, not booleans")
        if len(normalized) == 1:
            result = (normalized[0], normalized[0])
        elif len(normalized) == 2:
            result = (normalized[0], normalized[1])
        else:
            raise ValueError(f"{name} must be an integer or one/two dimensions")
    if any(item < 1 for item in result):
        raise ValueError(f"{name} dimensions must be positive")
    return result


def build_resnet18_image_transforms(
    *,
    weights: str | None = None,
    image_size: int | None = None,
    augment: bool = True,
    horizontal_flip: bool = True,
) -> ImageTransformSet:
    """Build matching image transforms for ResNet-18 training and inference.

    Pass `weights="DEFAULT"` or a TorchVision ResNet18_Weights member name
    when the model uses that pretrained weight set. Validation, test, and
    inference then use the exact weight-provided preprocessing preset. When
    weights is None, ImageNet RGB normalization is used without downloading
    model weights; this is appropriate for a randomly initialized ResNet or
    an explicitly ImageNet-normalized training configuration.
    """

    try:
        from torchvision import transforms
        from torchvision.models import ResNet18_Weights
        from torchvision.transforms import InterpolationMode
    except ImportError as error:
        raise ImportError(
            "Image transforms require the optional 'vision' extra; "
            "install deep-learning-engineering[vision]."
        ) from error

    selected_weights = None
    if weights is not None:
        try:
            if weights == "DEFAULT":
                selected_weights = ResNet18_Weights.DEFAULT
            else:
                selected_weights = ResNet18_Weights[weights]
        except KeyError as error:
            available = ", ".join(member.name for member in ResNet18_Weights)
            raise ValueError(
                f"unknown ResNet18 weights {weights!r}; choose from DEFAULT or: {available}"
            ) from error

    if selected_weights is not None:
        evaluation_preset = selected_weights.transforms()
        crop_size = _pair(evaluation_preset.crop_size, name="weight crop_size")
        resize_size = _pair(evaluation_preset.resize_size, name="weight resize_size")
        if image_size is not None and _pair(image_size, name="image_size") != crop_size:
            raise ValueError("image_size must match the selected pretrained weights' crop size")
        mean_values = tuple(float(value) for value in evaluation_preset.mean)
        std_values = tuple(float(value) for value in evaluation_preset.std)
        if len(mean_values) != 3 or len(std_values) != 3:
            raise ValueError("the selected ResNet-18 weight preset must define RGB normalization")
        mean = (mean_values[0], mean_values[1], mean_values[2])
        std = (std_values[0], std_values[1], std_values[2])
        interpolation = evaluation_preset.interpolation
        evaluation_transform: Callable[[Any], Tensor] = evaluation_preset
        weights_identifier = f"ResNet18_Weights.{selected_weights.name}"
    else:
        crop_size = _pair(224 if image_size is None else image_size, name="image_size")
        resize_size = (
            max(crop_size[0], int(math.ceil(crop_size[0] * (256.0 / 224.0)))),
            max(crop_size[1], int(math.ceil(crop_size[1] * (256.0 / 224.0)))),
        )
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        interpolation = InterpolationMode.BILINEAR
        evaluation_transform = transforms.Compose(
            [
                transforms.Resize(resize_size, interpolation=interpolation),
                transforms.CenterCrop(crop_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        weights_identifier = None

    if augment:
        train_operations: list[Any] = [
            transforms.RandomResizedCrop(crop_size, interpolation=interpolation),
        ]
        if horizontal_flip:
            train_operations.append(transforms.RandomHorizontalFlip(p=0.5))
        train_operations.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        train_transform = transforms.Compose(train_operations)
    else:
        train_transform = evaluation_transform

    contract = ImagePreprocessingContract(
        schema_version=1,
        color_mode="RGB",
        tensor_layout="CHW",
        input_range="normalized",
        crop_size=crop_size,
        resize_size=resize_size,
        mean=mean,
        std=std,
        interpolation=str(interpolation),
        weights_identifier=weights_identifier,
    )
    return ImageTransformSet(
        train=train_transform,
        validation=evaluation_transform,
        test=evaluation_transform,
        inference=evaluation_transform,
        contract=contract,
    )


class ImageClassificationDataset(Dataset[tuple[Tensor, Tensor]]):
    """File-backed RGB image dataset with explicit transform and label contracts."""

    def __init__(
        self,
        image_paths: Sequence[str | Path],
        labels: Sequence[int],
        *,
        transform: Callable[[Any], Tensor],
    ) -> None:
        if len(image_paths) != len(labels):
            raise ValueError("image_paths and labels must have the same number of samples")
        if len(image_paths) < 1:
            raise ValueError("at least one image is required")
        if not callable(transform):
            raise TypeError("transform must be callable")

        normalized_paths: list[Path] = []
        normalized_labels: list[int] = []
        for image_path, label in zip(image_paths, labels, strict=True):
            path = Path(image_path).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"image file does not exist: {path}")
            if type(label) is not int or label < 0:
                raise ValueError("image labels must be non-negative integers")
            normalized_paths.append(path)
            normalized_labels.append(int(label))

        self.image_paths = tuple(normalized_paths)
        self.labels = torch.tensor(normalized_labels, dtype=torch.long)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        path = self.image_paths[index]
        try:
            from PIL import Image

            with Image.open(path) as source:
                image = source.convert("RGB")
                transformed = self.transform(image)
        except (OSError, ValueError) as error:
            raise ValueError(f"unable to load or transform RGB image: {path}") from error

        if not isinstance(transformed, Tensor):
            raise TypeError("image transform must return a torch.Tensor")
        if transformed.ndim != 3 or transformed.shape[0] != 3:
            raise ValueError("transformed image must have shape (3, height, width)")
        if not transformed.is_floating_point():
            raise TypeError("transformed image tensor must use a floating-point dtype")
        if transformed.device.type != "cpu":
            raise ValueError(
                "image transforms must return CPU tensors for DataLoader compatibility"
            )
        if transformed.shape[1] < 1 or transformed.shape[2] < 1:
            raise ValueError("transformed image dimensions must be non-empty")
        if not bool(torch.isfinite(transformed).all()):
            raise ValueError("transformed image must contain only finite values")
        return transformed.contiguous(), self.labels[index]


@dataclass(frozen=True, slots=True)
class ImagePartitions:
    """Disjoint source indices for stratified train, validation, and test splits."""

    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    test_indices: tuple[int, ...]


def split_image_indices(
    labels: Sequence[int],
    *,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> ImagePartitions:
    """Create reproducible, class-stratified partitions using PyTorch only."""

    if len(labels) < 3:
        raise ValueError("at least three images are required")
    if not math.isfinite(validation_fraction) or not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    if not math.isfinite(test_fraction) or not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between zero and one")
    if validation_fraction + test_fraction >= 1.0:
        raise ValueError("validation_fraction + test_fraction must be less than one")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    normalized_labels: list[int] = []
    for label in labels:
        if type(label) is not int or label < 0:
            raise ValueError("image labels must be non-negative integers")
        normalized_labels.append(int(label))
    classes = sorted(set(normalized_labels))
    if len(classes) < 2:
        raise ValueError("image classification requires at least two classes")

    generator = torch.Generator().manual_seed(seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    test_indices: list[int] = []

    for class_id in classes:
        class_indices = torch.tensor(
            [index for index, value in enumerate(normalized_labels) if value == class_id],
            dtype=torch.long,
        )
        sample_count = int(class_indices.numel())
        if sample_count < 3:
            raise ValueError(
                f"class {class_id} needs at least three samples for train/validation/test"
            )
        shuffled = class_indices[torch.randperm(sample_count, generator=generator)]
        test_count = max(int(math.ceil(sample_count * test_fraction)), 1)
        validation_count = max(int(math.ceil(sample_count * validation_fraction)), 1)
        if test_count + validation_count >= sample_count:
            raise ValueError(
                f"class {class_id} does not have enough samples for non-empty three-way splits"
            )
        train_end = sample_count - test_count - validation_count
        train_indices.extend(int(value) for value in shuffled[:train_end])
        validation_indices.extend(
            int(value)
            for value in shuffled[
                sample_count - test_count - validation_count : sample_count - test_count
            ]
        )
        test_indices.extend(int(value) for value in shuffled[sample_count - test_count :])

    return ImagePartitions(
        train_indices=tuple(sorted(train_indices)),
        validation_indices=tuple(sorted(validation_indices)),
        test_indices=tuple(sorted(test_indices)),
    )


@dataclass(slots=True)
class ImageDataLoaders:
    """Image train/validation/test loaders and exact source partition indices."""

    train: DataLoader[tuple[Tensor, Tensor]]
    validation: DataLoader[tuple[Tensor, Tensor]]
    test: DataLoader[tuple[Tensor, Tensor]]
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    test_indices: tuple[int, ...]

    @property
    def train_samples(self) -> int:
        return len(self.train_indices)

    @property
    def validation_samples(self) -> int:
        return len(self.validation_indices)

    @property
    def test_samples(self) -> int:
        return len(self.test_indices)


@dataclass(slots=True)
class PreparedImageClassification:
    """Three-way image datasets plus the preprocessing and provenance contract."""

    train_dataset: ImageClassificationDataset
    validation_dataset: ImageClassificationDataset
    test_dataset: ImageClassificationDataset
    split: ImagePartitions
    preprocessing: ImagePreprocessingContract
    source_sha256: str

    def create_loaders(
        self,
        *,
        batch_size: int,
        seed: int = 42,
        num_workers: int = 0,
    ) -> ImageDataLoaders:
        """Build train-shuffled and deterministic evaluation DataLoaders."""

        if batch_size < 1:
            raise ValueError("batch_size must be greater than zero")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        if num_workers < 0:
            raise ValueError("num_workers must be non-negative")

        generator = torch.Generator().manual_seed(seed)
        return ImageDataLoaders(
            train=DataLoader(
                self.train_dataset,
                batch_size=batch_size,
                shuffle=True,
                generator=generator,
                num_workers=num_workers,
                drop_last=False,
            ),
            validation=DataLoader(
                self.validation_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                drop_last=False,
            ),
            test=DataLoader(
                self.test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                drop_last=False,
            ),
            train_indices=self.split.train_indices,
            validation_indices=self.split.validation_indices,
            test_indices=self.split.test_indices,
        )


def _fingerprint_image_manifest(
    image_paths: Sequence[Path],
    labels: Sequence[int],
) -> str:
    """Hash ordered image contents and labels without serializing image objects."""

    digest = hashlib.sha256()
    for path, label in zip(image_paths, labels, strict=True):
        digest.update(str(label).encode("ascii"))
        digest.update(b"\0")
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def prepare_image_classification(
    image_paths: Sequence[str | Path],
    labels: Sequence[int],
    *,
    transforms: ImageTransformSet | None = None,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    split_seed: int = 42,
    fingerprint_contents: bool = True,
) -> PreparedImageClassification:
    """Build leakage-aware RGB datasets with train-only augmentation.

    Image files are split before dataset construction. The train dataset uses
    stochastic augmentation; validation, test, and inference use deterministic
    evaluation preprocessing. The source fingerprint is content-based by
    default and may be disabled for very large datasets when an external
    immutable dataset version is recorded by the caller.
    """

    if len(image_paths) != len(labels):
        raise ValueError("image_paths and labels must have the same number of samples")
    if len(image_paths) < 3:
        raise ValueError("at least three images are required")
    transform_set = transforms or build_resnet18_image_transforms(weights=None)
    split = split_image_indices(
        labels,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=split_seed,
    )
    paths = tuple(Path(value).expanduser() for value in image_paths)
    if any(not path.is_file() for path in paths):
        missing = [str(path) for path in paths if not path.is_file()]
        raise FileNotFoundError(f"image files are missing: {missing[:5]}")

    label_values = tuple(int(value) for value in labels)
    if fingerprint_contents:
        fingerprint = _fingerprint_image_manifest(paths, label_values)
    else:
        digest = hashlib.sha256()
        for path, label in zip(paths, label_values, strict=True):
            stat = path.stat()
            digest.update(path.name.encode("utf-8"))
            digest.update(str((stat.st_size, stat.st_mtime_ns, label)).encode("ascii"))
        fingerprint = digest.hexdigest()

    def subset(
        indices: Sequence[int],
        transform: Callable[[Any], Tensor],
    ) -> ImageClassificationDataset:
        return ImageClassificationDataset(
            [paths[index] for index in indices],
            [label_values[index] for index in indices],
            transform=transform,
        )

    return PreparedImageClassification(
        train_dataset=subset(split.train_indices, transform_set.train),
        validation_dataset=subset(split.validation_indices, transform_set.validation),
        test_dataset=subset(split.test_indices, transform_set.test),
        split=split,
        preprocessing=transform_set.contract,
        source_sha256=fingerprint,
    )
