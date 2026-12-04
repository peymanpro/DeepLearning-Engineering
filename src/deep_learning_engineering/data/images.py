"""TorchVision-backed image datasets, preprocessing contracts, and reproducible splits."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from numbers import Integral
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


def _normalize_image_labels(labels: Sequence[object]) -> tuple[int, ...]:
    """Validate non-negative integral labels and normalize them to Python ints.

    NumPy integer scalars are accepted so callers can pass labels produced by
    common array and tabular data pipelines. Booleans and floating-point values
    are rejected even when they can be coerced to integers.
    """

    normalized: list[int] = []
    for label in labels:
        if isinstance(label, bool) or not isinstance(label, Integral):
            raise ValueError("image labels must be non-negative integers")
        normalized_label = int(label)
        if normalized_label < 0:
            raise ValueError("image labels must be non-negative integers")
        normalized.append(normalized_label)
    return tuple(normalized)


def split_image_indices(
    labels: Sequence[int],
    *,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
    groups: Sequence[Hashable] | None = None,
) -> ImagePartitions:
    """Create deterministic class-stratified splits, optionally keeping groups intact.

    When the groups argument is provided, all images with the same caller-supplied
    identifier remain in one partition. Group-aware partition sizes are
    approximate because groups are indivisible.
    """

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

    normalized_labels = list(_normalize_image_labels(labels))
    classes = sorted(set(normalized_labels))
    if len(classes) < 2:
        raise ValueError("image classification requires at least two classes")

    if groups is not None:
        normalized_groups = _normalize_group_ids(groups, sample_count=len(normalized_labels))
        return _split_image_indices_by_group(
            normalized_labels,
            normalized_groups,
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            seed=seed,
        )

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


def _is_missing_group_id(value: Hashable) -> bool:
    """Return whether a caller-supplied group identifier is a missing scalar."""

    if value is None:
        return True
    try:
        return bool(value != value)
    except (TypeError, ValueError):
        return type(value).__name__ in {"NAType", "NaTType"}


def _normalize_group_ids(
    groups: Sequence[Hashable],
    *,
    sample_count: int,
) -> tuple[Hashable, ...]:
    """Validate one non-null, hashable group identifier per source image."""

    if len(groups) != sample_count:
        raise ValueError("groups must contain exactly one identifier per image")
    normalized: list[Hashable] = []
    for index, value in enumerate(groups):
        if _is_missing_group_id(value):
            raise ValueError(f"group identifier at image index {index} must not be null")
        try:
            hash(value)
        except TypeError as error:
            raise ValueError(f"group identifier at image index {index} must be hashable") from error
        normalized.append(value)
    return tuple(normalized)


def _split_image_indices_by_group(
    labels: Sequence[int],
    groups: Sequence[Hashable],
    *,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> ImagePartitions:
    """Assign whole groups with deterministic, class-complete three-way splits.

    A bounded multi-start greedy search balances partition sizes and per-class
    counts while ensuring that every class can still reach every partition.
    """

    group_samples: dict[Hashable, list[int]] = {}
    for sample_index, group_id in enumerate(groups):
        group_samples.setdefault(group_id, []).append(sample_index)

    group_ids = list(group_samples)
    group_label_counts: list[dict[int, int]] = []
    group_classes: list[set[int]] = []
    for group_id in group_ids:
        counts: dict[int, int] = {}
        for sample_index in group_samples[group_id]:
            class_id = labels[sample_index]
            counts[class_id] = counts.get(class_id, 0) + 1
        group_label_counts.append(counts)
        group_classes.append(set(counts))

    classes = sorted(set(labels))
    class_group_counts = {
        class_id: sum(class_id in group for group in group_classes) for class_id in classes
    }
    insufficient = {class_id: count for class_id, count in class_group_counts.items() if count < 3}
    if insufficient:
        details = ", ".join(
            f"class {class_id}: {count} groups" for class_id, count in sorted(insufficient.items())
        )
        raise ValueError(
            "group-aware image splitting requires every class in at least three distinct "
            f"groups; found {details}"
        )

    fractions = (1.0 - validation_fraction - test_fraction, validation_fraction, test_fraction)
    total_samples = len(labels)
    class_sample_counts = {
        class_id: sum(label == class_id for label in labels) for class_id in classes
    }
    target_sizes = [total_samples * fraction for fraction in fractions]
    target_class_counts = [
        {class_id: class_sample_counts[class_id] * fraction for class_id in classes}
        for fraction in fractions
    ]

    generator = torch.Generator().manual_seed(seed)
    best_assignment: list[int] | None = None
    best_score = math.inf

    for _ in range(32):
        randomized_groups = torch.randperm(len(group_ids), generator=generator).tolist()
        random_rank = [0] * len(group_ids)
        for rank, group_index in enumerate(randomized_groups):
            random_rank[group_index] = rank

        group_order = sorted(
            range(len(group_ids)),
            key=lambda group_index: (
                -sum(1.0 / class_group_counts[class_id] for class_id in group_classes[group_index]),
                -len(group_samples[group_ids[group_index]]),
                random_rank[group_index],
            ),
        )
        partition_order = torch.randperm(3, generator=generator).tolist()
        partition_rank = {
            partition_index: rank for rank, partition_index in enumerate(partition_order)
        }

        assigned_sizes = [0, 0, 0]
        assigned_class_counts = [{class_id: 0 for class_id in classes} for _ in range(3)]
        assigned_group_counts = [0, 0, 0]
        assignment = [-1] * len(group_ids)
        remaining_group_counts = class_group_counts.copy()
        remaining_class_samples = class_sample_counts.copy()
        remaining_samples = total_samples
        valid = True

        for group_index in group_order:
            counts = group_label_counts[group_index]
            group_size = len(group_samples[group_ids[group_index]])
            for class_id, count in counts.items():
                remaining_group_counts[class_id] -= 1
                remaining_class_samples[class_id] -= count
            remaining_samples -= group_size

            candidates: list[tuple[float, int, int]] = []
            for candidate_partition in partition_order:
                feasible = True
                for class_id in classes:
                    missing_partitions = sum(
                        assigned_class_counts[partition_index][class_id]
                        + (counts.get(class_id, 0) if partition_index == candidate_partition else 0)
                        == 0
                        for partition_index in range(3)
                    )
                    if remaining_group_counts[class_id] < missing_partitions:
                        feasible = False
                        break
                if not feasible:
                    continue

                score = 0.0
                for partition_index in range(3):
                    projected_size = (
                        assigned_sizes[partition_index]
                        + (group_size if partition_index == candidate_partition else 0)
                        + fractions[partition_index] * remaining_samples
                    )
                    size_scale = max(target_sizes[partition_index], 1.0)
                    score += ((projected_size - target_sizes[partition_index]) / size_scale) ** 2

                    for class_id in classes:
                        projected_class_count = (
                            assigned_class_counts[partition_index][class_id]
                            + (
                                counts.get(class_id, 0)
                                if partition_index == candidate_partition
                                else 0
                            )
                            + fractions[partition_index] * remaining_class_samples[class_id]
                        )
                        class_target = target_class_counts[partition_index][class_id]
                        class_scale = max(class_target, 1.0)
                        score += ((projected_class_count - class_target) / class_scale) ** 2

                candidates.append((score, partition_rank[candidate_partition], candidate_partition))

            if not candidates:
                valid = False
                break

            _, _, selected_partition = min(candidates)
            assignment[group_index] = selected_partition
            assigned_sizes[selected_partition] += group_size
            assigned_group_counts[selected_partition] += 1
            for class_id, count in counts.items():
                assigned_class_counts[selected_partition][class_id] += count

        if not valid or any(count == 0 for count in assigned_group_counts):
            continue
        if any(
            assigned_class_counts[partition_index][class_id] == 0
            for partition_index in range(3)
            for class_id in classes
        ):
            continue

        final_score = 0.0
        for partition_index in range(3):
            size_scale = max(target_sizes[partition_index], 1.0)
            final_score += (
                (assigned_sizes[partition_index] - target_sizes[partition_index]) / size_scale
            ) ** 2
            for class_id in classes:
                target = target_class_counts[partition_index][class_id]
                final_score += (
                    (assigned_class_counts[partition_index][class_id] - target) / max(target, 1.0)
                ) ** 2

        if final_score < best_score:
            best_score = final_score
            best_assignment = assignment

    if best_assignment is None:
        raise ValueError(
            "unable to create class-complete group-aware train/validation/test partitions; "
            "verify that each class occurs in at least three independent groups and that "
            "the group composition permits all three partitions"
        )

    partition_indices: list[list[int]] = [[], [], []]
    for group_index, partition_index in enumerate(best_assignment):
        partition_indices[partition_index].extend(group_samples[group_ids[group_index]])

    return ImagePartitions(
        train_indices=tuple(sorted(partition_indices[0])),
        validation_indices=tuple(sorted(partition_indices[1])),
        test_indices=tuple(sorted(partition_indices[2])),
    )


def find_exact_duplicate_groups(
    image_paths: Sequence[str | Path],
) -> tuple[tuple[int, ...], ...]:
    """Find byte-identical image files and return their source-index groups.

    Files are hashed incrementally with SHA-256. This detects identical file
    bytes only; it does not detect visually similar or re-encoded images.
    """

    digest_indices: dict[str, list[int]] = {}
    for index, raw_path in enumerate(image_paths):
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"image file does not exist: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
        digest_indices.setdefault(digest.hexdigest(), []).append(index)

    duplicate_groups = [tuple(indices) for indices in digest_indices.values() if len(indices) > 1]
    return tuple(sorted(duplicate_groups, key=lambda group: group[0]))


def _merge_image_group_constraints(
    labels: Sequence[int],
    groups: Sequence[Hashable] | None,
    duplicate_groups: Sequence[Sequence[int]],
) -> tuple[int, ...]:
    """Combine caller groups and exact-duplicate links into disjoint components."""

    sample_count = len(labels)
    parent = list(range(sample_count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root == second_root:
            return
        if first_root > second_root:
            first_root, second_root = second_root, first_root
        parent[second_root] = first_root

    if groups is not None:
        normalized_groups = _normalize_group_ids(groups, sample_count=sample_count)
        first_by_group: dict[Hashable, int] = {}
        for index, group_id in enumerate(normalized_groups):
            previous = first_by_group.setdefault(group_id, index)
            union(previous, index)

    for duplicate_group in duplicate_groups:
        indices = tuple(duplicate_group)
        if len(indices) < 2:
            continue
        if any(index < 0 or index >= sample_count for index in indices):
            raise ValueError("exact-duplicate group contains an invalid source index")
        duplicate_labels = {labels[index] for index in indices}
        if len(duplicate_labels) > 1:
            raise ValueError(
                "byte-identical images have conflicting class labels; resolve the label "
                "inconsistency before preventing exact-duplicate leakage"
            )
        first = indices[0]
        for index in indices[1:]:
            union(first, index)

    return tuple(find(index) for index in range(sample_count))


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
    groups: Sequence[Hashable] | None = None,
    prevent_exact_duplicates: bool = False,
    fingerprint_contents: bool = True,
) -> PreparedImageClassification:
    """Build leakage-aware RGB datasets with train-only augmentation.

    Caller-supplied groups are kept intact across partitions. When
    prevent_exact_duplicates is enabled, byte-identical files are also
    linked into indivisible groups before splitting. The source fingerprint
    remains content-based by default.
    """

    if len(image_paths) != len(labels):
        raise ValueError("image_paths and labels must have the same number of samples")
    if len(image_paths) < 3:
        raise ValueError("at least three images are required")
    if type(prevent_exact_duplicates) is not bool:
        raise TypeError("prevent_exact_duplicates must be a boolean")
    transform_set = transforms or build_resnet18_image_transforms(weights=None)
    paths = tuple(Path(value).expanduser() for value in image_paths)
    if any(not path.is_file() for path in paths):
        missing = [str(path) for path in paths if not path.is_file()]
        raise FileNotFoundError(f"image files are missing: {missing[:5]}")

    label_values = _normalize_image_labels(labels)
    duplicate_groups = find_exact_duplicate_groups(paths) if prevent_exact_duplicates else ()
    combined_groups = (
        _merge_image_group_constraints(label_values, groups, duplicate_groups)
        if groups is not None or prevent_exact_duplicates
        else None
    )
    split = split_image_indices(
        label_values,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=split_seed,
        groups=combined_groups,
    )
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
