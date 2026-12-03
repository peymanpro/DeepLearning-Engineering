# Image Data Engineering

## Scope and dependencies

The image pipeline is an optional TorchVision integration. Install it with:

```bash
python -m pip install -e ".[pytorch,vision,dev]"
```

The reusable package core does not import TorchVision or Pillow until an image transform or image sample is requested. The current pipeline targets map-style RGB image classification datasets backed by local files. It is not a distributed image store, a video decoder, or a general image annotation platform.

## Dataset contract

`ImageClassificationDataset` accepts an ordered sequence of image paths, integer class labels, and an explicit transform. On access, each file is opened with Pillow, converted to RGB, transformed, and checked for:

- Tensor layout `(3, height, width)`.
- Floating-point dtype.
- Non-empty spatial dimensions.
- Finite pixel values.

A corrupt or unreadable image raises a `ValueError` that identifies the offending source path. Missing files and invalid labels are rejected at dataset construction. DataLoader batches preserve int64 class labels. The pipeline does not silently drop corrupt images or infer labels from filenames.

## Preprocessing contract and pretrained weights

`build_resnet18_image_transforms` returns separate `train`, `validation`, `test`, and `inference` transforms with a JSON-only `ImagePreprocessingContract`.

For a randomly initialized ResNet-18, the default configuration uses ImageNet RGB normalization, resize, and center crop. The training transform adds stochastic random-resized cropping and optional horizontal flipping. Validation, test, and inference use deterministic resize/center-crop/normalization.

When using pretrained ResNet-18 weights, pass the exact TorchVision weight enum name, for example `weights="DEFAULT"`. The pipeline obtains the corresponding official weights preset and uses its evaluation transform without reimplementing the mean, standard deviation, resize, crop, or interpolation values. The training transform uses the same normalization and target crop size while adding training-only augmentation. It does not download the weights file; constructing a model with `pretrained=True` is a separate model-loading action.

```python
from deep_learning_engineering.data import build_resnet18_image_transforms
from deep_learning_engineering.models import ResNet18Classifier

# Random initialization; no model weights are downloaded.
transforms = build_resnet18_image_transforms(weights=None, image_size=224)
model = ResNet18Classifier(num_classes=5, pretrained=False)

# For the official pretrained DEFAULT weights, use the matching contract:
pretrained_transforms = build_resnet18_image_transforms(weights="DEFAULT")
pretrained_model = ResNet18Classifier(num_classes=5, pretrained=True)
assert (
    pretrained_transforms.contract.weights_identifier
    == f"ResNet18_Weights.{pretrained_model.weights_identifier}"
)
```

Store `transforms.contract.to_dict()` and its fingerprint in the model artifact metadata. The contract records the color mode, channel order, normalized input range, crop/resize size, interpolation, normalization constants, and pretrained weight identifier. An inference service should reject incompatible preprocessing metadata rather than guessing.

## Deterministic train/validation/test partitions

`split_image_indices` performs a seeded, class-stratified split using PyTorch generators only. Each class must have enough source images to contribute at least one sample to each partition. Fractions are applied independently to each class and are rounded up for validation and test. This preserves class representation but can cause realized partition sizes to differ slightly from the requested global fractions.

`prepare_image_classification` creates three datasets with:
- Training-only stochastic augmentation for the train partition.
- Deterministic evaluation preprocessing for validation.
- Deterministic evaluation preprocessing for test.
- The same deterministic evaluation preprocessing for inference.

The default source fingerprint hashes each image file's content together with its label in source order. This can add I/O for large datasets; set `fingerprint_contents=False` only when an immutable external dataset version or content digest is recorded elsewhere.

## Group-aware splits and exact duplicates

`split_image_indices` and `prepare_image_classification` accept an optional `groups` sequence with one non-null, hashable identifier per image. All images sharing an identifier are assigned to the same partition. The caller defines the meaning of the identifier; it can represent a subject, acquisition session, source study, or another leakage boundary. The library does not infer identity or session relationships from image content or filenames.

Group-aware splitting is deterministic for a fixed input and seed. It uses a bounded search to balance partition sizes and class counts while requiring every class to occur in train, validation, and test. Because groups are indivisible, requested fractions are approximate and realized sizes can differ. Every class must occur in at least three independent groups; group compositions that cannot satisfy class coverage produce a clear error rather than silently splitting a group.

For byte-identical files, use `find_exact_duplicate_groups(image_paths)` to obtain duplicate clusters as source indices, or set `prevent_exact_duplicates=True` in `prepare_image_classification`. Exact duplicate constraints are combined with caller-supplied groups, including transitive overlaps. When identical file bytes have conflicting class labels, preparation fails with an explicit label-consistency error.

This is exact **file-byte** duplicate detection using incremental SHA-256 hashing. It does not identify near-duplicates, visually equivalent images encoded differently, resized/cropped variants, or semantically related images. Near-duplicate detection requires a separately selected and validated policy (for example perceptual similarity thresholds or domain-specific embeddings); it is not claimed to be solved here.

Example:

```python
prepared = prepare_image_classification(
    image_paths,
    labels,
    transforms=transforms,
    groups=subject_or_session_ids,
    prevent_exact_duplicates=True,
    validation_fraction=0.15,
    test_fraction=0.15,
    split_seed=42,
)
```
## End-to-end example

```python
from pathlib import Path

import torch

from deep_learning_engineering.data import (
    build_resnet18_image_transforms,
    prepare_image_classification,
)
from deep_learning_engineering.models import ResNet18Classifier
from deep_learning_engineering.training import Trainer

image_paths: list[Path] = [...]
labels: list[int] = [...]

transforms = build_resnet18_image_transforms(
    weights=None,
    image_size=224,
    augment=True,
)
prepared = prepare_image_classification(
    image_paths,
    labels,
    transforms=transforms,
    validation_fraction=0.15,
    test_fraction=0.15,
    split_seed=42,
)
loaders = prepared.create_loaders(batch_size=32, seed=43)

model = ResNet18Classifier(num_classes=len(set(labels)), pretrained=False)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(), device="cpu")

history = trainer.fit(loaders.train, loaders.validation, epochs=5)
test_metrics = trainer.evaluate(loaders.test)
```

The final test partition is not passed to `Trainer.fit`. It must not be used for checkpoint selection, hyperparameter tuning, threshold selection, or training-time decisions.

## Limitations

- The pipeline assumes one integer class label per image and RGB inputs.
- Augmentation is intentionally modest and should be chosen for the target domain; horizontal flipping is not valid for every image problem.
- The default preprocessing contract is specific to ResNet-18 ImageNet-style normalization and crop behavior. Other architectures or pretrained weight sets require their own explicit contracts.
- The content fingerprint is deterministic for the ordered list of file contents and labels; it is not a substitute for an externally versioned dataset release.
- Group-aware splitting depends on trustworthy group identifiers supplied by the caller and may produce approximate partition fractions.
- Exact duplicate detection compares file bytes only; near-duplicate and semantic leakage checks remain domain-specific.
- The API does not include remote object storage, concurrent decode services, multi-label targets, segmentation masks, detection boxes, or video frames.
- Image model serving must preserve this preprocessing contract with the model artifact. The current generic FastAPI tensor adapter still accepts tabular feature arrays only; a dedicated image request endpoint remains separate deployment work.
