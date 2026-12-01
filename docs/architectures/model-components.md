# Model Components

## MLP classifier

MLPClassifier is a compact tabular/vector classifier built with torch.nn.Linear, GELU, and optional dropout. It returns logits; pass those logits to a suitable loss such as torch.nn.CrossEntropyLoss without applying softmax first.

## Recurrent sequence classifier

RecurrentSequenceClassifier wraps PyTorch's native GRU or LSTM layers. Input layout is batch-first: (batch, time, features). When sequence lengths are provided, it uses pack_padded_sequence so padded suffix timesteps do not influence the final hidden representation.

```python
from deep_learning_engineering.models import RecurrentSequenceClassifier

model = RecurrentSequenceClassifier(
    input_size=24,
    hidden_size=128,
    num_classes=5,
    cell="gru",
    num_layers=2,
    bidirectional=True,
    dropout=0.15,
)
logits = model(batch_sequences, lengths=batch_lengths)
```

Lengths must be integer values between one and the padded sequence length. The classifier concatenates final forward and backward hidden states when bidirectional. It does not infer sequence masks or perform token-level output; use a different architecture when those requirements apply.

## Transformer sequence classifier

TransformerSequenceClassifier wraps PyTorch's TransformerEncoder with a trainable position embedding, a key-padding mask for padded batches, and masked mean pooling over valid output positions. It is a bidirectional sequence classifier (not an autoregressive decoder); it does not apply a causal mask.

```python
from deep_learning_engineering.models import TransformerSequenceClassifier

model = TransformerSequenceClassifier(
    input_size=24,
    model_dim=128,
    num_heads=4,
    num_layers=3,
    num_classes=5,
    dropout=0.1,
)
logits = model(batch_sequences, lengths=batch_lengths)
```

The model dimension must be divisible by the number of attention heads. Sequence length is bounded by the configured position-embedding capacity. For padded batches, pass integer lengths; without lengths, all time positions are treated as valid.

## ResNet-18 image classifier

ResNet18Classifier delegates the backbone architecture to TorchVision. The optional vision extra supplies TorchVision; install a platform-matched build with PyTorch. The CPU CI job installs both from the official CPU wheel index.

```python
from deep_learning_engineering.models import ResNet18Classifier

model = ResNet18Classifier(
    num_classes=10,
    pretrained=True,
    freeze_backbone=True,
)
```

Pretrained weights are downloaded by TorchVision if not already cached. RGB input must use NCHW layout, and preprocessing should follow the selected weights' metadata (resize/crop and normalization). The wrapper deliberately does not silently resize or normalize user images. When freeze_backbone=True, only the replacement classification head is trainable.

## Model design boundaries

These wrappers expose model components, not complete image/text ingestion pipelines. The caller owns data transforms, split policy, augmentation, class mapping, artifact metadata, and evaluation protocol. Architecture variants beyond these baselines should be added when a concrete task or research comparison justifies them.