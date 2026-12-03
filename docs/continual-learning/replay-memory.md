# Reservoir Replay Memory

## Purpose

`ReservoirReplayBuffer` maintains a fixed-size sample of a stream without needing to know the stream length in advance. It implements reservoir sampling (Algorithm R): after observing t samples, each observed sample has the same probability of being retained in the capacity-limited reservoir.

## Contract

- Capacity must be positive and is a strict upper bound on retained samples.
- Inputs may be one feature tensor or a mapping of named tensors; every input tensor and the targets must share the same leading batch dimension.
- All retained samples must preserve the same input structure, per-sample shapes, and dtypes.
- Samples are detached and copied to CPU memory.
- Feature and target pairs are replaced together.
- Sampling is without replacement and returns at most the number of retained examples.
- A dedicated Python random generator makes buffer behavior reproducible from its state.

The buffer currently assumes that all samples added to it share a compatible shape and dtype so they can be stacked into a batch. It does not rebalance by class; a reservoir sample is not a class-balanced memory.

## State and recovery

`state_dict()` captures the buffer capacity, observation count, retained tensor samples, and random state. The state can be placed in checkpoint metadata and restored after model checkpoint loading:

```python
memory_state = replay_buffer.state_dict()
save_checkpoint(
    "artifacts/latest.pt",
    model=model,
    optimizer=optimizer,
    epoch=epoch,
    metadata={"replay_buffer": memory_state},
)

loaded = load_checkpoint(
    "artifacts/latest.pt",
    model=model,
    optimizer=optimizer,
)
replay_buffer.load_state_dict(loaded.metadata["replay_buffer"])
```

The checkpoint loader uses restricted weights-only loading. Keep checkpoint metadata to tensors and primitive container/scalar values. Only load checkpoint files from trusted sources.

## Limitations

The buffer is an in-memory utility, not a durable storage engine. It does not provide compression, distributed coordination, per-class quotas, privacy filtering, or automated data-retention policies. Those concerns require explicit domain-specific decisions before use in a production data governance environment.
