# Split-MNIST Five-Seed Class-Incremental Benchmark

**Execution status:** Completed on real MNIST data. The benchmark finished at 2026-12-03 23:34:08 UTC (2026-12-04 in the repository owner's local time zone).

## Reproduction protocol

| Property | Value |
|---|---|
| Dataset | MNIST |
| Dataset provider | TorchVision MNIST |
| Source training samples | 60,000 |
| Official test samples | 10,000 |
| Input | 1 × 28 × 28 grayscale image, flattened to 784 features |
| Task stream | (0,1), (2,3), (4,5), (6,7), (8,9) |
| Evaluation setting | Class-incremental |
| Output | One shared ten-class head; global digit labels; no task identity at inference |
| Run seeds | 11, 22, 33, 44, 55 |
| Partition protocol | Protocol A: fixed train/validation partitions, split_seed=42 |
| Validation fraction | 10% of the MNIST training partition, per class/task construction |
| Model | MLPClassifier, hidden dimensions [256, 128], dropout 0.1 |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.0001 |
| Epoch budget | 3 epochs per task |
| Batch size | 128 |
| Device / precision | CPU / FP32 |
| Replay capacity | 500 examples, Algorithm R |
| EWC | Separate per-task diagonal empirical-Fisher constraints; strength 10; maximum 256 Fisher samples per completed task |

The dataset and task partition were constructed once and reused for all five seeds and all three strategies. The run seeds therefore vary model initialization and training/DataLoader/replay randomness while keeping data partitions and task order paired across strategies. The protocol measures run-to-run training variability conditional on one fixed partition; it does not measure uncertainty from choosing a different train/validation partition.

The official MNIST test subsets are used for initial baselines and the stage-by-task accuracy matrix. Test metrics are reported only; they are not used to optimize weights, select checkpoints, or tune hyperparameters.

## Per-seed final average accuracy

Final average accuracy is the mean of the five task accuracies after the fifth task has completed.

| Seed | Naive | Algorithm R replay | Per-task EWC |
|---:|---:|---:|---:|
| 11 | 19.66% | 65.29% | 19.64% |
| 22 | 19.58% | 57.50% | 19.62% |
| 33 | 19.64% | 57.38% | 19.72% |
| 44 | 19.60% | 62.09% | 19.59% |
| 55 | 19.61% | 60.30% | 19.63% |

## Aggregate results

Each cell reports mean ± sample standard deviation; the 95% interval is a two-sided Student-t interval for the mean across five independent run seeds (df=4). Accuracy values are shown as percentages; other metrics use the fraction scale returned by the benchmark.

| Method | Final average accuracy (%) | BWT | FWT | Average forgetting | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Naive | 19.61 ± 0.03 [19.57, 19.65] | -0.9934 ± 0.0005 [-0.9940, -0.9928] | -0.1021 ± 0.0603 [-0.1769, -0.0273] | 0.9934 ± 0.0005 [0.9928, 0.9940] | 5.491 ± 0.047 [5.433, 5.549] |
| Algorithm R replay | 60.51 ± 3.32 [56.39, 64.64] | -0.4826 ± 0.0413 [-0.5338, -0.4314] | -0.1021 ± 0.0603 [-0.1769, -0.0273] | 0.4826 ± 0.0413 [0.4314, 0.5338] | 5.772 ± 0.081 [5.672, 5.872] |
| Per-task diagonal EWC | 19.64 ± 0.05 [19.58, 19.70] | -0.9937 ± 0.0004 [-0.9942, -0.9931] | -0.1021 ± 0.0603 [-0.1769, -0.0273] | 0.9937 ± 0.0004 [0.9931, 0.9942] | 8.024 ± 0.053 [7.958, 8.090] |

The benchmark's original JSON has null values for its optional confidence-interval fields because SciPy was not installed in the benchmark runner. The intervals above were independently calculated from the five raw per-seed observations in the downloaded JSON artifact using the two-sided Student-t distribution. The original measurements, mean, and sample standard deviation are unchanged.

FWT is identical across the three methods in this run because the future-task baseline and the fixed data protocol are shared. It should not be read as evidence that the strategies have identical forward transfer in general.

## Accuracy matrices

Each cell is mean ± sample standard deviation across seeds, in percent. Rows are the stage after training Task 1 through Task 5; columns are evaluation on Task 1 through Task 5.

### Naive sequential fine-tuning

| Stage | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 |
|---:|---:|---:|---:|---:|---:|
| 1 | 99.94 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | 0.00 ± 0.00 | 98.07 ± 0.21 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 99.70 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 4 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 99.65 ± 0.11 | 0.00 ± 0.00 |
| 5 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 98.07 ± 0.16 |

### Algorithm R reservoir replay

| Stage | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 |
|---:|---:|---:|---:|---:|---:|
| 1 | 99.94 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | 94.24 ± 0.93 | 98.25 ± 0.42 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | 89.38 ± 2.39 | 69.05 ± 4.62 | 99.72 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 4 | 88.34 ± 2.17 | 78.54 ± 2.19 | 49.30 ± 18.48 | 99.20 ± 0.13 | 0.00 ± 0.00 |
| 5 | 82.05 ± 3.65 | 55.32 ± 9.06 | 22.04 ± 6.55 | 44.67 ± 6.91 | 98.49 ± 0.19 |

### Per-task diagonal EWC

| Stage | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 |
|---:|---:|---:|---:|---:|---:|
| 1 | 99.94 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | 0.00 ± 0.00 | 98.07 ± 0.21 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 99.70 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 4 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 99.75 ± 0.10 | 0.00 ± 0.00 |
| 5 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 98.18 ± 0.24 |

The matrices show the key failure mode directly: without replay, the model retains high accuracy on the task just trained but almost completely loses earlier task accuracy by the final stage. Replay retains useful accuracy on earlier tasks, but forgetting remains especially pronounced for Tasks 3 and 4.

## Compute and memory accounting

The following counts are recorded per strategy/seed run.

| Measure | Naive | Algorithm R replay | Per-task diagonal EWC |
|---|---:|---:|---:|
| Current-task samples processed | 162,003 | 162,003 | 162,003 |
| Replay samples processed | 0 | 6,000 | 0 |
| Total samples processed | 162,003 | 168,003 | 162,003 |
| Optimizer steps | 1,272 | 1,320 | 1,272 |
| Retained replay samples | 0 | 500 | 0 |
| Replay state | 0 bytes | 1,572,000 bytes (1.50 MiB) | 0 bytes |
| EWC constraints | 0 | 0 | 4 |
| Fisher samples estimated | 0 | 0 | 1,024 |
| EWC state | 0 bytes | 0 bytes | 7,524,672 bytes (7.18 MiB) |

Replay adds 6,000 sample presentations and 48 optimizer steps over the naive budget, plus 1.50 MiB of retained sample state. Its mean runtime was approximately 5.1% above naive in this CPU run.

EWC estimates up to 256 Fisher samples after each of the first four tasks, retaining four separate constraints. Its mean runtime was approximately 46.1% above naive, with 7.18 MiB of EWC state. Its accuracy was effectively indistinguishable from naive under the tested settings.

## Interpretation

1. **Replay was the strongest of the three tested strategies in this configuration.** It raised final average accuracy from about 19.6% to 60.5% and reduced average forgetting from about 0.993 to 0.483. It did not solve forgetting: final accuracy on Task 3 averaged 22.04%, and on Task 4 averaged 44.67%.
2. **The tested EWC configuration did not protect earlier tasks.** With strength 10 and a maximum of 256 Fisher samples per completed task, its final average accuracy and forgetting were essentially the same as naive fine-tuning. The additional runtime and state did not produce a measurable retention gain in this experiment.
3. **This is not a general verdict on EWC.** The outcome is conditional on this MLP, task order, optimizer, three-epoch budget, Fisher sampling budget, EWC strength, and fixed partition. A follow-up should inspect the relative scale of task loss and EWC penalty and tune EWC strength/Fisher budget using validation data only, before any new test evaluation.
4. **The comparison is not compute- or memory-identical.** Replay processes more examples; EWC performs per-example Fisher estimation and retains multiple constraints. Those costs are reported rather than hidden.
5. **The confidence intervals are conditional on Protocol A.** They summarize five run seeds under one fixed data partition. They do not measure variability from alternative train/validation partitions, dataset sampling, or broader task streams.

## Provenance and artifacts

- Workflow run: [47228151574](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47228151574)
- Workflow branch: `benchmarks/real-runs-2026-12-04`
- Executed code revision: `db09bbf23c161d4952079a002dff57ca7aa0cae6`
- Downloadable Actions artifact: [split-mnist-real-benchmark.zip](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47228151574/artifacts/15785540983)
- Artifact retention reported by GitHub: through 2026-12-17
- Python: 3.12.16
- PyTorch: 2.15.0+cpu
- Platform: Linux x86_64 CPU runner
- Dataset fingerprint (SHA-256): `33546c8e2900f3964c4c2abe510f6e07c78b1c80cc5ef525a3ee294f3f2df2e5`

The run's benchmark script and EWC implementation were not changed by the later commits that brought the report onto main; the subsequent changes were documentation and the separate image data pipeline feature. The raw `results.json`, `results.csv`, report, and 15 per-run model artifacts are retained in the Actions artifact and are not committed as model binaries.

## Scientific limitations

Split-MNIST is a small, conventional benchmark and cannot establish general continual-learning performance. The model is a modest MLP; there is one task order and one fixed train/validation partition. The methods are not claimed to be state of the art. Replay is uniform Algorithm R rather than class-balanced or coreset selection. EWC is diagonal empirical-Fisher with separate per-task constraints, not Online EWC. Results are specific to the recorded configuration and environment; additional seeds, partition protocols, architectures, and datasets are required for broader conclusions.