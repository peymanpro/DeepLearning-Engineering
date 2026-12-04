# Split-MNIST EWC Validation-Only Sweep — 2026-12-04

**Status:** completed successfully. This is an exploratory Protocol B study; it is not an independent test-set confirmation.

## Executive finding

The predeclared selection rule chose **EWC strength 10 with a Fisher budget of 256 samples per completed task**. Its final average validation accuracy was **19.739% ± 0.073 percentage points**, with mean validation forgetting of **99.194% ± 0.025 points**.

The selected EWC model ended with **0.00% validation accuracy on Tasks 1–4** and 98.695% on Task 5. Its apparent 0.075-point accuracy advantage over Naive is therefore not a retention improvement: it comes from a small difference on the final task. Its forgetting was effectively unchanged relative to Naive.

Algorithm R Replay reached **58.712% ± 3.633 points** final average validation accuracy and **50.333% ± 4.503 points** average forgetting. In this experiment, Replay remains decisively stronger than all tested EWC configurations.

The diagnostic probes show that the selected EWC penalty was not numerically absent: the mean scaled penalty/task-loss ratio was 0.696 and the EWC/task-gradient-norm ratio was 0.549. Nevertheless, earlier-task accuracy collapsed. Thus, simply increasing the penalty's numerical presence did not translate into useful retention under this model and task stream.

## Reproduction protocol

| Property | Value |
|---|---|
| Dataset | TorchVision MNIST training partition only |
| Training-source samples | 60,000 |
| Official MNIST test partition | Not loaded or evaluated |
| Task stream | (0,1), (2,3), (4,5), (6,7), (8,9) |
| Setting | Class-incremental; shared 10-class head; global labels; no task ID at inference |
| Validation fraction | 10% within each task/class |
| Partition seed | 42; fixed across all candidates and reference strategies |
| Run seeds | 11, 22, 33, 44, 55 |
| Model | MLP, hidden dimensions [256, 128], dropout 0.1 |
| Optimizer | AdamW; learning rate 0.001; weight decay 0.0001 |
| Training budget | 3 epochs/task; batch size 128; CPU/FP32 |
| Replay reference | Uniform Algorithm R; capacity 500 |
| EWC grid | Strengths 0, 1, 10, 100 × Fisher budgets 256, 1024 |
| Execution count | 40 EWC candidates + 5 Naive + 5 Replay = 50 runs |

All configurations used the same fixed task partitions, task order, model architecture, optimizer and run seeds. The EWC grid contains eight configurations, each evaluated with all five seeds. The Naive and Replay references were run once per seed. EWC is diagonal empirical-Fisher with four separately retained per-task constraints (not Online EWC); Replay is uniform Algorithm R reservoir sampling (not class-balanced replay).

The task-specific train/validation subsets are derived from the training source before the sweep. However, **future-task validation scores are not computed or used until that task has been trained**. Training weights and Fisher estimates use only the current task's training partition. Each candidate uses a fixed epoch budget; there is no validation-based early stopping or checkpoint selection.

## EWC candidate results

Each cell is mean ± sample standard deviation across five seeds. Accuracy and forgetting are expressed as percentages; SD values are percentage points. Runtime is mean wall-clock seconds per run on the GitHub-hosted CPU runner.

| EWC strength | Fisher samples/task | Final average validation accuracy | Average validation forgetting | Runtime |
|---:|---:|---:|---:|---:|
| 0 | 256 | 19.664% ± 0.053 pp | 99.190% ± 0.020 pp | 5.834 s |
| 0 | 1024 | 19.664% ± 0.053 pp | 99.190% ± 0.020 pp | 8.273 s |
| 1 | 256 | 19.647% ± 0.037 pp | 99.186% ± 0.019 pp | 5.736 s |
| 1 | 1024 | 19.654% ± 0.035 pp | 99.186% ± 0.019 pp | 8.358 s |
| **10** | **256** | **19.739% ± 0.073 pp** | **99.194% ± 0.025 pp** | **5.882 s** |
| 10 | 1024 | 19.722% ± 0.059 pp | 99.194% ± 0.037 pp | 8.187 s |
| 100 | 256 | 19.685% ± 0.084 pp | 99.180% ± 0.071 pp | 5.819 s |
| 100 | 1024 | 19.668% ± 0.073 pp | 99.189% ± 0.053 pp | 8.358 s |

The selected configuration's 95% two-sided Student-t interval (df=4) for final average validation accuracy is **[19.649%, 19.829%]**. Its corresponding interval for average forgetting is **[99.163%, 99.225%]**. The interval quantifies run-seed variability conditional on the fixed partition; it does not account for partition uncertainty or the optimism introduced by selecting the best of eight configurations on these same validation outcomes.

A compact, permanent, ten-row aggregate file is available at [EWC validation sweep summary CSV](ewc-validation-only-sweep-summary.csv). The full per-seed and per-epoch JSON/CSV outputs are retained in the linked Actions artifact.

## Validation-only reference strategies

| Method | Final average validation accuracy | Average validation forgetting | Runtime | Samples processed | Optimizer steps | Retained state |
|---|---:|---:|---:|---:|---:|---:|
| Naive | 19.664% ± 0.053 pp | 99.190% ± 0.020 pp | 3.528 s | 162,003 | 1,272 | 0 bytes |
| Algorithm R Replay | 58.712% ± 3.633 pp | 50.333% ± 4.503 pp | 3.597 s | 168,003 | 1,320 | 1,572,000 bytes (1.50 MiB) |

Replay processes 6,000 additional sample presentations and 48 additional optimizer steps compared with Naive. Those differences are reported explicitly rather than treated as compute-identical comparisons.

## Final validation accuracy by task

These values are measured after completion of Task 5 and are means ± sample standard deviations across five seeds.

| Method | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 |
|---|---:|---:|---:|---:|---:|
| Selected EWC (10, 256) | 0.000% ± 0.000 | 0.000% ± 0.000 | 0.000% ± 0.000 | 0.000% ± 0.000 | 98.695% ± 0.363 |
| Naive | 0.000% ± 0.000 | 0.000% ± 0.000 | 0.000% ± 0.000 | 0.000% ± 0.000 | 98.322% ± 0.264 |
| Algorithm R Replay | 83.649% ± 1.356 | 53.019% ± 10.914 | 14.245% ± 11.505 | 44.204% ± 10.923 | 98.441% ± 0.409 |

The selected EWC candidate and Naive both completely lose validation accuracy on the four earlier tasks. Replay retains useful accuracy on Tasks 1, 2 and 4, although retention on Task 3 remains weak and variable.

## Paired selected-EWC comparisons

Differences are selected EWC minus the reference, paired by seed. Positive accuracy differences are better; positive forgetting differences are worse.

| Reference | Final average accuracy difference | Average forgetting difference |
|---|---:|---:|
| Naive | **+0.075 ± 0.058 pp**; 95% CI [ +0.002, +0.147 ] | **+0.004 ± 0.018 pp**; 95% CI [ -0.018, +0.027 ] |
| Replay | **-38.973 ± 3.595 pp**; 95% CI [ -43.437, -34.508 ] | **+48.861 ± 4.514 pp**; 95% CI [ +43.256, +54.466 ] |

The selected EWC candidate has only a very small validation-accuracy difference from Naive and no measurable forgetting reduction. Its positive paired accuracy interval must not be interpreted as confirmatory evidence: the candidate was selected from the same five-seed validation results used in this comparison. Against Replay, EWC is substantially worse on both accuracy and forgetting.

## Loss, gradient, Fisher and resource diagnostics

For the selected EWC configuration:

- Mean scaled EWC-penalty/task-loss ratio: **0.696** (sample SD 0.260).
- Mean EWC/task-gradient L2-norm ratio: **0.549** (sample SD 0.507).
- Mean Fisher-estimation time: **0.820 s** per run.
- Fisher budget: 256 samples for each of the four completed tasks; **1,024 Fisher sample evaluations per run**.
- Retained EWC state: **7,524,672 tensor-payload bytes (7.18 MiB)** across four task constraints.

Loss and gradient ratios summarize the **first training batch of each epoch** (15 probes per run), not every batch. The detailed per-epoch losses, scaled penalties, total losses, gradient cosine values, Fisher distributions and validation matrices are retained in the JSON artifact.

The EWC state byte count is the sum of retained Fisher/reference tensor payloads. It is not process RSS and excludes Python-object, allocator and other runtime overhead. Replay memory is likewise the retained tensor payload size.

The selected EWC run averaged 5.882 s versus 3.528 s for Naive and 3.597 s for Replay on this CPU runner. These timings are environment-specific measurements, not general hardware performance claims.

## Interpretation

1. **EWC still fails to prevent catastrophic forgetting in this configuration.** Even after validation-only tuning over eight candidates, the selected setting has zero final validation accuracy on Tasks 1–4.
2. **The penalty was active but did not yield retention.** Its measured penalty/loss and gradient ratios were non-zero, yet earlier-task performance remained indistinguishable from Naive in practical terms.
3. **Replay is the effective method among those tested.** It reaches 58.712% final average validation accuracy and reduces average forgetting to 50.333%, at the cost of 1.50 MiB replay state and additional training samples.
4. **Increasing the Fisher budget did not improve the selected outcome.** The 1024-sample budget increased Fisher-estimation time from about 0.82 s to about 3.18 s for the selected-strength comparison, without improving final validation accuracy or forgetting.
5. **This is a scoped negative result, not a general verdict on EWC.** It applies to this MLP, class-incremental Split-MNIST task order, optimizer, three-epoch budget, diagonal empirical-Fisher estimator, four separate per-task constraints, and tested strength/Fisher grid.

## Provenance and artifacts

- PR: [#22 — validation-only EWC diagnostics and sweep](https://github.com/peymanpro/DeepLearning-Engineering/pull/22)
- Sweep workflow: [run #33](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47244392475)
- Artifact: [ewc-validation-only-sweep.zip](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47244392475/artifacts/15794311241) (contains report.md, results.csv and results.json; GitHub retention through **2026-12-18 01:39:30 UTC**)
- Repository CI: [run #334](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47244392406), all five jobs successful; the Python 3.12 PyTorch job passed **181 tests**, skipped one CUDA-dependent test, reported one deprecation warning, and built wheel and source distributions.
- PR head: `b42c140563c4cdae8f77b91169530f5db887f6ba`
- Workflow checkout revision (PR merge ref): `efcb3a295f826543adf46bd9efbfc4ac19f28131`
- MNIST training partition fingerprint (SHA-256): `f616487898e295d2a900c926c647ae1de66e9fd8668d62d632def06d263615d5`
- Environment: Python 3.12.16; PyTorch 2.15.0+cpu; CPU runner.

## Scientific limitations

Protocol B uses the same MNIST training source as the earlier Split-MNIST study. The earlier Protocol A test results have already been inspected; this sweep did not load or evaluate the official MNIST test partition, but its validation-based selection and comparisons are not independent confirmation. The five seeds share one fixed training/validation partition (split seed 42), so intervals describe seed variability conditional on that partition only. The study is exploratory and does not establish general continual-learning performance. Confirmatory claims require a distinct untouched dataset or benchmark and a predeclared evaluation protocol.
