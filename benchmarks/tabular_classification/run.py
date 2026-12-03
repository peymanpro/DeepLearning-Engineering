"""Reproducible multi-seed benchmark for tabular classification.

Run from the repository root with:
    python -m benchmarks.tabular_classification.run --output-dir artifacts/breast-cancer
"""

from __future__ import annotations  # noqa: I001 - module-qualified stdlib imports are intentional

import argparse
import collections.abc
import csv
import datetime
import hashlib
import json
import math
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
import typing


DATASET_NAME = "Breast Cancer Wisconsin (Diagnostic)"
DATASET_DOI = "10.24432/C5DW2B"
DATASET_SOURCE_URL = "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic"
DEFAULT_SEEDS = (11, 22, 33, 44, 55)


def _atomic_write(path: pathlib.Path, content: str) -> None:
    """Write UTF-8 output atomically within the destination directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _resolve_code_revision(repository_root: pathlib.Path) -> str | None:
    """Return the checked-out Git revision when the benchmark runs in a clone."""

    environment_revision = os.environ.get("GITHUB_SHA")
    if environment_revision:
        return environment_revision
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    revision = completed.stdout.strip()
    return revision or None


def _fingerprint_frame(
    frame: typing.Any,
    *,
    dataset_identity: collections.abc.Mapping[str, typing.Any],
) -> str:
    """Fingerprint a tabular dataset's canonical rows, columns, and dtypes."""

    schema = {
        "identity": dict(dataset_identity),
        "columns": [str(column) for column in frame.columns],
        "dtypes": [str(dtype) for dtype in frame.dtypes],
        "row_count": int(len(frame)),
    }
    schema_bytes = json.dumps(
        schema,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    csv_bytes = frame.to_csv(
        index=False,
        float_format="%.17g",
        lineterminator="\n",
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(schema_bytes)
    digest.update(b"\n")
    digest.update(csv_bytes)
    return digest.hexdigest()


def _metric_value(metrics: typing.Any, key: str) -> float | int | None:
    value = getattr(metrics, key)
    if value is None:
        return None
    return float(value) if key in {"loss", "accuracy"} else int(value)


def _confidence_interval(values: collections.abc.Sequence[float]) -> dict[str, float] | None:
    """Calculate a two-sided 95% Student-t interval for the mean across seeds."""

    if len(values) < 2:
        return None
    try:
        from scipy.stats import t
    except ImportError:
        return None

    average = statistics.mean(values)
    standard_deviation = statistics.stdev(values)
    standard_error = standard_deviation / math.sqrt(len(values))
    critical_value = float(t.ppf(0.975, df=len(values) - 1))
    margin = critical_value * standard_error
    return {
        "confidence_level": 0.95,
        "lower": average - margin,
        "upper": average + margin,
        "method": "two-sided Student-t interval across independent random seeds",
    }


def _aggregate(values: collections.abc.Sequence[float]) -> dict[str, typing.Any]:
    if not values:
        raise ValueError("cannot aggregate an empty metric collection")
    return {
        "mean": statistics.mean(values),
        "sample_standard_deviation": statistics.stdev(values) if len(values) > 1 else None,
        "confidence_interval_95": _confidence_interval(values),
        "observations": len(values),
    }


def _write_outputs(output_dir: pathlib.Path, payload: dict[str, typing.Any]) -> None:
    """Persist JSON, one-row-per-seed CSV, and a concise Markdown summary."""

    json_content = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write(output_dir / "results.json", json_content)

    fields = [
        "seed",
        "selected_epoch",
        "validation_loss",
        "validation_accuracy",
        "test_loss",
        "test_accuracy",
        "train_samples",
        "validation_samples",
        "test_samples",
        "duration_seconds",
        "artifact",
        "dataset_fingerprint",
        "code_revision",
        "device",
    ]
    from io import StringIO

    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for run in payload["runs"]:
        writer.writerow(run)
    _atomic_write(output_dir / "results.csv", buffer.getvalue())

    aggregate_accuracy = payload["aggregate"]["test_accuracy"]
    aggregate_loss = payload["aggregate"]["test_loss"]
    ci = aggregate_accuracy["confidence_interval_95"]
    interval_text = "not available" if ci is None else f"[{ci['lower']:.4f}, {ci['upper']:.4f}]"
    dataset = payload["dataset"]
    attribution_parts = [str(dataset["name"])]
    for field, label in (
        ("version", "Version"),
        ("source_url", "Source"),
        ("doi", "DOI"),
        ("license", "License"),
    ):
        value = dataset.get(field)
        if value:
            attribution_parts.append(f"{label}: {value}")
    attribution = ". ".join(attribution_parts) + "."

    table_rows = [
        "| Seed | Selected epoch | Validation accuracy | Test accuracy | Test loss | Runtime (s) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for run in payload["runs"]:
        table_rows.append(
            "| {seed} | {selected_epoch} | {validation_accuracy:.4f} | "
            "{test_accuracy:.4f} | {test_loss:.4f} | {duration_seconds:.2f} |".format(**run)
        )

    if payload["dataset"].get("doi") and payload["dataset"].get("license"):
        attribution = (
            "Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). "
            "Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. "
            f"https://doi.org/{payload['dataset']['doi']}. The dataset is distributed under "
            "CC BY 4.0; retain attribution when redistributing derived benchmark outputs."
        )
    else:
        attribution = (
            "Dataset attribution and licensing terms are inherited from the dataset provider "
            "and must be retained for redistributed benchmark data."
        )

    report = "\n".join(
        [
            "# Tabular Classification Benchmark Report",
            "",
            f"- Dataset: {payload['dataset']['name']}",
            f"- DOI: {payload['dataset'].get('doi', 'not supplied')}",
            f"- Source: {payload['dataset'].get('source_url', 'not supplied')}",
            f"- Dataset fingerprint (SHA-256): `{payload['dataset']['fingerprint_sha256']}`",
            f"- Samples / features / classes: {payload['dataset']['samples']} / "
            f"{payload['dataset']['features']} / {payload['dataset']['classes']}",
            f"- Seeds: {', '.join(str(seed) for seed in payload['protocol']['seeds'])}",
            f"- Code revision: `{payload['code_revision'] or 'unavailable'}`",
            f"- Device: {payload['runtime']['device']}",
            "",
            "## Protocol",
            "",
            "Each seed creates a separate stratified train/validation/test partition. "
            "Preprocessing is fitted on training rows only. The best checkpoint is selected "
            "by minimum validation loss. The held-out test partition is evaluated once after "
            "restoring that checkpoint; it is not used for model selection.",
            "",
            f"Train / validation / test fractions: "
            f"{payload['protocol']['train_fraction']:.2f} / "
            f"{payload['protocol']['validation_fraction']:.2f} / "
            f"{payload['protocol']['test_fraction']:.2f}.",
            f"Model: MLP with hidden dimensions "
            f"{payload['protocol']['model']['hidden_dims']}, "
            f"{payload['protocol']['epochs']} epochs, batch size "
            f"{payload['protocol']['batch_size']}, AdamW learning rate "
            f"{payload['protocol']['learning_rate']}.",
            "",
            "## Per-seed results",
            "",
            *table_rows,
            "",
            "## Aggregate results",
            "",
            f"- Test accuracy: {aggregate_accuracy['mean']:.4f} "
            f"(sample SD: {aggregate_accuracy['sample_standard_deviation']:.4f}; "
            f"95% Student-t CI: {interval_text}).",
            f"- Test loss: {aggregate_loss['mean']:.4f} "
            f"(sample SD: {aggregate_loss['sample_standard_deviation']:.4f}).",
            f"- Mean runtime: {payload['aggregate']['duration_seconds']['mean']:.2f} s.",
            "",
            "## Limitations",
            "",
            "This is a reproducibility and engineering benchmark on one small, classical "
            "tabular dataset. It is not a clinical validation study, does not establish "
            "state-of-the-art performance, and does not support diagnostic use. The reported "
            "confidence interval summarizes variability across the configured random seeds; "
            "it does not account for dataset sampling uncertainty or model-selection uncertainty. "
            "The number of seeds is small, so the interval should be interpreted cautiously.",
            "",
            "## Attribution",
            "",
            attribution,
            "",
        ]
    )
    _atomic_write(output_dir / "report.md", report)


def run_repeated_seed_benchmark(
    frame: typing.Any,
    *,
    target_column: str,
    dataset_identity: collections.abc.Mapping[str, typing.Any],
    output_dir: str | pathlib.Path,
    seeds: collections.abc.Sequence[int] = DEFAULT_SEEDS,
    epochs: int = 40,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    hidden_dims: collections.abc.Sequence[int] = (32, 16),
    dropout: float = 0.1,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.20,
    device: str = "cpu",
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "DeepLearning-Engineering / Tabular Benchmark",
    code_revision: str | None = None,
) -> dict[str, typing.Any]:
    """Run a controlled tabular classification experiment for multiple seeds.

    The test partition is not passed to model fitting or checkpoint selection.
    Per-seed inference artifacts and machine-readable aggregate records are
    written beneath output_dir. The caller supplies the dataset frame and its
    identity so the execution path is also testable without network downloads.
    """

    if len(seeds) < 2:
        raise ValueError("at least two random seeds are required")
    if len(set(seeds)) != len(seeds):
        raise ValueError("random seeds must be unique")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds):
        raise ValueError("random seeds must be non-negative integers")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if learning_rate <= 0.0 or not math.isfinite(learning_rate):
        raise ValueError("learning_rate must be finite and greater than zero")
    if not hidden_dims or any(width < 1 for width in hidden_dims):
        raise ValueError("hidden_dims must contain positive integers")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be in the range [0, 1)")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between zero and one")
    if validation_fraction + test_fraction >= 1.0:
        raise ValueError("validation_fraction + test_fraction must be less than one")
    if target_column not in frame.columns:
        raise ValueError(f"target column {target_column!r} was not found")
    if len(frame) < 10:
        raise ValueError("benchmark dataset must contain at least ten rows")

    try:
        import numpy as np
        import pandas as pd
        import sklearn
        import torch
    except ImportError as error:
        raise RuntimeError(
            'install the "pytorch" and "tabular" extras to run this benchmark'
        ) from error

    from deep_learning_engineering.data.tabular import prepare_tabular_classification
    from deep_learning_engineering.experiments.config import ExperimentConfig
    from deep_learning_engineering.experiments.runner import run_tabular_classification_experiment
    from deep_learning_engineering.models import MLPClassifier

    tracker = None
    if mlflow_tracking_uri is not None:
        from deep_learning_engineering.experiments.mlflow import MLflowTracker

        tracker = MLflowTracker(
            experiment_name=mlflow_experiment_name,
            tracking_uri=mlflow_tracking_uri,
        )

    output_destination = pathlib.Path(output_dir)
    output_destination.mkdir(parents=True, exist_ok=True)
    repository_root = pathlib.Path(__file__).resolve().parents[2]
    selected_revision = code_revision or _resolve_code_revision(repository_root)
    identity = dict(dataset_identity)
    identity.setdefault("target_column", target_column)
    identity.setdefault("dataset_version", "caller-specified")
    fingerprint = _fingerprint_frame(frame, dataset_identity=identity)

    runs: list[dict[str, typing.Any]] = []
    for seed in seeds:
        prepared = prepare_tabular_classification(
            frame,
            target_column=target_column,
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            seed=seed,
            split_strategy="stratified",
        )
        prepared.source_sha256 = fingerprint
        model_config = {
            "input_dim": len(prepared.transformed_feature_names),
            "num_classes": len(prepared.class_names),
            "hidden_dims": list(hidden_dims),
            "dropout": dropout,
        }
        config = ExperimentConfig(
            name=f"wdbc-mlp-seed-{seed}",
            architecture="mlp",
            model_config=model_config,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            optimizer="adamw",
            weight_decay=1e-4,
            seed=seed,
            split_seed=seed,
            split_strategy="stratified",
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            device=device,
            precision="fp32",
            deterministic_algorithms=True,
        )

        def model_factory(values: collections.abc.Mapping[str, typing.Any]) -> MLPClassifier:
            return MLPClassifier(
                input_dim=int(values["input_dim"]),
                num_classes=int(values["num_classes"]),
                hidden_dims=tuple(int(width) for width in values["hidden_dims"]),
                dropout=float(values["dropout"]),
            )

        artifact_relative = pathlib.Path("models") / f"wdbc-mlp-seed-{seed}.pt"
        result = run_tabular_classification_experiment(
            prepared,
            config,
            model_factory=model_factory,
            artifact_path=output_destination / artifact_relative,
            tracker=tracker,
            code_revision=selected_revision,
        )
        if prepared.test_dataset is None:
            raise RuntimeError("benchmark preparation did not produce a held-out test partition")

        test_metrics = result.test_metrics
        validation_metrics = result.validation_metrics
        test_accuracy = test_metrics.accuracy
        if test_accuracy is None:
            raise RuntimeError("classification trainer did not produce test accuracy")

        run_record = {
            "seed": seed,
            "selected_epoch": result.selected_epoch,
            "validation_loss": validation_metrics.loss,
            "validation_accuracy": validation_metrics.accuracy,
            "test_loss": test_metrics.loss,
            "test_accuracy": test_accuracy,
            "train_samples": len(prepared.train_dataset),
            "validation_samples": len(prepared.validation_dataset),
            "test_samples": len(prepared.test_dataset),
            "duration_seconds": result.duration_seconds,
            "artifact": artifact_relative.as_posix(),
            "dataset_fingerprint": fingerprint,
            "code_revision": selected_revision,
            "device": str(device),
            "config": config.to_dict(),
            "split_metadata": result.metadata["dataset"]["split"],
        }
        runs.append(run_record)

    accuracy_values = [float(run["test_accuracy"]) for run in runs]
    loss_values = [float(run["test_loss"]) for run in runs]
    duration_values = [float(run["duration_seconds"]) for run in runs]
    dataset_info = {
        **identity,
        "name": identity.get("name", "Unnamed dataset"),
        "fingerprint_sha256": fingerprint,
        "samples": int(len(frame)),
        "features": int(len(frame.columns) - 1),
        "classes": int(frame[target_column].nunique()),
        "target_column": target_column,
        "class_names": [str(value) for value in sorted(frame[target_column].unique())],
    }
    payload: dict[str, typing.Any] = {
        "schema_version": 1,
        "benchmark": "repeated-seed-tabular-classification",
        "created_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "dataset": dataset_info,
        "protocol": {
            "seeds": list(seeds),
            "train_fraction": 1.0 - validation_fraction - test_fraction,
            "validation_fraction": validation_fraction,
            "test_fraction": test_fraction,
            "split_strategy": "stratified",
            "model_selection": "minimum_validation_loss",
            "test_evaluation": "once_after_restoring_selected_checkpoint",
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "model": {
                "architecture": "MLPClassifier",
                "hidden_dims": list(hidden_dims),
                "dropout": dropout,
                "optimizer": "AdamW",
                "weight_decay": 1e-4,
                "precision": "fp32",
            },
        },
        "code_revision": selected_revision,
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "device": str(device),
        },
        "aggregate": {
            "test_accuracy": _aggregate(accuracy_values),
            "test_loss": _aggregate(loss_values),
            "duration_seconds": _aggregate(duration_values),
        },
        "runs": runs,
        "limitations": [
            "One small tabular dataset; no state-of-the-art claim is made.",
            "The confidence interval describes variation across random seeds only.",
            "This benchmark is not a clinical validation study or diagnostic tool.",
            "The benchmark uses a fixed MLP architecture and fixed training budget.",
        ],
    }
    _write_outputs(output_destination, payload)
    return payload


def load_breast_cancer_dataset() -> tuple[typing.Any, dict[str, typing.Any]]:
    """Load the locally bundled scikit-learn copy of UCI WDBC (no network access)."""

    try:
        import sklearn
        from sklearn.datasets import load_breast_cancer
    except ImportError as error:
        raise RuntimeError('install the "tabular" extra to load the benchmark dataset') from error

    dataset = load_breast_cancer(as_frame=True)
    frame = dataset.data.copy()
    frame["diagnosis"] = dataset.target
    identity = {
        "name": DATASET_NAME,
        "version": f"scikit-learn bundled copy ({sklearn.__version__})",
        "source_url": DATASET_SOURCE_URL,
        "doi": DATASET_DOI,
        "license": "CC BY 4.0",
        "original_samples": 569,
        "original_features": 30,
        "class_labels": list(dataset.target_names),
    }
    return frame, identity


def _parse_args(argv: collections.abc.Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("artifacts/benchmarks/breast-cancer"),
        help="Directory for JSON/CSV/Markdown results and per-seed model artifacts.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="At least five distinct non-negative seeds are recommended.",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--mlflow-uri",
        default=None,
        help="Optional MLflow tracking URI; omit to keep tracking local to JSON/CSV outputs.",
    )
    parser.add_argument(
        "--mlflow-experiment",
        default="DeepLearning-Engineering / Tabular Benchmark",
    )
    return parser.parse_args(argv)


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if len(args.seeds) < 5:
        raise SystemExit("use at least five distinct seeds for the full benchmark")
    frame, identity = load_breast_cancer_dataset()
    payload = run_repeated_seed_benchmark(
        frame,
        target_column="diagnosis",
        dataset_identity=identity,
        output_dir=args.output_dir,
        seeds=args.seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=args.device,
        mlflow_tracking_uri=args.mlflow_uri,
        mlflow_experiment_name=args.mlflow_experiment,
    )
    summary = payload["aggregate"]["test_accuracy"]
    print(f"Completed {len(payload['runs'])} runs.")
    print(f"Mean test accuracy: {summary['mean']:.4f}")
    print(f"Results: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
