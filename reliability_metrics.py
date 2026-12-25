from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

DATASET_DISPLAY_NAMES = {
    "casia": "CASIA",
    "emodb": "EMODB",
    "iemocap": "IEMOCAP",
    "savee": "SAVEE",
}


def infer_dataset_display_name(*candidates: object) -> str | None:
    for candidate in candidates:
        if candidate is None:
            continue
        lower = str(candidate).strip().lower()
        for key, display in DATASET_DISPLAY_NAMES.items():
            if key in lower:
                return display
    return None


def with_dataset_xlabel(base_label: str, *candidates: object) -> str:
    dataset_name = infer_dataset_display_name(*candidates)
    if dataset_name:
        return f"{base_label} ({dataset_name})"
    return base_label


def _safe_log(x: np.ndarray) -> np.ndarray:
    return np.log(np.clip(x, 1e-12, 1.0))


def _normalize_probs(probs: np.ndarray) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected probs with shape [N, C], got {arr.shape}")
    arr = np.clip(arr, 1e-12, 1.0)
    row_sum = arr.sum(axis=1, keepdims=True)
    row_sum[row_sum <= 0.0] = 1.0
    return arr / row_sum


def compute_calibration_metrics(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = _normalize_probs(probs)
    if len(y_true) != len(probs):
        raise ValueError("y_true and probs must contain the same number of samples")

    preds = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)
    num_classes = probs.shape[1]

    bins = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    bin_acc = []
    bin_conf = []
    bin_count = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        if i == len(bins) - 2:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bin_acc.append(float("nan"))
            bin_conf.append(float("nan"))
            bin_count.append(0)
            continue
        acc_i = float(np.mean(correct[mask]))
        conf_i = float(np.mean(conf[mask]))
        ece += (cnt / len(y_true)) * abs(acc_i - conf_i)
        bin_acc.append(acc_i)
        bin_conf.append(conf_i)
        bin_count.append(cnt)

    sample_idx = np.arange(len(y_true))
    nll = float(-np.mean(_safe_log(probs[sample_idx, y_true])))
    one_hot = np.eye(num_classes, dtype=np.float64)[y_true]
    brier_score = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    return {
        "ece": float(ece),
        "nll": nll,
        "brier_score": brier_score,
        "bins": bins.tolist(),
        "bin_acc": bin_acc,
        "bin_conf": bin_conf,
        "bin_count": bin_count,
    }


def compute_risk_coverage_curve(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = _normalize_probs(probs)
    if len(y_true) != len(probs):
        raise ValueError("y_true and probs must contain the same number of samples")

    preds = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    err = (preds != y_true).astype(np.float64)

    order = np.argsort(-conf, kind="stable")
    err_sorted = err[order]
    total = len(y_true)
    if total == 0:
        return {"coverage": [], "risk": [], "aurc": float("nan")}

    cum_err = np.cumsum(err_sorted)
    kept = np.arange(1, total + 1, dtype=np.float64)
    coverage = kept / total
    risk = cum_err / kept
    # Equation (26) averages the risk at every retained-sample count.
    aurc = float(risk.mean())
    return {
        "coverage": coverage.tolist(),
        "risk": risk.tolist(),
        "aurc": aurc,
    }


def compute_reliability_summary(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> dict:
    calibration = compute_calibration_metrics(y_true, probs, n_bins=n_bins)
    risk_coverage = compute_risk_coverage_curve(y_true, probs)
    return {
        "ece": calibration["ece"],
        "nll": calibration["nll"],
        "brier_score": calibration["brier_score"],
        "aurc": risk_coverage["aurc"],
        "calibration_curve": {
            "bins": calibration["bins"],
            "bin_accuracy": calibration["bin_acc"],
            "bin_confidence": calibration["bin_conf"],
            "bin_count": calibration["bin_count"],
        },
        "risk_coverage_curve": risk_coverage,
    }


def plot_reliability_diagram(calibration: dict, output_path: str | Path, title: str) -> None:
    bins = np.asarray(calibration["bins"], dtype=np.float64)
    acc = np.asarray(calibration["bin_acc"], dtype=np.float64)
    conf = np.asarray(calibration["bin_conf"], dtype=np.float64)
    count = np.asarray(calibration["bin_count"], dtype=np.int64)
    mask = count > 0

    plt.figure(figsize=(6.5, 6.0))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    plt.scatter(conf[mask], acc[mask], s=35, color="#1f77b4")
    for idx, sample_count in enumerate(count):
        if sample_count <= 0:
            continue
        plt.vlines(conf[idx], ymin=min(conf[idx], acc[idx]), ymax=max(conf[idx], acc[idx]), color="#1f77b4", alpha=0.18, linewidth=2)
    plt.xlabel(with_dataset_xlabel("Confidence", output_path, title))
    plt.ylabel("Accuracy")
    plt.title("")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_risk_coverage_curve(curve: dict, output_path: str | Path, title: str) -> None:
    coverage = np.asarray(curve["coverage"], dtype=np.float64)
    risk = np.asarray(curve["risk"], dtype=np.float64)

    plt.figure(figsize=(7.2, 5.2))
    plt.plot(coverage, risk, color="#d62728", linewidth=2)
    plt.xlabel(with_dataset_xlabel("Coverage", output_path, title))
    plt.ylabel("Risk (Error Rate)")
    plt.title("")
    plt.xlim(0, 1)
    upper = float(np.nanmax(risk)) * 1.05 if risk.size else 0.05
    plt.ylim(0, max(0.05, upper))
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def validate_probabilities(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    *,
    atol: float = 1e-5,
) -> np.ndarray:
    """Return a validated N x C probability matrix without renormalizing it."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[0] == 0 or probs.shape[1] < 2:
        raise ValueError(f"Expected a non-empty probability matrix [N, C>=2], got {probs.shape}")
    if not np.isfinite(probs).all():
        raise ValueError("Probability matrix contains NaN or infinity")
    if np.any(probs < -atol) or np.any(probs > 1.0 + atol):
        raise ValueError("Probability values must lie in [0, 1]")
    row_sums = probs.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=atol, rtol=0.0):
        raise ValueError(f"Probability rows do not sum to one: range={row_sums.min()}..{row_sums.max()}")
    return probs


def predictive_entropy(probabilities: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    probs = validate_probabilities(probabilities)
    return -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)


def write_prediction_table(
    output_path: str | Path,
    *,
    fold: int,
    dataset_indices: Sequence[int],
    file_paths: Sequence[str],
    true_labels: Sequence[int],
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    extra_columns: Mapping[str, Sequence[object]] | None = None,
) -> Path:
    probs = validate_probabilities(probabilities)
    indices = [int(value) for value in dataset_indices]
    paths = [str(value) for value in file_paths]
    labels = [int(value) for value in true_labels]
    row_count = len(probs)
    if not (len(indices) == len(paths) == len(labels) == row_count):
        raise ValueError(
            "dataset_indices, file_paths, true_labels, and probabilities must have identical lengths"
        )
    extras = dict(extra_columns or {})
    for name, values in extras.items():
        if len(values) != row_count:
            raise ValueError(f"extra column {name!r} has {len(values)} rows, expected {row_count}")

    entropy = predictive_entropy(probs)
    max_probability = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    fieldnames = [
        "sample_order",
        "fold",
        "dataset_index",
        "file_path",
        "true_label",
        "pred_label",
        *[f"prob_{class_idx}" for class_idx in range(probs.shape[1])],
        "max_probability",
        "one_minus_max_probability",
        "predictive_entropy",
        *extras.keys(),
    ]

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row_idx in range(row_count):
            row: dict[str, object] = {
                "sample_order": row_idx,
                "fold": int(fold),
                "dataset_index": indices[row_idx],
                "file_path": paths[row_idx],
                "true_label": labels[row_idx],
                "pred_label": int(predictions[row_idx]),
                "max_probability": float(max_probability[row_idx]),
                "one_minus_max_probability": float(1.0 - max_probability[row_idx]),
                "predictive_entropy": float(entropy[row_idx]),
            }
            row.update({f"prob_{class_idx}": float(probs[row_idx, class_idx]) for class_idx in range(probs.shape[1])})
            row.update({name: values[row_idx] for name, values in extras.items()})
            writer.writerow(row)
    return path
