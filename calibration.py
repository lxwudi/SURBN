"""Fit one out-of-fold temperature to the MC probabilities of a complete CV run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from reliability_metrics import compute_reliability_summary, validate_probabilities

METRIC_KEYS = ("ece", "nll", "brier_score", "aurc")


def _apply_temperature_to_probs(probs: np.ndarray, temperature: float) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    temp = max(float(temperature), 1e-6)
    adjusted = np.power(np.clip(arr, 1e-12, 1.0), 1.0 / temp)
    adjusted_sum = adjusted.sum(axis=1, keepdims=True)
    adjusted_sum[adjusted_sum <= 0.0] = 1.0
    return adjusted / adjusted_sum


def _select_composite_best_row(
    sweep_rows: list[dict[str, float | str]],
) -> dict[str, float | str]:
    if not sweep_rows:
        raise RuntimeError("Temperature sweep produced no rows")

    metrics = {
        key: np.asarray([float(row[key]) for row in sweep_rows], dtype=np.float64)
        for key in METRIC_KEYS
    }
    rank_terms: dict[str, np.ndarray] = {}
    norm_terms: dict[str, np.ndarray] = {}

    for key, values in metrics.items():
        order = np.argsort(values, kind="mergesort")
        ranks = np.empty_like(values)
        ranks[order] = np.arange(1, len(values) + 1, dtype=np.float64)
        rank_terms[key] = ranks
        min_value = float(values.min())
        max_value = float(values.max())
        if max_value - min_value <= 1e-12:
            norm_terms[key] = np.zeros_like(values)
        else:
            norm_terms[key] = (values - min_value) / (max_value - min_value)

    avg_rank = np.mean(
        np.column_stack([rank_terms[key] for key in METRIC_KEYS]), axis=1
    )
    avg_norm = np.mean(
        np.column_stack([norm_terms[key] for key in METRIC_KEYS]), axis=1
    )

    best_idx = min(
        range(len(sweep_rows)),
        key=lambda idx: (
            float(avg_norm[idx]),
            float(avg_rank[idx]),
            float(sweep_rows[idx]["temperature"]),
        ),
    )
    best_row = dict(sweep_rows[best_idx])
    best_row["composite_avg_rank"] = float(avg_rank[best_idx])
    best_row["composite_avg_norm"] = float(avg_norm[best_idx])
    return best_row


def _metrics(labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    values = compute_reliability_summary(labels, probs, n_bins=15)
    return {key: float(values[key]) for key in METRIC_KEYS}


def fit_temperature(labels: np.ndarray, probs: np.ndarray) -> float:
    """Select T by normalized ECE, NLL, Brier and AURC, with rank as a tiebreaker."""
    rows = []
    for temp in np.arange(0.5, 1.85, 0.1):
        adjusted = _apply_temperature_to_probs(probs, float(temp))
        rows.append(
            {"temperature": round(float(temp), 6), **_metrics(labels, adjusted)}
        )
    return float(_select_composite_best_row(rows)["temperature"])


def calibrate_folds(
    fold_dirs: Sequence[Path], output: Path, file_paths, labels
) -> float:
    """Pool each utterance once and write raw and calibrated OOF predictions."""
    frames = []
    for fold, directory in enumerate(fold_dirs, start=1):
        frame = pd.read_csv(directory / "results" / "predictions.csv")
        split = json.loads(
            (directory / "split_indices.json").read_text(encoding="utf-8")
        )
        if (
            not frame["fold"].eq(fold).all()
            or frame["dataset_index"].tolist() != split["val"]
        ):
            raise ValueError(
                f"Prediction rows do not match the validation split in {directory}"
            )
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    indices = data["dataset_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(np.sort(indices), np.arange(len(file_paths))):
        raise ValueError("OOF predictions must cover each dataset index exactly once.")
    y = data["true_label"].to_numpy(dtype=np.int64)
    if not np.array_equal(np.asarray(labels)[indices], y) or data[
        "file_path"
    ].tolist() != [str(file_paths[i]) for i in indices]:
        raise ValueError(
            "The folds do not share the same dataset inventory and labels."
        )

    columns = [f"prob_{i}" for i in range(len(np.unique(labels)))]
    probs = validate_probabilities(data[columns].to_numpy())
    temperature = fit_temperature(y, probs)
    scaled = _apply_temperature_to_probs(probs, temperature)
    calibrated = data[["fold", "dataset_index", "file_path", "true_label"]].copy()
    calibrated["pred_label"] = scaled.argmax(axis=1)
    calibrated[columns] = scaled
    calibrated["temperature"] = temperature
    calibrated["calibrated_confidence"] = scaled.max(axis=1)
    calibrated["calibrated_predictive_entropy"] = -np.sum(
        scaled * np.log(np.clip(scaled, 1e-12, 1.0)), axis=1
    )

    output.mkdir(parents=True, exist_ok=True)
    data.to_csv(output / "oof_predictions.csv", index=False)
    calibrated.to_csv(output / "oof_predictions_calibrated.csv", index=False)
    summary = {
        "temperature": temperature,
        "n_samples": len(y),
        "before": _metrics(y, probs),
        "after": _metrics(y, scaled),
    }
    (output / "calibration.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return temperature
