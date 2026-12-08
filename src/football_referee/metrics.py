from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def classification_metrics(logits: np.ndarray, labels: np.ndarray, num_labels: int) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    predictions = np.argmax(logits, axis=1)
    label_indices = list(range(num_labels))
    report = classification_report(
        labels,
        predictions,
        labels=label_indices,
        output_dict=True,
        zero_division=0,
    )
    recalls = [
        float((predictions[labels == label] == label).mean())
        for label in label_indices
        if np.any(labels == label)
    ]
    metrics = {
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
    }
    for label in label_indices:
        class_report = report[str(label)]
        for metric in ("precision", "recall", "f1-score", "support"):
            name = metric.replace("-", "_")
            metrics[f"{name}_class_{label}"] = float(class_report[metric])
    return metrics, report, confusion_matrix(labels, predictions, labels=label_indices), predictions


def trainer_metrics(num_labels: int):
    def compute(eval_pred) -> dict:
        logits, labels = eval_pred
        metrics, _, _, _ = classification_metrics(np.asarray(logits), np.asarray(labels), num_labels)
        return metrics

    return compute


def save_evaluation_artifacts(
    output_dir: str | Path,
    metrics: dict,
    report: dict,
    matrix: np.ndarray,
    logits: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
    samples: list[dict],
    label_names: list[str],
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump({"metrics": metrics, "per_class_report": report}, handle, indent=2)

    probabilities = _softmax(logits)
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["action_id", "view_count", "actual", "predicted", *label_names]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, sample in enumerate(samples):
            row = {
                "action_id": sample["action_id"],
                "view_count": sample["view_count"],
                "actual": label_names[int(labels[index])],
                "predicted": label_names[int(predictions[index])],
            }
            row.update({name: float(probabilities[index, label]) for label, name in enumerate(label_names)})
            writer.writerow(row)

    with (output_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual\\predicted", *label_names])
        for label, row in enumerate(matrix):
            writer.writerow([label_names[label], *row.tolist()])


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)
