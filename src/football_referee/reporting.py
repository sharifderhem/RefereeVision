from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any


BASE_COLUMNS = [
    "experiment",
    "seed",
    "split",
    "samples",
    "balanced_accuracy",
    "macro_f1",
    "accuracy",
]
TRAILING_COLUMNS = ["checkpoint_source", "config_sha256", "code_revision", "run_path"]


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _first(records: list[dict], *keys: str) -> Any:
    for record in records:
        for key in keys:
            value = record.get(key)
            if value is not None:
                return value
    return None


def _number(value: Any) -> int | float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number.is_integer():
        return int(number)
    return number


def _experiment(value: Any) -> str | None:
    if isinstance(value, dict):
        value = value.get("id")
    return str(value) if value is not None else None


def _recall_name(label: str) -> str:
    if label.isdigit():
        return f"recall_class_{label}"
    if label.startswith("class_"):
        return f"recall_{label}"
    normalized = re.sub(r"[^0-9A-Za-z]+", "_", label).strip("_").lower()
    return f"recall_{normalized}" if normalized else "recall_unknown"


def normalize_run(run_dir: str | Path) -> dict:
    run_path = Path(run_dir).expanduser().resolve()
    if not run_path.is_dir():
        raise ValueError(f"Run directory does not exist: {run_path}")

    run_record = _read_json(run_path / "run.json")
    metrics_record = _read_json(run_path / "metrics.json")
    source_record = _read_json(run_path / "source.json")
    if not run_record and not metrics_record:
        raise ValueError(f"Expected run.json or metrics.json in {run_path}")

    nested_metrics = run_record.get("metrics")
    if isinstance(nested_metrics, dict):
        metrics = nested_metrics
    else:
        candidate = metrics_record.get("metrics", metrics_record) if metrics_record else run_record
        metrics = candidate if isinstance(candidate, dict) else {}
    metadata = [run_record, source_record, metrics_record, metrics]

    row = {column: None for column in [*BASE_COLUMNS, *TRAILING_COLUMNS]}
    row["experiment"] = _experiment(_first(metadata, "experiment")) or "default"
    row["seed"] = _number(_first(metadata, "seed"))
    row["split"] = _first([metrics, run_record, source_record], "split")
    row["samples"] = _number(
        _first([metrics, run_record, source_record], "samples", "validation_samples", "eval_samples")
    )
    for metric in ("balanced_accuracy", "macro_f1", "accuracy"):
        row[metric] = _number(_first([metrics, run_record], metric))

    for key, value in metrics.items():
        if key.startswith("recall_"):
            row[key] = _number(value)
    reports = [metrics_record.get("per_class_report"), run_record.get("per_class_report")]
    for report in reports:
        if not isinstance(report, dict):
            continue
        for label, values in report.items():
            if label in {"accuracy", "macro avg", "weighted avg"} or not isinstance(values, dict):
                continue
            if "recall" in values:
                row[_recall_name(str(label))] = _number(values["recall"])

    row["checkpoint_source"] = _first(
        [source_record, run_record, metrics_record], "checkpoint", "initial_checkpoint", "source"
    )
    row["config_sha256"] = _first(
        metadata, "config_sha256", "source_config_sha256", "config_hash"
    )
    row["code_revision"] = _first(metadata, "code_revision", "git_revision")
    row["run_path"] = str(run_path)
    return row


def write_comparison(run_dirs: list[str | Path], output_prefix: str | Path) -> list[Path]:
    rows = [normalize_run(run_dir) for run_dir in run_dirs]
    recall_columns = sorted({key for row in rows for key in row if key.startswith("recall_")})
    columns = [*BASE_COLUMNS, *recall_columns, *TRAILING_COLUMNS]
    prefix = Path(output_prefix).expanduser()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = [Path(f"{prefix}.csv"), Path(f"{prefix}.json"), Path(f"{prefix}.md")]

    with paths[0].open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with paths[1].open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
        handle.write("\n")

    def display(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.6f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    with paths[2].open("w", encoding="utf-8") as handle:
        handle.write("| " + " | ".join(columns) + " |\n")
        handle.write("| " + " | ".join("---" for _ in columns) + " |\n")
        for row in rows:
            handle.write("| " + " | ".join(display(row.get(column)) for column in columns) + " |\n")
    return paths
