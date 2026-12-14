from __future__ import annotations

import csv
import io
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from .eventminer_audit import build_audit
from .eventminer_schema import (
    canonical_json_bytes,
    canonical_jsonl_bytes,
    incident_sort_key,
    require_valid_incidents,
)


class EventMinerExportError(RuntimeError):
    pass


def _counts(incidents: list[dict[str, Any]]) -> dict[str, Any]:
    statuses = Counter(incident["record_status"] for incident in incidents)
    sanctions = Counter(incident["observed_sanction"] or "unknown" for incident in incidents)
    periods = Counter(str(incident["period"]) if incident["period"] is not None else "invalid" for incident in incidents)
    reasons = Counter(reason for incident in incidents for reason in incident["exclusion_reasons"])
    return {
        "incidents": len(incidents),
        "status": dict(sorted(statuses.items())),
        "sanction": dict(sorted(sanctions.items())),
        "period": dict(sorted(periods.items())),
        "reason": dict(sorted(reasons.items())),
    }


def build_summary(
    incidents: list[dict[str, Any]],
    match_ids: list[int],
    coverage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    matches = {
        str(match_id): _counts([incident for incident in incidents if incident["match_id"] == match_id])
        for match_id in sorted(match_ids)
    }
    summary = {
        "schema_version": 1,
        "label_kind": "statsbomb_observed_referee_decision",
        "severity_mapping": {
            "No Card": 1,
            "Yellow Card": 3,
            "Red Card": 5,
            "Second Yellow Card": 5,
            "description": "Derived BoundaryVAR compatibility mapping, not upstream MVFouls severity.",
        },
        "matches": matches,
        "total": _counts(incidents),
        "video_extraction": {
            "status": "blocked",
            "reason": "authorized_matching_footage_not_registered",
        },
    }
    if coverage is not None:
        summary["coverage"] = {
            "status": coverage["status"],
            "expected_match_count": coverage["expected_match_count"],
            "selected_match_count": coverage["selected_match_count"],
            "processed_match_count": coverage["processed_match_count"],
        }
    return summary


def exclusions_csv_bytes(incidents: list[dict[str, Any]]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["incident_id", "match_id", "root_event_uuid", "record_status", "reason"])
    for incident in sorted(incidents, key=incident_sort_key):
        for reason in incident["exclusion_reasons"]:
            writer.writerow([
                incident["incident_id"],
                incident["match_id"],
                incident["root_event_uuid"] or "",
                incident["record_status"],
                reason,
            ])
    return output.getvalue().encode("utf-8")


def validate_output_destination(output_dir: str | Path) -> Path:
    final = Path(output_dir).expanduser().resolve()
    if final.exists():
        if not final.is_dir():
            raise EventMinerExportError(f"Output destination is not a directory: {final}")
        if any(final.iterdir()):
            raise EventMinerExportError(f"Refusing existing nonempty output directory: {final}")
    return final


def export_inventory(
    output_dir: str | Path,
    inventory: dict[str, Any],
    provenance: dict[str, Any],
) -> dict[str, Path]:
    final = validate_output_destination(output_dir)
    payloads = {
        "inventory.json": canonical_json_bytes(inventory, pretty=True),
        "provenance.json": canonical_json_bytes(provenance, pretty=True),
    }
    final.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{final.name}.staging-", dir=final.parent))
    incomplete = staging / "INCOMPLETE.json"
    try:
        incomplete.write_bytes(canonical_json_bytes({"complete": False}, pretty=True))
        for name, content in payloads.items():
            (staging / name).write_bytes(content)
        for name, expected in payloads.items():
            if (staging / name).read_bytes() != expected:
                raise EventMinerExportError(f"Staged output verification failed: {name}")
        incomplete.unlink()
        if final.exists():
            final.rmdir()
        os.replace(staging, final)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return {name: final / name for name in payloads}


def export_metadata(
    output_dir: str | Path,
    incidents: list[dict[str, Any]],
    match_ids: list[int],
    assertion_audit: dict[str, Any] | None,
    provenance: dict[str, Any],
    automatic_audit: dict[str, Any] | None = None,
    coverage: dict[str, Any] | None = None,
) -> dict[str, Path]:
    final = validate_output_destination(output_dir)
    ordered = sorted(incidents, key=incident_sort_key)
    require_valid_incidents(ordered)
    if ordered != incidents:
        incidents = ordered
    audit = build_audit(assertion_audit, incidents, automatic_audit)
    payloads = {
        "incidents.jsonl": canonical_jsonl_bytes(incidents),
        "exclusions.csv": exclusions_csv_bytes(incidents),
        "summary.json": canonical_json_bytes(build_summary(incidents, match_ids, coverage), pretty=True),
        "audit.json": canonical_json_bytes(audit, pretty=True),
        "provenance.json": canonical_json_bytes(provenance, pretty=True),
    }

    final.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{final.name}.staging-", dir=final.parent))
    incomplete = staging / "INCOMPLETE.json"
    try:
        incomplete.write_bytes(canonical_json_bytes({"complete": False}, pretty=True))
        for name, content in payloads.items():
            (staging / name).write_bytes(content)
        for name, expected in payloads.items():
            if (staging / name).read_bytes() != expected:
                raise EventMinerExportError(f"Staged output verification failed: {name}")
        incomplete.unlink()
        if final.exists():
            final.rmdir()
        os.replace(staging, final)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return {name: final / name for name in payloads}
