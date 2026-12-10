from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any


INCIDENT_SCHEMA_VERSION = "1.0"
LABEL_KIND = "statsbomb_observed_referee_decision"
MAPPING_VERSION = "statsbomb_observed_referee_decision_v1"
EXPORTER_VERSION = "1.0"
RECORD_STATUSES = {"supervised", "candidate", "unresolved", "excluded"}
SANCTION_SEVERITY = {
    "No Card": 1,
    "Yellow Card": 3,
    "Red Card": 5,
    "Second Yellow Card": 5,
}
SANCTION_JOINT_CLASS = {
    "No Card": "Offence - No Card",
    "Yellow Card": "Offence - Yellow",
    "Red Card": "Offence - Red",
    "Second Yellow Card": "Offence - Red",
}
_TIMESTAMP = re.compile(r"^(\d+):([0-5]\d):([0-5]\d)\.(\d{3})$")
_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class IncidentValidationError(ValueError):
    pass


def parse_period_time_ms(timestamp: Any) -> int:
    if not isinstance(timestamp, str):
        raise IncidentValidationError("timestamp must be a period-relative string")
    match = _TIMESTAMP.fullmatch(timestamp)
    if match is None:
        raise IncidentValidationError(f"invalid period-relative timestamp: {timestamp!r}")
    hours, minutes, seconds, milliseconds = (int(part) for part in match.groups())
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + milliseconds


def canonical_json_bytes(value: Any, *, pretty: bool = False) -> bytes:
    if pretty:
        text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    else:
        text = json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
    return (text + "\n").encode("utf-8")


def canonical_jsonl_bytes(records: list[dict[str, Any]]) -> bytes:
    return b"".join(canonical_json_bytes(record) for record in records)


def incident_sort_key(incident: dict[str, Any]) -> tuple[int, int, str, str]:
    event_index = incident.get("event_index")
    return (
        int(incident["match_id"]),
        event_index if _is_integer(event_index) else 2**63 - 1,
        incident.get("root_event_uuid") or "",
        incident["incident_id"],
    )


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def validate_incident(incident: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not isinstance(incident, dict):
        return ["incident must be an object"]

    required = {
        "incident_id",
        "match_id",
        "upstream_source",
        "source_commit",
        "root_event_uuid",
        "event_index",
        "evidence_event_uuids",
        "record_status",
        "exclusion_reasons",
        "period",
        "timestamp",
        "period_time_ms",
        "minute",
        "second",
        "pre_roll_seconds",
        "post_roll_seconds",
        "raw_event",
        "raw_foul_committed",
        "foul_payload_present",
        "card_present",
        "observed_sanction",
        "joint_class",
        "severity",
        "no_offence",
        "between",
        "severity_2",
        "severity_4",
        "var_status",
        "label_kind",
        "mapping_version",
        "supervision_eligible",
        "manifest_schema_version",
        "input_hashes",
        "dirty_worktree",
        "package_revision",
        "code_revision",
        "exporter_version",
    }
    missing = sorted(required - incident.keys())
    if missing:
        return [f"missing required fields: {', '.join(missing)}"]

    status = incident["record_status"]
    reasons = incident["exclusion_reasons"]
    sanction = incident["observed_sanction"]
    card_present = incident["card_present"]
    supervised = status == "supervised"

    _require(isinstance(incident["incident_id"], str) and bool(incident["incident_id"]), "invalid incident_id", errors)
    _require(_is_integer(incident["match_id"]), "match_id must be an integer", errors)
    _require(incident["upstream_source"] == "statsbomb_open_data", "invalid upstream_source", errors)
    _require(isinstance(incident["source_commit"], str) and len(incident["source_commit"]) == 40, "invalid source_commit", errors)
    _require(incident["root_event_uuid"] is None or isinstance(incident["root_event_uuid"], str), "invalid root_event_uuid", errors)
    _require(incident["event_index"] is None or _is_integer(incident["event_index"]), "event_index must be an integer or null", errors)
    _require(status in RECORD_STATUSES, "invalid record_status", errors)
    _require(isinstance(reasons, list) and all(isinstance(reason, str) for reason in reasons), "exclusion_reasons must be a string array", errors)
    _require(len(reasons) == len(set(reasons)), "exclusion_reasons must be unique", errors)
    _require(supervised == incident["supervision_eligible"], "supervision_eligible conflicts with record_status", errors)
    _require(not supervised or not reasons, "supervised records cannot have exclusion reasons", errors)
    _require(supervised or bool(reasons), "non-supervised records require an exclusion reason", errors)
    _require(status != "candidate", "metadata milestone cannot emit supervised candidates", errors)

    raw_event = incident["raw_event"]
    raw_payload = incident["raw_foul_committed"]
    payload_present = incident["foul_payload_present"]
    _require(isinstance(raw_event, dict), "raw_event evidence is required", errors)
    _require(isinstance(payload_present, bool), "foul_payload_present must be boolean", errors)
    _require(not payload_present or isinstance(raw_payload, dict) or not supervised, "a present supervised raw_foul_committed payload must be an object", errors)
    _require(payload_present or raw_payload is None, "an omitted foul payload must be preserved as null", errors)
    if isinstance(raw_event, dict):
        _require(payload_present == ("foul_committed" in raw_event), "foul_payload_present does not match raw evidence", errors)
        _require(raw_event.get("id") == incident["root_event_uuid"], "root_event_uuid does not match raw evidence", errors)
        raw_type = raw_event.get("type")
        _require(isinstance(raw_type, dict) and raw_type.get("name") == "Foul Committed", "incident root must be Foul Committed", errors)
        _require(raw_event.get("foul_committed") == raw_payload, "raw foul payload does not match raw evidence", errors)
        for field in ("index", "period", "timestamp", "minute", "second"):
            incident_field = "event_index" if field == "index" else field
            if incident[incident_field] is not None:
                _require(raw_event.get(field) == incident[incident_field], f"{incident_field} does not match raw evidence", errors)
    _require(isinstance(card_present, bool), "card_present must be boolean", errors)
    _require(incident["label_kind"] == LABEL_KIND, "invalid label_kind", errors)
    _require(incident["mapping_version"] == MAPPING_VERSION, "invalid mapping_version", errors)
    _require(incident["manifest_schema_version"] == INCIDENT_SCHEMA_VERSION, "invalid manifest_schema_version", errors)
    _require(incident["exporter_version"] == EXPORTER_VERSION, "invalid exporter_version", errors)
    _require(incident["var_status"] == "unknown", "VAR status must remain unknown", errors)

    for field in ("no_offence", "between", "severity_2", "severity_4"):
        _require(incident[field] is None, f"unsupported target {field} must be null", errors)

    if sanction == "No Card":
        _require(not card_present, "No Card conflicts with card_present=true", errors)
    elif isinstance(sanction, str):
        _require(card_present, "card sanction conflicts with card_present=false", errors)
    elif supervised:
        errors.append("supervised observed_sanction is required")

    if supervised:
        _require(sanction in SANCTION_SEVERITY, "unsupported supervised sanction", errors)
        if isinstance(raw_payload, dict):
            raw_card = raw_payload.get("card")
            if isinstance(raw_card, dict):
                raw_sanction = raw_card.get("name")
            elif isinstance(raw_card, str):
                raw_sanction = raw_card
            else:
                raw_sanction = "No Card" if raw_card is None else None
            _require(raw_sanction == sanction, "observed_sanction does not match raw foul payload", errors)
            _require(card_present == (raw_card is not None), "card_present does not match raw foul payload", errors)
        elif not payload_present:
            _require(sanction == "No Card" and not card_present, "an omitted foul payload must map to observed No Card", errors)
        _require(incident["severity"] == SANCTION_SEVERITY.get(sanction), "severity is not the derived 1/3/5 mapping", errors)
        _require(incident["joint_class"] == SANCTION_JOINT_CLASS.get(sanction), "invalid joint_class", errors)
        _require(_is_integer(incident["period"]) and incident["period"] in {1, 2, 3, 4}, "supervised period must be 1, 2, 3, or 4", errors)
        _require(_is_integer(incident["event_index"]), "supervised event_index is required", errors)
        _require(isinstance(incident["root_event_uuid"], str), "supervised root_event_uuid is required", errors)
        try:
            parsed_time = parse_period_time_ms(incident["timestamp"])
        except IncidentValidationError as error:
            errors.append(str(error))
        else:
            _require(incident["period_time_ms"] == parsed_time, "period_time_ms does not match raw timestamp", errors)
    else:
        _require(incident["severity"] is None, "non-supervised severity must be null", errors)
        _require(incident["joint_class"] is None, "non-supervised joint_class must be null", errors)

    period = incident["period"]
    _require(period is None or _is_integer(period), "period must be an integer or null for an invalid record", errors)
    _require(incident["period_time_ms"] is None or (_is_integer(incident["period_time_ms"]) and incident["period_time_ms"] >= 0), "period_time_ms must be a nonnegative integer or null", errors)
    if _is_integer(period) and period == 5:
        _require(not supervised and "shootout_period_excluded" in reasons, "period 5 must be excluded", errors)
    foul_context = incident.get("foul_context")
    _require(isinstance(foul_context, dict), "foul_context must be an object", errors)
    if isinstance(foul_context, dict) and foul_context.get("advantage") is True:
        _require(status == "unresolved" and "advantage_callback_unverifiable" in reasons, "advantage roots must be unresolved", errors)

    evidence = incident["evidence_event_uuids"]
    _require(isinstance(evidence, list) and all(isinstance(value, str) for value in evidence), "evidence_event_uuids must be a string array", errors)
    if isinstance(evidence, list):
        _require(len(evidence) == len(set(evidence)), "evidence_event_uuids must be unique", errors)
        if isinstance(incident["root_event_uuid"], str):
            _require(incident["root_event_uuid"] in evidence, "root UUID must be included in evidence", errors)

    hashes = incident["input_hashes"]
    _require(isinstance(hashes, dict) and bool(hashes), "input_hashes are required", errors)
    if isinstance(hashes, dict):
        for name, digest in hashes.items():
            _require(isinstance(digest, str) and _HEX_SHA256.fullmatch(digest) is not None, f"invalid input hash: {name}", errors)

    _require(isinstance(incident["pre_roll_seconds"], (int, float)) and incident["pre_roll_seconds"] >= 0, "invalid pre_roll_seconds", errors)
    _require(isinstance(incident["post_roll_seconds"], (int, float)) and incident["post_roll_seconds"] >= 0, "invalid post_roll_seconds", errors)
    return errors


def validate_incident_set(incidents: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    incident_ids: Counter[str] = Counter()
    root_ids: Counter[tuple[int, str]] = Counter()
    for position, incident in enumerate(incidents):
        for error in validate_incident(incident):
            errors.append(f"incident[{position}]: {error}")
        if isinstance(incident, dict) and isinstance(incident.get("incident_id"), str):
            incident_ids[incident["incident_id"]] += 1
        if isinstance(incident, dict) and _is_integer(incident.get("match_id")) and isinstance(incident.get("root_event_uuid"), str):
            root_ids[(incident["match_id"], incident["root_event_uuid"])] += 1
    errors.extend(f"duplicate incident_id: {incident_id}" for incident_id, count in sorted(incident_ids.items()) if count > 1)
    errors.extend(
        f"duplicate root event: {match_id}/{root_uuid}"
        for (match_id, root_uuid), count in sorted(root_ids.items())
        if count > 1
    )
    return errors


def require_valid_incidents(incidents: list[dict[str, Any]]) -> None:
    errors = validate_incident_set(incidents)
    if errors:
        raise IncidentValidationError("Incident validation failed: " + "; ".join(errors))
