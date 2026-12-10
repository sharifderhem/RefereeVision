from __future__ import annotations

import json
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from .eventminer_schema import IncidentValidationError, incident_sort_key, parse_period_time_ms


ASSERTION_SCHEMA_VERSION = 2
ASSERTION_KINDS = {"incident", "linked_foul_won", "source_timing"}
_FACT_ALIASES = {
    "status": "record_status",
    "label": "joint_class",
    "sanction": "observed_sanction",
    "penalty": "penalty",
    "advantage": "foul_context.advantage",
}
_COMMON_FACTS = {
    "match_id",
    "type",
    "index",
    "period",
    "timestamp",
    "period_time_ms",
    "minute",
    "second",
    "present",
    "source_present",
    "never_supervised",
}
_INCIDENT_FACTS = {
    "record_status",
    "observed_sanction",
    "joint_class",
    "severity",
    "card_present",
    "foul_payload_present",
    "raw_foul_committed",
    "supervision_eligible",
    "period_phase",
    "evidence_event_uuids",
    "related_event_uuids",
    "exclusion_reasons",
    "exclusion_reasons_include",
    "penalty",
    "foul_context.penalty",
    "foul_context.advantage",
    "foul_context.offensive",
}
_LINKED_FACTS = {"root_event_uuid", "evidence_event_uuids", "penalty"}
_KIND_FACTS = {
    "incident": _COMMON_FACTS | _INCIDENT_FACTS,
    "linked_foul_won": _COMMON_FACTS | _LINKED_FACTS,
    "source_timing": _COMMON_FACTS,
}
_TIMING_FACTS = {"period", "timestamp", "period_time_ms", "minute", "second"}


class PilotAssertionError(RuntimeError):
    pass


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise PilotAssertionError(f"Duplicate JSON object key in pilot assertions: {key}")
        result[key] = value
    return result


def load_pilot_assertions(path: str | Path, source_commit: str | None = None) -> dict[str, Any]:
    assertion_path = Path(path)
    if not assertion_path.is_file():
        raise PilotAssertionError(f"Required independent pilot assertions are missing: {assertion_path}")
    try:
        document = json.loads(
            assertion_path.read_text(encoding="utf-8"),
            object_pairs_hook=_object_without_duplicate_keys,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PilotAssertionError(f"Cannot load pilot assertions {assertion_path}: {error}") from error
    validate_assertion_schema(document, source_commit=source_commit)
    return document


def validate_assertion_schema(document: Any, source_commit: str | None = None) -> None:
    _normalize_assertions(document, source_commit=source_commit)


def _valid_uuid(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True


def _normalize_assertions(document: Any, source_commit: str | None = None) -> list[dict[str, Any]]:
    if not isinstance(document, dict):
        raise PilotAssertionError("Pilot assertions must be a JSON object")
    if document.get("schema_version") not in {1, 2, "1.0", "2.0"}:
        raise PilotAssertionError("Pilot assertion schema_version must be 2")
    assertion_commit = document.get("source_commit")
    if not isinstance(assertion_commit, str) or re.fullmatch(r"[0-9a-f]{40}", assertion_commit) is None:
        raise PilotAssertionError("Pilot assertions require a full lowercase source_commit")
    if source_commit is not None and assertion_commit != source_commit:
        raise PilotAssertionError("Pilot assertion source_commit does not match the portable config")

    entries = document.get("assertions")
    if isinstance(entries, dict):
        iterator = list(entries.items())
    elif isinstance(entries, list):
        iterator = []
        for position, entry in enumerate(entries):
            if not isinstance(entry, dict) or not isinstance(entry.get("event_uuid"), str):
                raise PilotAssertionError(f"Assertion list entry {position} requires event_uuid")
            iterator.append((entry["event_uuid"], entry))
    else:
        raise PilotAssertionError("Pilot assertions must be an object keyed by event UUID or a list")

    normalized = []
    seen_events = set()
    seen_ids = set()
    for event_uuid, entry in iterator:
        if not _valid_uuid(event_uuid):
            raise PilotAssertionError(f"Invalid assertion event UUID: {event_uuid!r}")
        if event_uuid in seen_events:
            raise PilotAssertionError(f"Duplicate assertion event UUID: {event_uuid}")
        seen_events.add(event_uuid)
        if not isinstance(entry, dict):
            raise PilotAssertionError(f"Assertion {event_uuid} must be an object")
        kind = entry.get("kind", "incident")
        if kind not in ASSERTION_KINDS:
            raise PilotAssertionError(f"Assertion {event_uuid} has unsupported kind: {kind}")
        assertion_id = entry.get("id", event_uuid)
        if not isinstance(assertion_id, str) or not assertion_id:
            raise PilotAssertionError(f"Assertion {event_uuid} id must be a nonempty string")
        if assertion_id in seen_ids:
            raise PilotAssertionError(f"Duplicate assertion id: {assertion_id}")
        seen_ids.add(assertion_id)

        expected = entry.get("expected", entry.get("expected_facts"))
        if expected is None:
            expected = {
                key: value
                for key, value in entry.items()
                if key not in {"id", "event_uuid", "kind", "description", "source_fact", "match_id"}
            }
        if not isinstance(expected, dict) or not expected:
            raise PilotAssertionError(f"Assertion {event_uuid} requires nonempty expected facts")
        if "match_id" in entry and "match_id" not in expected:
            expected = {**expected, "match_id": entry["match_id"]}
        normalized_expected = {}
        for key, value in expected.items():
            normalized_key = key[9:] if key.startswith("expected_") else key
            normalized_key = _FACT_ALIASES.get(normalized_key, normalized_key)
            if normalized_key not in _KIND_FACTS[kind]:
                raise PilotAssertionError(f"Assertion {event_uuid} kind {kind} does not support expected fact: {key}")
            if normalized_key in normalized_expected:
                raise PilotAssertionError(f"Assertion {event_uuid} duplicates expected fact: {normalized_key}")
            normalized_expected[normalized_key] = value
        expected = normalized_expected

        match_id = expected.get("match_id")
        if not isinstance(match_id, int) or isinstance(match_id, bool):
            raise PilotAssertionError(f"Assertion {event_uuid} match_id must be an integer")
        for key in ("present", "source_present", "never_supervised"):
            if key in expected and not isinstance(expected[key], bool):
                raise PilotAssertionError(f"Assertion {event_uuid} {key} must be boolean")
        if "record_status" in expected and expected["record_status"] not in {"supervised", "candidate", "unresolved", "excluded"}:
            raise PilotAssertionError(f"Assertion {event_uuid} has invalid record_status")
        for key in ("evidence_event_uuids", "related_event_uuids", "exclusion_reasons", "exclusion_reasons_include"):
            if key in expected and (
                not isinstance(expected[key], list)
                or any(not isinstance(value, str) for value in expected[key])
                or len(set(expected[key])) != len(expected[key])
            ):
                raise PilotAssertionError(f"Assertion {event_uuid} {key} must contain unique strings")
        if kind == "linked_foul_won" and not _valid_uuid(expected.get("root_event_uuid")):
            raise PilotAssertionError(f"Linked Foul Won assertion {event_uuid} requires a valid root_event_uuid")
        for text_field in ("description", "source_fact"):
            if entry.get(text_field) is not None and not isinstance(entry[text_field], str):
                raise PilotAssertionError(f"Assertion {event_uuid} {text_field} must be a string")
        normalized.append({
            "id": assertion_id,
            "event_uuid": event_uuid,
            "kind": kind,
            "match_id": match_id,
            "description": entry.get("description"),
            "source_fact": entry.get("source_fact"),
            "expected": expected,
        })
    if not normalized:
        raise PilotAssertionError("At least one independent pilot assertion is required")
    return sorted(normalized, key=lambda assertion: (assertion["event_uuid"], assertion["kind"], assertion["id"]))


def _event_type(event: dict[str, Any] | None) -> str | None:
    if not isinstance(event, dict) or not isinstance(event.get("type"), dict):
        return None
    return event["type"].get("name")


def _source_actual(event: dict[str, Any] | None) -> dict[str, Any]:
    actual = {
        "source_present": event is not None,
        "source_event_uuid": event.get("id") if event is not None else None,
        "source_type": _event_type(event),
        "source_index": event.get("index") if event is not None else None,
        "source_period": event.get("period") if event is not None else None,
        "source_timestamp": event.get("timestamp") if event is not None else None,
        "source_minute": event.get("minute") if event is not None else None,
        "source_second": event.get("second") if event is not None else None,
        "source_period_time_ms": None,
        "source_related_event_uuids": sorted(_related_events(event)),
    }
    if event is not None:
        try:
            actual["source_period_time_ms"] = parse_period_time_ms(event.get("timestamp"))
        except IncidentValidationError:
            pass
    return actual


def _raw_penalty(event: dict[str, Any] | None, kind: str) -> Any:
    if event is None:
        return None
    payload_name = "foul_won" if kind == "linked_foul_won" else "foul_committed"
    payload = event.get(payload_name)
    return payload.get("penalty") if isinstance(payload, dict) else None


def _related_events(event: dict[str, Any] | None) -> list[str]:
    if event is None or not isinstance(event.get("related_events"), list):
        return []
    return [value for value in event["related_events"] if isinstance(value, str)]


def _mismatch(fact: str, expected: Any, actual: Any) -> dict[str, Any]:
    return {"fact": fact, "expected": expected, "actual": actual}


def _compare_common(expected: dict[str, Any], actual: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    mismatches = []
    for path, expected_value in sorted(expected.items()):
        if path == "match_id":
            continue
        if path == "exclusion_reasons_include":
            reasons = actual.get("exclusion_reasons") or []
            missing = sorted(set(expected_value) - set(reasons))
            if missing:
                mismatches.append(_mismatch(path, expected_value, {"missing": missing, "actual": reasons}))
            continue
        if kind == "incident" and path in _TIMING_FACTS | {"penalty", "foul_context.penalty", "related_event_uuids"}:
            emitted_path = "penalty" if path == "foul_context.penalty" else path
            if actual.get(emitted_path) != expected_value:
                mismatches.append(_mismatch(path, expected_value, actual.get(emitted_path)))
            source_path = "source_penalty" if path in {"penalty", "foul_context.penalty"} else f"source_{path}"
            if actual.get(source_path) != expected_value:
                mismatches.append(_mismatch(source_path, expected_value, actual.get(source_path)))
            continue
        actual_path = path
        if path in {"type", "index"}:
            actual_path = f"source_{path}"
        elif kind in {"linked_foul_won", "source_timing"} and path in _TIMING_FACTS:
            actual_path = f"source_{path}"
        elif kind == "linked_foul_won" and path == "penalty":
            actual_path = "source_penalty"
        if actual.get(actual_path) != expected_value:
            mismatches.append(_mismatch(path, expected_value, actual.get(actual_path)))
    return mismatches


def execute_pilot_assertions(
    document: dict[str, Any],
    incidents: list[dict[str, Any]],
    raw_event_documents: dict[int, list[dict[str, Any]]],
    source_commit: str,
) -> dict[str, Any]:
    assertions = _normalize_assertions(document, source_commit=source_commit)
    if any(incident.get("source_commit") != source_commit for incident in incidents):
        raise PilotAssertionError("Emitted incident source commit does not match independent assertions")

    source_by_key = {}
    for match_id, events in raw_event_documents.items():
        if not isinstance(events, list):
            raise PilotAssertionError(f"Raw event document for match {match_id} must be a list")
        for event in events:
            if not isinstance(event, dict) or not isinstance(event.get("id"), str):
                raise PilotAssertionError(f"Raw event document for match {match_id} contains an invalid event")
            key = (match_id, event["id"])
            if key in source_by_key:
                raise PilotAssertionError(f"Duplicate raw source event UUID: {match_id}/{event['id']}")
            source_by_key[key] = event
    incidents_by_root = {
        (incident["match_id"], incident["root_event_uuid"]): incident
        for incident in incidents
        if isinstance(incident.get("root_event_uuid"), str)
    }

    results = []
    failures = []
    for assertion in assertions:
        event_uuid = assertion["event_uuid"]
        match_id = assertion["match_id"]
        kind = assertion["kind"]
        expected = assertion["expected"]
        source_event = source_by_key.get((match_id, event_uuid))
        incident = incidents_by_root.get((match_id, event_uuid))
        actual = _source_actual(source_event)
        actual.update({
            "present": incident is not None,
            "never_supervised": incident is None or incident["record_status"] != "supervised",
        })

        if kind == "incident":
            if incident is not None:
                for path in _TIMING_FACTS:
                    actual[path] = incident.get(path)
                for path in _INCIDENT_FACTS - {"exclusion_reasons_include", "penalty"}:
                    if path.startswith("foul_context."):
                        actual[path.removeprefix("foul_context.")] = incident["foul_context"].get(path.removeprefix("foul_context."))
                    else:
                        actual[path] = incident.get(path)
                actual["penalty"] = incident["foul_context"].get("penalty")
            actual["source_penalty"] = _raw_penalty(source_event, kind)
        elif kind == "linked_foul_won":
            root_uuid = expected["root_event_uuid"]
            root_source = source_by_key.get((match_id, root_uuid))
            root_incident = incidents_by_root.get((match_id, root_uuid))
            directly_linked = (
                event_uuid in _related_events(root_source)
                or root_uuid in _related_events(source_event)
            )
            actual["root_event_uuid"] = root_uuid if directly_linked else None
            actual["evidence_event_uuids"] = root_incident.get("evidence_event_uuids") if root_incident is not None else None
            actual["source_penalty"] = _raw_penalty(source_event, kind)
        mismatches = _compare_common(expected, actual, kind)
        if kind == "linked_foul_won" and not actual["never_supervised"] and "never_supervised" not in expected:
            mismatches.append(_mismatch("never_supervised", True, False))

        result = {
            "id": assertion["id"],
            "event_uuid": event_uuid,
            "kind": kind,
            "match_id": match_id,
            "description": assertion["description"],
            "source_fact": assertion["source_fact"],
            "status": "passed" if not mismatches else "failed",
            "expected": expected,
            "actual": actual,
            "mismatches": mismatches,
        }
        results.append(result)
        if mismatches:
            failures.append(f"{assertion['id']}: " + ", ".join(mismatch["fact"] for mismatch in mismatches))
    if failures:
        raise PilotAssertionError("Independent pilot assertions failed: " + "; ".join(failures))
    kind_counts = Counter(assertion["kind"] for assertion in assertions)
    return {
        "schema_version": ASSERTION_SCHEMA_VERSION,
        "source_commit": source_commit,
        "status": "passed",
        "count": len(results),
        "counts_by_kind": dict(sorted(kind_counts.items())),
        "results": results,
    }


def build_audit(assertion_audit: dict[str, Any], incidents: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(incidents, key=incident_sort_key)
    supervised = [incident for incident in ordered if incident["record_status"] == "supervised"]
    return {
        "schema_version": 1,
        "status": "passed",
        "independent_assertions": assertion_audit,
        "validation": [
            {
                "check": "incident_schema_and_supervision_contract",
                "status": "passed",
                "records_checked": len(ordered),
            },
            {
                "check": "unique_incident_and_root_identifiers",
                "status": "passed",
                "records_checked": len(ordered),
            },
            {
                "check": "clean_supervised_label_contract",
                "status": "passed",
                "records_checked": len(supervised),
            },
            {
                "check": "canonical_cross_record_order",
                "status": "passed",
                "records_checked": len(ordered),
            },
        ],
    }
