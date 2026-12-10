from __future__ import annotations

from copy import deepcopy
from typing import Any

from .eventminer_schema import (
    IncidentValidationError,
    SANCTION_JOINT_CLASS,
    SANCTION_SEVERITY,
    parse_period_time_ms,
)


class StatsBombAdaptationError(RuntimeError):
    pass


def _event_type(event: Any) -> str | None:
    if not isinstance(event, dict):
        return None
    event_type = event.get("type")
    if not isinstance(event_type, dict):
        return None
    name = event_type.get("name")
    return name if isinstance(name, str) else None


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _related_ids(event: dict[str, Any]) -> tuple[list[str], bool]:
    related = event.get("related_events", [])
    if related is None:
        return [], True
    if not isinstance(related, list) or any(not isinstance(value, str) or not value for value in related):
        return [], False
    return sorted(set(related)), True


def _explicit_foul_won_reference(payload: dict[str, Any]) -> str | None:
    for key in ("foul_won_uuid", "foul_won_id"):
        value = payload.get(key)
        if isinstance(value, str):
            return value
    value = payload.get("foul_won")
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("id"), str):
        return value["id"]
    return None


def _sanction(payload: Any, payload_present: bool) -> tuple[str | None, bool, bool]:
    if not payload_present:
        return "No Card", False, True
    if not isinstance(payload, dict):
        return None, False, False
    card = payload.get("card")
    if card is None:
        return "No Card", False, True
    if isinstance(card, dict):
        name = card.get("name")
    elif isinstance(card, str):
        name = card
    else:
        name = None
    return name if isinstance(name, str) and name else None, True, name in SANCTION_SEVERITY


def _context(event: dict[str, Any], key: str) -> dict[str, Any]:
    value = event.get(key)
    return deepcopy(value) if isinstance(value, dict) else {}


def _counterparts_consistent(root: dict[str, Any], counterparts: list[dict[str, Any]]) -> bool:
    for counterpart in counterparts:
        for field in ("period", "timestamp", "minute", "second"):
            if root.get(field) != counterpart.get(field):
                return False
        root_payload = root.get("foul_committed")
        won_payload = counterpart.get("foul_won")
        if isinstance(root_payload, dict) and isinstance(won_payload, dict):
            if "penalty" in root_payload and "penalty" in won_payload and root_payload["penalty"] != won_payload["penalty"]:
                return False
    return True


def adapt_statsbomb_events(
    events: Any,
    *,
    match_id: int,
    match_metadata: dict[str, Any],
    source_commit: str,
    input_hashes: dict[str, str],
    pre_roll_seconds: float,
    post_roll_seconds: float,
    provenance_fields: dict[str, Any],
) -> list[dict[str, Any]]:
    if not isinstance(events, list):
        raise StatsBombAdaptationError(f"StatsBomb events for match {match_id} must be a JSON array")
    if any(not isinstance(event, dict) for event in events):
        raise StatsBombAdaptationError(f"StatsBomb events for match {match_id} contain a non-object event")

    by_uuid: dict[str, dict[str, Any]] = {}
    for event in events:
        event_uuid = event.get("id")
        if isinstance(event_uuid, str):
            if event_uuid in by_uuid:
                raise StatsBombAdaptationError(f"Duplicate upstream event UUID in match {match_id}: {event_uuid}")
            by_uuid[event_uuid] = event

    roots = [event for event in events if _event_type(event) == "Foul Committed"]
    root_uuids = {event["id"] for event in roots if isinstance(event.get("id"), str)}
    reverse_links: dict[str, set[str]] = {root_uuid: set() for root_uuid in root_uuids}
    for event in events:
        if _event_type(event) != "Foul Won" or not isinstance(event.get("id"), str):
            continue
        related, valid = _related_ids(event)
        if not valid:
            continue
        for target_uuid in related:
            if target_uuid in root_uuids:
                reverse_links[target_uuid].add(event["id"])

    incidents = []
    for source_position, root in enumerate(roots):
        incidents.append(
            _adapt_root(
                root,
                source_position=source_position,
                match_id=match_id,
                match_metadata=match_metadata,
                source_commit=source_commit,
                input_hashes=input_hashes,
                pre_roll_seconds=pre_roll_seconds,
                post_roll_seconds=post_roll_seconds,
                provenance_fields=provenance_fields,
                by_uuid=by_uuid,
                reverse_links=reverse_links,
            )
        )
    return incidents


def _adapt_root(
    root: dict[str, Any],
    *,
    source_position: int,
    match_id: int,
    match_metadata: dict[str, Any],
    source_commit: str,
    input_hashes: dict[str, str],
    pre_roll_seconds: float,
    post_roll_seconds: float,
    provenance_fields: dict[str, Any],
    by_uuid: dict[str, dict[str, Any]],
    reverse_links: dict[str, set[str]],
) -> dict[str, Any]:
    root_uuid = root.get("id") if isinstance(root.get("id"), str) else None
    incident_id = (
        f"statsbomb:{match_id}:{root_uuid}"
        if root_uuid is not None
        else f"statsbomb:{match_id}:invalid-root-{source_position}"
    )
    event_index = root.get("index") if _integer(root.get("index")) else None
    period = root.get("period") if _integer(root.get("period")) else None
    timestamp = root.get("timestamp") if isinstance(root.get("timestamp"), str) else None
    minute = root.get("minute") if _integer(root.get("minute")) else None
    second = root.get("second") if _integer(root.get("second")) else None
    payload_present = "foul_committed" in root
    payload = root.get("foul_committed")
    raw_payload = deepcopy(payload) if payload_present else None
    sanction, card_present, supported_card = _sanction(payload, payload_present)
    advantage = isinstance(payload, dict) and payload.get("advantage") is True

    reasons: set[str] = set()
    if root_uuid is None:
        reasons.add("invalid_root_event")
    if event_index is None:
        reasons.add("invalid_event_index")
    if period is None or period not in {1, 2, 3, 4, 5}:
        reasons.add("invalid_period")
    if period == 5:
        reasons.add("shootout_period_excluded")

    period_time_ms = None
    try:
        period_time_ms = parse_period_time_ms(root.get("timestamp"))
    except IncidentValidationError:
        reasons.add("invalid_timestamp")
    if minute is None or second is None:
        reasons.add("invalid_match_clock")
    if payload_present and not isinstance(raw_payload, dict):
        reasons.add("invalid_foul_payload")
    if advantage:
        reasons.add("advantage_callback_unverifiable")
    if payload_present and not supported_card:
        reasons.add("unsupported_card")

    related, valid_related = _related_ids(root)
    if not valid_related:
        reasons.add("invalid_related_events")
        related = []
    counterpart_ids = set(reverse_links.get(root_uuid or "", set()))
    explicit_reference = _explicit_foul_won_reference(payload) if isinstance(payload, dict) else None
    if explicit_reference is not None:
        target = by_uuid.get(explicit_reference)
        if target is None:
            reasons.add("foul_won_target_absent")
        elif _event_type(target) != "Foul Won":
            reasons.add("foul_won_target_wrong_type")
        else:
            counterpart_ids.add(explicit_reference)

    for target_uuid in related:
        target = by_uuid.get(target_uuid)
        if target is None:
            reasons.add("foul_won_target_absent")
        elif _event_type(target) == "Foul Won":
            counterpart_ids.add(target_uuid)

    counterparts = sorted(
        (by_uuid[event_uuid] for event_uuid in counterpart_ids),
        key=lambda event: event["id"],
    )
    if len(counterparts) > 1:
        reasons.add("multiple_foul_won_counterparts")
    if counterparts and not _counterparts_consistent(root, counterparts):
        reasons.add("inconsistent_foul_won_evidence")

    unresolved_reasons = reasons - {"shootout_period_excluded"}
    if unresolved_reasons:
        status = "unresolved"
    elif reasons:
        status = "excluded"
    else:
        status = "supervised"
    supervised = status == "supervised"

    evidence_uuids = sorted(set(counterpart_ids) | ({root_uuid} if root_uuid is not None else set()))
    foul_context = {
        "type": deepcopy(raw_payload.get("type")) if isinstance(raw_payload, dict) else None,
        "penalty": raw_payload.get("penalty") if isinstance(raw_payload, dict) else None,
        "advantage": raw_payload.get("advantage") if isinstance(raw_payload, dict) else None,
        "offensive": raw_payload.get("offensive") if isinstance(raw_payload, dict) else None,
    }
    period_phase = {1: "regulation", 2: "regulation", 3: "extra_time", 4: "extra_time", 5: "shootout"}.get(period, "unknown")
    return {
        "incident_id": incident_id,
        "match_id": match_id,
        "upstream_source": "statsbomb_open_data",
        "source_commit": source_commit,
        "root_event_uuid": root_uuid,
        "event_index": event_index,
        "evidence_event_uuids": evidence_uuids,
        "record_status": status,
        "exclusion_reasons": sorted(reasons),
        "period": period,
        "period_phase": period_phase,
        "timestamp": timestamp,
        "period_time_ms": period_time_ms,
        "minute": minute,
        "second": second,
        "pre_roll_seconds": pre_roll_seconds,
        "post_roll_seconds": post_roll_seconds,
        "media_timestamps": {},
        "synchronization": {
            "status": "not_run",
            "confidence": None,
            "evidence": [],
            "reason": "metadata_only",
        },
        "match_metadata": deepcopy(match_metadata),
        "team": _context(root, "team"),
        "opponent_team": _context(root, "opponent_team"),
        "player": _context(root, "player"),
        "position": _context(root, "position"),
        "location": deepcopy(root.get("location")),
        "possession": root.get("possession"),
        "possession_team": _context(root, "possession_team"),
        "play_pattern": _context(root, "play_pattern"),
        "related_event_uuids": related,
        "foul_context": foul_context,
        "raw_event": deepcopy(root),
        "raw_foul_committed": raw_payload,
        "foul_payload_present": payload_present,
        "foul_won_events": deepcopy(counterparts),
        "card_present": card_present,
        "observed_sanction": sanction,
        "joint_class": SANCTION_JOINT_CLASS.get(sanction) if supervised else None,
        "severity": SANCTION_SEVERITY.get(sanction) if supervised else None,
        "no_offence": None,
        "between": None,
        "severity_2": None,
        "severity_4": None,
        "var_status": "unknown",
        "label_kind": "statsbomb_observed_referee_decision",
        "mapping_version": "statsbomb_observed_referee_decision_v1",
        "supervision_eligible": supervised,
        "views": [],
        "view_timings": [],
        "manifest_schema_version": "1.0",
        "input_hashes": dict(sorted(input_hashes.items())),
        "dirty_worktree": provenance_fields.get("dirty_worktree"),
        "package_revision": provenance_fields.get("package_revision"),
        "code_revision": provenance_fields.get("code_revision"),
        "exporter_version": "1.0",
    }
