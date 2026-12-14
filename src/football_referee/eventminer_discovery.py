from __future__ import annotations

from typing import Any


class EventMinerDiscoveryError(RuntimeError):
    pass


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def discover_statsbomb_matches(
    document: Any,
    *,
    competition_id: int,
    season_id: int,
    metadata_path: str,
    expected_match_count: int | None,
) -> list[dict[str, Any]]:
    if not isinstance(document, list):
        raise EventMinerDiscoveryError(f"Discovery metadata {metadata_path} must be a JSON array")

    matches = []
    match_ids = set()
    for position, entry in enumerate(document):
        if not isinstance(entry, dict):
            raise EventMinerDiscoveryError(f"Discovery metadata {metadata_path} contains a non-object record")
        competition = entry.get("competition")
        season = entry.get("season")
        entry_competition_id = competition.get("competition_id") if isinstance(competition, dict) else None
        entry_season_id = season.get("season_id") if isinstance(season, dict) else None
        if entry_competition_id != competition_id or entry_season_id != season_id:
            continue
        match_id = entry.get("match_id")
        if not _integer(match_id):
            raise EventMinerDiscoveryError(f"Discovery metadata record {position} has an invalid match_id")
        if match_id in match_ids:
            raise EventMinerDiscoveryError(f"Duplicate discovered match ID: {match_id}")
        if entry.get("match_status") != "available":
            raise EventMinerDiscoveryError(f"Selected match {match_id} is not available: {entry.get('match_status')!r}")
        match_ids.add(match_id)
        matches.append({
            "match_id": match_id,
            "events_path": f"data/events/{match_id}.json",
            "metadata_path": metadata_path,
        })

    matches.sort(key=lambda match: match["match_id"])
    if not matches:
        raise EventMinerDiscoveryError(f"Discovery selected no matches for competition {competition_id}, season {season_id}")
    if expected_match_count is not None and len(matches) != expected_match_count:
        raise EventMinerDiscoveryError(
            f"Discovery selected {len(matches)} matches; expected exactly {expected_match_count}"
        )
    return matches
