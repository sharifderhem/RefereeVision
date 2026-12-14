from __future__ import annotations

from typing import Any


class EventMinerDiscoveryError(RuntimeError):
    pass


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def discover_statsbomb_competitions(document: Any, *, metadata_path: str) -> list[dict[str, Any]]:
    if not isinstance(document, list):
        raise EventMinerDiscoveryError(f"Competition index {metadata_path} must be a JSON array")

    competitions = []
    selection_keys = set()
    required_text = ("country_name", "competition_name", "season_name")
    for position, entry in enumerate(document):
        if not isinstance(entry, dict):
            raise EventMinerDiscoveryError(f"Competition index {metadata_path} contains a non-object record")
        competition_id = entry.get("competition_id")
        season_id = entry.get("season_id")
        if not _integer(competition_id) or not _integer(season_id):
            raise EventMinerDiscoveryError(f"Competition index record {position} has an invalid competition/season ID")
        selection_key = (competition_id, season_id)
        if selection_key in selection_keys:
            raise EventMinerDiscoveryError(
                f"Duplicate competition/season in {metadata_path}: {competition_id}/{season_id}"
            )
        for field in required_text:
            if not isinstance(entry.get(field), str) or not entry[field]:
                raise EventMinerDiscoveryError(f"Competition index record {position} has an invalid {field}")
        selection_keys.add(selection_key)
        competitions.append({
            "competition_id": competition_id,
            "season_id": season_id,
            "country_name": entry["country_name"],
            "competition_name": entry["competition_name"],
            "season_name": entry["season_name"],
            "metadata_path": f"data/matches/{competition_id}/{season_id}.json",
        })
    if not competitions:
        raise EventMinerDiscoveryError(f"Competition index {metadata_path} selected no competitions/seasons")
    return sorted(competitions, key=lambda entry: (entry["competition_id"], entry["season_id"]))


def discover_statsbomb_open_matches(
    competitions: list[dict[str, Any]],
    match_documents: dict[str, Any],
) -> list[dict[str, Any]]:
    matches = []
    match_ids = set()
    for competition in competitions:
        metadata_path = competition["metadata_path"]
        document = match_documents[metadata_path]
        if not isinstance(document, list):
            raise EventMinerDiscoveryError(f"Discovery metadata {metadata_path} must be a JSON array")
        selected = discover_statsbomb_matches(
            document,
            competition_id=competition["competition_id"],
            season_id=competition["season_id"],
            metadata_path=metadata_path,
            expected_match_count=len(document),
        )
        for match in selected:
            if match["match_id"] in match_ids:
                raise EventMinerDiscoveryError(f"Duplicate discovered match ID across open data: {match['match_id']}")
            match_ids.add(match["match_id"])
            matches.append(match)
    return sorted(matches, key=lambda match: match["match_id"])


def statsbomb_event_sizes(document: Any, matches: list[dict[str, Any]]) -> dict[int, int]:
    if not isinstance(document, dict) or not isinstance(document.get("tree"), list):
        raise EventMinerDiscoveryError("Pinned repository tree must be an object containing a tree array")
    if document.get("truncated") is not False:
        raise EventMinerDiscoveryError("Pinned repository tree is truncated; exact event sizes are unavailable")

    selected_paths = {match["events_path"]: match["match_id"] for match in matches}
    sizes = {}
    for entry in document["tree"]:
        if not isinstance(entry, dict):
            raise EventMinerDiscoveryError("Pinned repository tree contains a non-object record")
        path = entry.get("path")
        if path not in selected_paths:
            continue
        if entry.get("type") != "blob" or not _integer(entry.get("size")) or entry["size"] < 0:
            raise EventMinerDiscoveryError(f"Pinned repository tree has an invalid event blob: {path}")
        if path in sizes:
            raise EventMinerDiscoveryError(f"Duplicate event path in pinned repository tree: {path}")
        sizes[path] = entry["size"]
    missing = sorted(set(selected_paths) - set(sizes))
    if missing:
        raise EventMinerDiscoveryError(f"Pinned repository tree is missing {len(missing)} selected events: {missing[:5]}")
    return {selected_paths[path]: size for path, size in sizes.items()}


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
