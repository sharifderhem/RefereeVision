from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .eventminer_audit import (
    PilotAssertionError,
    audit_statsbomb_match,
    build_automatic_audit,
    execute_pilot_assertions,
    load_pilot_assertions,
    pilot_assertion_count,
    require_valid_automatic_audit,
)
from .eventminer_cache import CachedDocument, EventMinerCacheError, StatsBombCache, sha256_file
from .eventminer_discovery import (
    EventMinerDiscoveryError,
    discover_statsbomb_competitions,
    discover_statsbomb_matches,
    discover_statsbomb_open_matches,
    statsbomb_event_sizes,
)
from .eventminer_export import export_inventory, export_metadata, validate_output_destination
from .eventminer_schema import EXPORTER_VERSION, incident_sort_key, require_valid_incidents
from .statsbomb import StatsBombAdaptationError, adapt_statsbomb_events


DEFAULT_CONFIG = "configs/experiments/eventminer-statsbomb.yaml"
DEFAULT_OUTPUT_DIR = "artifacts/eventminer/statsbomb-pilot"


class EventMinerError(RuntimeError):
    pass


def _repository_root(config_path: Path) -> Path:
    for parent in config_path.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


def _resolve_path(config_path: Path, value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise EventMinerError(f"{field} must be a nonempty path")
    path = Path(value).expanduser()
    return (config_path.parent / path).resolve() if not path.is_absolute() else path.resolve()


def _inside(path: Path, directory: Path) -> bool:
    return path == directory or directory in path.parents


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise EventMinerError(f"{field} must be a nonnegative number")
    return value


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_explicit_matches(matches: Any) -> None:
    if not isinstance(matches, list) or not matches:
        raise EventMinerError("EventMiner explicit matches must be a nonempty list")
    match_ids = set()
    for position, match in enumerate(matches):
        if not isinstance(match, dict) or not _integer(match.get("match_id")):
            raise EventMinerError(f"matches[{position}].match_id must be an integer")
        match_id = match["match_id"]
        if match_id in match_ids:
            raise EventMinerError(f"Duplicate configured match ID: {match_id}")
        match_ids.add(match_id)
        expected_events = f"data/events/{match_id}.json"
        if match.get("events_path") != expected_events:
            raise EventMinerError(f"matches[{position}].events_path must be {expected_events}")
        metadata_path = match.get("metadata_path")
        if not isinstance(metadata_path, str) or not metadata_path.startswith("data/matches/") or not metadata_path.endswith(".json"):
            raise EventMinerError(f"matches[{position}].metadata_path must be a pinned data/matches/ JSON path")
        if ".." in Path(metadata_path).parts or Path(metadata_path).is_absolute():
            raise EventMinerError(f"Unsafe match metadata path: {metadata_path}")


def _validate_discovery(discovery: Any) -> None:
    if not isinstance(discovery, dict):
        raise EventMinerError("EventMiner discovery must be a mapping")
    mode = discovery.get("mode", "competition_season")
    modes = {"competition_season", "competitions_all_seasons", "all_open"}
    if mode not in modes:
        raise EventMinerError(f"discovery.mode must be one of {', '.join(sorted(modes))}")
    if mode in {"competitions_all_seasons", "all_open"}:
        if discovery.get("metadata_path") != "data/competitions.json":
            raise EventMinerError(f"{mode} discovery.metadata_path must be data/competitions.json")
        if "competition_id" in discovery or "season_id" in discovery:
            raise EventMinerError(f"{mode} discovery cannot restrict competition_id or season_id")
        competition_ids = discovery.get("competition_ids")
        if mode == "all_open":
            if competition_ids is not None:
                raise EventMinerError("All-open discovery cannot restrict competition_ids")
        elif (
            not isinstance(competition_ids, list)
            or not competition_ids
            or any(not _integer(value) for value in competition_ids)
            or len(set(competition_ids)) != len(competition_ids)
        ):
            raise EventMinerError("competitions_all_seasons discovery.competition_ids must contain unique integers")
        expected_count = discovery.get("expected_competition_season_count")
        if expected_count is not None and (not _integer(expected_count) or expected_count <= 0):
            raise EventMinerError("discovery.expected_competition_season_count must be a positive integer or null")
    else:
        for field in ("competition_id", "season_id"):
            if not _integer(discovery.get(field)):
                raise EventMinerError(f"discovery.{field} must be an integer")
        competition_id = discovery["competition_id"]
        season_id = discovery["season_id"]
        expected_path = f"data/matches/{competition_id}/{season_id}.json"
        if discovery.get("metadata_path") != expected_path:
            raise EventMinerError(f"discovery.metadata_path must be {expected_path}")
    expected_count = discovery.get("expected_match_count")
    if expected_count is not None and (not _integer(expected_count) or expected_count <= 0):
        raise EventMinerError("discovery.expected_match_count must be a positive integer or null")
    maximum = discovery.get("max_remaining_event_download_bytes")
    if maximum is not None and (not _integer(maximum) or maximum <= 0):
        raise EventMinerError("discovery.max_remaining_event_download_bytes must be a positive integer or null")
    if mode == "competitions_all_seasons" and maximum is None:
        raise EventMinerError("competitions_all_seasons requires discovery.max_remaining_event_download_bytes")


def load_eventminer_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    try:
        with config_path.open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as error:
        raise EventMinerError(f"Cannot load EventMiner config {config_path}: {error}") from error
    if not isinstance(config, dict):
        raise EventMinerError("EventMiner config must be a mapping")
    config = deepcopy(config)
    source = config.get("source")
    export = config.get("export")
    matches = config.get("matches")
    discovery = config.get("discovery")
    if not isinstance(source, dict) or source.get("adapter") != "statsbomb":
        raise EventMinerError("source.adapter must be statsbomb")
    if not isinstance(export, dict):
        raise EventMinerError("EventMiner config requires an export section")
    if (matches is None) == (discovery is None):
        raise EventMinerError("EventMiner config requires exactly one of matches or discovery")
    if matches is not None:
        _validate_explicit_matches(matches)
    else:
        _validate_discovery(discovery)

    source["cache_dir"] = str(_resolve_path(config_path, source.get("cache_dir"), "source.cache_dir"))
    license_path = source.get("license_path", "LICENSE.pdf")
    if license_path != "LICENSE.pdf":
        raise EventMinerError("source.license_path must be the pinned LICENSE.pdf")
    timeout = source.get("http_timeout_seconds", 30)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise EventMinerError("source.http_timeout_seconds must be positive")
    source["http_timeout_seconds"] = timeout
    offline = source.get("offline", False)
    if not isinstance(offline, bool):
        raise EventMinerError("source.offline must be boolean")
    source["offline"] = offline
    export["output_dir"] = str(_resolve_path(config_path, export.get("output_dir"), "export.output_dir"))
    export["pre_roll_seconds"] = _number(export.get("pre_roll_seconds"), "export.pre_roll_seconds")
    export["post_roll_seconds"] = _number(export.get("post_roll_seconds"), "export.post_roll_seconds")
    if matches is not None or config.get("assertions_path") is not None:
        config["assertions_path"] = str(_resolve_path(config_path, config.get("assertions_path"), "assertions_path"))
    else:
        config["assertions_path"] = None
    config["config_path"] = str(config_path)
    config["repository_root"] = str(_repository_root(config_path))

    repository_root = Path(config["repository_root"])
    preserved = repository_root / "original_studio"
    for field, path_value in (("source.cache_dir", source["cache_dir"]), ("export.output_dir", export["output_dir"])):
        if _inside(Path(path_value), preserved):
            raise EventMinerError(f"{field} cannot be inside preserved original_studio")
    return config


def _git_value(repository_root: Path, arguments: list[str]) -> str | None:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _source_revisions(repository_root: Path) -> dict[str, Any]:
    revision = _git_value(repository_root, ["rev-parse", "HEAD"])
    status = _git_value(repository_root, ["status", "--porcelain", "--untracked-files=all"])
    try:
        package_revision = importlib.metadata.version("football-referee")
    except importlib.metadata.PackageNotFoundError:
        package_revision = None
    module_root = Path(__file__).parent
    module_names = [
        "eventminer.py",
        "eventminer_audit.py",
        "eventminer_cache.py",
        "eventminer_discovery.py",
        "eventminer_export.py",
        "eventminer_schema.py",
        "statsbomb.py",
    ]
    module_hashes = {name: sha256_file(module_root / name) for name in module_names}
    cli_path = repository_root / "experiments" / "mine_incidents.py"
    if cli_path.is_file():
        module_hashes["experiments/mine_incidents.py"] = sha256_file(cli_path)
    return {
        "git_revision": revision,
        "dirty_worktree": bool(status) if status is not None else None,
        "package_revision": package_revision,
        "module_sha256": dict(sorted(module_hashes.items())),
    }


def _match_metadata(document: Any, match_id: int) -> dict[str, Any]:
    if not isinstance(document, list):
        raise EventMinerError(f"Match metadata for {match_id} must be a JSON array")
    matches = [entry for entry in document if isinstance(entry, dict) and entry.get("match_id") == match_id]
    if len(matches) != 1:
        raise EventMinerError(f"Expected exactly one match metadata record for {match_id}; found {len(matches)}")
    metadata = matches[0]
    required = {"match_id", "match_date", "competition", "season", "home_team", "away_team"}
    missing = sorted(required - metadata.keys())
    if missing:
        raise EventMinerError(f"Match metadata {match_id} is missing: {', '.join(missing)}")
    return metadata


def _portable_path(path: Path, repository_root: Path) -> str:
    try:
        return path.resolve().relative_to(repository_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _discover_selected_matches(
    cache: StatsBombCache,
    discovery: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[CachedDocument], list[dict[str, Any]]]:
    mode = discovery.get("mode", "competition_season")
    if mode in {"competitions_all_seasons", "all_open"}:
        index_path = discovery["metadata_path"]
        documents = cache.documents(["LICENSE.pdf", index_path])
        by_source_path = {document.source_path: document for document in documents}
        competitions = discover_statsbomb_competitions(
            cache.read_json(by_source_path[index_path]),
            metadata_path=index_path,
        )
        if mode == "competitions_all_seasons":
            requested_ids = set(discovery["competition_ids"])
            competitions = [entry for entry in competitions if entry["competition_id"] in requested_ids]
            discovered_ids = {entry["competition_id"] for entry in competitions}
            if discovered_ids != requested_ids:
                missing = sorted(requested_ids - discovered_ids)
                raise EventMinerDiscoveryError(f"Competition index is missing requested competitions: {missing}")
        expected_competition_count = discovery.get("expected_competition_season_count")
        if expected_competition_count is not None and len(competitions) != expected_competition_count:
            raise EventMinerDiscoveryError(
                f"Discovery selected {len(competitions)} competitions/seasons; "
                f"expected exactly {expected_competition_count}"
            )
        match_documents = cache.documents([entry["metadata_path"] for entry in competitions])
        documents.extend(match_documents)
        matches = discover_statsbomb_open_matches(
            competitions,
            {document.source_path: cache.read_json(document) for document in match_documents},
        )
        expected_match_count = discovery.get("expected_match_count")
        if expected_match_count is not None and len(matches) != expected_match_count:
            raise EventMinerDiscoveryError(
                f"Discovery selected {len(matches)} matches; expected exactly {expected_match_count}"
            )
        return matches, documents, competitions

    documents = cache.documents(["LICENSE.pdf", discovery["metadata_path"]])
    by_source_path = {document.source_path: document for document in documents}
    metadata_document = by_source_path[discovery["metadata_path"]]
    matches = discover_statsbomb_matches(
        cache.read_json(metadata_document),
        competition_id=discovery["competition_id"],
        season_id=discovery["season_id"],
        metadata_path=discovery["metadata_path"],
        expected_match_count=discovery["expected_match_count"],
    )
    return matches, documents, []


def _enforce_event_download_cap(
    cache: StatsBombCache,
    selected_matches: list[dict[str, Any]],
    maximum: int | None,
) -> tuple[CachedDocument | None, dict[str, Any] | None]:
    if maximum is None:
        return None, None
    tree_document = cache.repository_tree()
    event_sizes = statsbomb_event_sizes(cache.read_json(tree_document), selected_matches)
    cached_events = cache.cached_documents([match["events_path"] for match in selected_matches])
    cached_match_ids = set()
    for document in cached_events:
        match_id = int(document.path.stem)
        if document.size_bytes != event_sizes[match_id]:
            raise EventMinerDiscoveryError(
                f"Cached event size differs from pinned repository tree: {document.source_path}"
            )
        cached_match_ids.add(match_id)
    event_bytes = sum(event_sizes.values())
    cached_bytes = sum(event_sizes[match_id] for match_id in cached_match_ids)
    remaining_bytes = event_bytes - cached_bytes
    if remaining_bytes > maximum:
        raise EventMinerDiscoveryError(
            f"Remaining event download is {remaining_bytes} bytes; cap is {maximum} bytes"
        )
    return tree_document, {
        "method": "exact_sizes_from_commit_pinned_github_repository_tree",
        "selected_event_file_count": len(selected_matches),
        "selected_event_bytes": event_bytes,
        "max_remaining_event_download_bytes": maximum,
    }


def run_eventminer(
    config_path: str | Path,
    output_dir: str | Path | None = None,
    offline: bool | None = None,
) -> dict[str, Any]:
    run_started = time.perf_counter()
    config = load_eventminer_config(config_path)
    discovery_config = config.get("discovery")
    if discovery_config is not None and discovery_config.get("mode", "competition_season") == "all_open":
        raise EventMinerError("All-open discovery is inventory-only; use --inventory-only")
    final_output = Path(output_dir).expanduser().resolve() if output_dir is not None else Path(config["export"]["output_dir"])
    repository_root = Path(config["repository_root"])
    if _inside(final_output, repository_root / "original_studio"):
        raise EventMinerError("Output directory cannot be inside preserved original_studio")
    validate_output_destination(final_output)
    source = config["source"]
    effective_offline = source["offline"] if offline is None else offline
    assertions = None
    expected_assertion_count = 0
    if config["assertions_path"] is not None:
        assertions = load_pilot_assertions(config["assertions_path"], source_commit=source.get("commit"))
        expected_assertion_count = pilot_assertion_count(assertions, source["commit"])
    download_gate = None
    download_documents = []
    selected_competitions = []

    try:
        cache = StatsBombCache(
            source["cache_dir"],
            source["commit"],
            timeout_seconds=source["http_timeout_seconds"],
            offline=effective_offline,
        )
        cache_started = time.perf_counter()
        discovery_seconds = 0.0
        if config.get("discovery") is not None:
            discovery_started = time.perf_counter()
            selected_matches, metadata_documents, selected_competitions = _discover_selected_matches(
                cache,
                config["discovery"],
            )
            tree_document, download_gate = _enforce_event_download_cap(
                cache,
                selected_matches,
                config["discovery"].get("max_remaining_event_download_bytes"),
            )
            if tree_document is not None:
                download_documents.append(tree_document)
            discovery_seconds = time.perf_counter() - discovery_started
            required_paths = [document.source_path for document in metadata_documents]
            required_paths.extend(match["events_path"] for match in selected_matches)
            documents = cache.documents(required_paths)
        else:
            selected_matches = sorted(config["matches"], key=lambda match: match["match_id"])
            required_paths = ["LICENSE.pdf"]
            for match in selected_matches:
                required_paths.extend([match["events_path"], match["metadata_path"]])
            documents = cache.documents(required_paths)
        cache_preparation_seconds = time.perf_counter() - cache_started
        by_source_path = {document.source_path: document for document in documents}
        revisions = _source_revisions(repository_root)
        provenance_fields = {
            "dirty_worktree": revisions["dirty_worktree"],
            "package_revision": revisions["package_revision"],
            "code_revision": revisions["git_revision"],
        }
        incidents = []
        resolved_inputs = []
        coverage_matches = []
        match_audits = []
        assertion_results = []
        assertion_kind_counts: Counter[str] = Counter()
        metadata_documents = {}
        for match in selected_matches:
            match_started = time.perf_counter()
            match_id = match["match_id"]
            event_document = by_source_path[match["events_path"]]
            metadata_document = by_source_path[match["metadata_path"]]
            if match["metadata_path"] not in metadata_documents:
                metadata_documents[match["metadata_path"]] = cache.read_json(metadata_document)
            metadata = _match_metadata(metadata_documents[match["metadata_path"]], match_id)
            events = cache.read_json(event_document)
            if not isinstance(events, list):
                raise EventMinerError(f"Events for match {match_id} must be a JSON array")
            input_hashes = {
                "events": event_document.sha256,
                "match_metadata": metadata_document.sha256,
            }
            match_incidents = adapt_statsbomb_events(
                events,
                match_id=match_id,
                match_metadata=metadata,
                source_commit=source["commit"],
                input_hashes=input_hashes,
                pre_roll_seconds=config["export"]["pre_roll_seconds"],
                post_roll_seconds=config["export"]["post_roll_seconds"],
                provenance_fields=provenance_fields,
            )
            match_audits.append(audit_statsbomb_match(
                events,
                match_incidents,
                metadata,
                source["commit"],
                input_hashes,
            ))
            if assertions is not None:
                match_assertion_audit = execute_pilot_assertions(
                    assertions,
                    match_incidents,
                    {match_id: events},
                    source["commit"],
                    match_id=match_id,
                )
                assertion_results.extend(match_assertion_audit["results"])
                assertion_kind_counts.update(match_assertion_audit["counts_by_kind"])
            incidents.extend(match_incidents)
            status_counts = Counter(incident["record_status"] for incident in match_incidents)
            processing_seconds = time.perf_counter() - match_started
            resolved_inputs.append({
                "match_id": match_id,
                "events": str(event_document.path),
                "match_metadata": str(metadata_document.path),
                "events_sha256": event_document.sha256,
                "match_metadata_sha256": metadata_document.sha256,
            })
            coverage_matches.append({
                "match_id": match_id,
                "status": "processed",
                "events_path": match["events_path"],
                "metadata_path": match["metadata_path"],
                "events_sha256": event_document.sha256,
                "match_metadata_sha256": metadata_document.sha256,
                "root_event_count": len(match_incidents),
                "supervised_count": status_counts["supervised"],
                "processing_seconds": processing_seconds,
            })
    except (EventMinerCacheError, EventMinerDiscoveryError, StatsBombAdaptationError) as error:
        raise EventMinerError(str(error)) from error

    incidents = sorted(incidents, key=incident_sort_key)
    require_valid_incidents(incidents)
    assertion_audit = None
    if assertions is not None:
        if len(assertion_results) != expected_assertion_count:
            raise PilotAssertionError(
                f"Independent pilot assertion coverage mismatch: executed {len(assertion_results)} of {expected_assertion_count}"
            )
        assertion_audit = {
            "schema_version": 2,
            "source_commit": source["commit"],
            "status": "passed",
            "count": len(assertion_results),
            "counts_by_kind": dict(sorted(assertion_kind_counts.items())),
            "results": sorted(
                assertion_results,
                key=lambda result: (result["event_uuid"], result["kind"], result["id"]),
            ),
        }

    selected_match_ids = sorted(match["match_id"] for match in selected_matches)
    processed_match_ids = sorted(match["match_id"] for match in coverage_matches)
    expected_match_count = (
        config["discovery"]["expected_match_count"]
        if config.get("discovery") is not None
        else len(selected_match_ids)
    )
    discovery = config.get("discovery")
    discovery_mode = discovery.get("mode", "competition_season") if discovery is not None else None
    coverage = {
        "mode": "discovery" if discovery is not None else "explicit",
        "status": "complete" if processed_match_ids == selected_match_ids else "incomplete",
        "competition_id": discovery.get("competition_id") if discovery is not None else None,
        "season_id": discovery.get("season_id") if discovery is not None else None,
        "discovery_metadata_path": discovery["metadata_path"] if discovery is not None else None,
        "expected_match_count": expected_match_count,
        "selected_match_count": len(selected_match_ids),
        "processed_match_count": len(processed_match_ids),
        "selected_match_ids": selected_match_ids,
        "processed_match_ids": processed_match_ids,
        "matches": coverage_matches,
    }
    if discovery_mode == "competitions_all_seasons":
        coverage["discovery_mode"] = discovery_mode
        coverage["competition_ids"] = discovery["competition_ids"]
        coverage["competition_season_count"] = len(selected_competitions)
        coverage["competition_seasons"] = [
            {
                **competition,
                "selected_match_count": sum(
                    match["metadata_path"] == competition["metadata_path"] for match in selected_matches
                ),
                "selected_match_ids": [
                    match["match_id"] for match in selected_matches
                    if match["metadata_path"] == competition["metadata_path"]
                ],
            }
            for competition in selected_competitions
        ]
    automatic_audit = build_automatic_audit(match_audits, incidents, coverage)
    require_valid_automatic_audit(automatic_audit)

    config_file = Path(config["config_path"])
    license_document = by_source_path["LICENSE.pdf"]
    raw_files = [
        document.provenance(Path(source["cache_dir"]))
        for document in [*documents, *download_documents]
    ]
    created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    durations = {
        "cache_preparation_seconds": cache_preparation_seconds,
        "discovery_seconds": discovery_seconds,
        "match_processing_seconds": sum(match["processing_seconds"] for match in coverage_matches),
        "pre_export_seconds": time.perf_counter() - run_started,
    }
    provenance = {
        "schema_version": 1,
        "created_at": created_at,
        "output_path": str(final_output),
        "canonicalization": {
            "run_specific_fields": [
                "created_at",
                "output_path",
                "durations",
                "cache_mode",
                "coverage.matches[].processing_seconds",
            ],
            "method": "Remove the declared run-specific fields, then compare canonical JSON; every scientific and input field remains unchanged.",
        },
        "experiment": config.get("experiment", {}),
        "source_config": {
            "path": _portable_path(config_file, repository_root),
            "sha256": hashlib.sha256(config_file.read_bytes()).hexdigest(),
        },
        "resolved_inputs": resolved_inputs,
        "coverage": coverage,
        "durations": durations,
        "cache_mode": "offline" if effective_offline else "online",
        "upstream": {
            "name": "StatsBomb Open Data",
            "commit": source["commit"],
            "attribution": "StatsBomb Open Data; the Public Data User Agreement applies.",
            "agreement_version": f"pinned-commit:{source['commit']}",
            "agreement": license_document.provenance(Path(source["cache_dir"])),
            "redistribution": "Local pipeline-validation artifacts only; upstream JSON and derived annotations are not published by this exporter.",
        },
        "raw_files": raw_files,
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "package_revision": revisions["package_revision"],
            "exporter_version": EXPORTER_VERSION,
        },
        "dirty_worktree": revisions["dirty_worktree"],
        "source_code": revisions,
        "assertions_sha256": (
            hashlib.sha256(Path(config["assertions_path"]).read_bytes()).hexdigest()
            if config["assertions_path"] is not None
            else None
        ),
        "media": {
            "status": "blocked",
            "reason": "No authorized matching footage is registered in this metadata milestone.",
        },
    }
    if download_gate is not None:
        provenance["download_gate"] = download_gate
    paths = export_metadata(
        final_output,
        incidents,
        selected_match_ids,
        assertion_audit,
        provenance,
        automatic_audit=automatic_audit,
        coverage=coverage,
    )
    return {"summary": json.loads(paths["summary.json"].read_text(encoding="utf-8")), "paths": paths}


def run_eventminer_inventory(
    config_path: str | Path,
    output_dir: str | Path | None = None,
    offline: bool | None = None,
) -> dict[str, Any]:
    config = load_eventminer_config(config_path)
    discovery = config.get("discovery")
    if discovery is None:
        raise EventMinerError("Inventory requires discovery; explicit matches are not an inventory selection")
    final_output = Path(output_dir).expanduser().resolve() if output_dir is not None else Path(config["export"]["output_dir"])
    repository_root = Path(config["repository_root"])
    if _inside(final_output, repository_root / "original_studio"):
        raise EventMinerError("Output directory cannot be inside preserved original_studio")
    validate_output_destination(final_output)
    source = config["source"]
    effective_offline = source["offline"] if offline is None else offline

    try:
        cache = StatsBombCache(
            source["cache_dir"],
            source["commit"],
            timeout_seconds=source["http_timeout_seconds"],
            offline=effective_offline,
        )
        selected_matches, metadata_documents, competitions = _discover_selected_matches(cache, discovery)
        tree_document = cache.repository_tree()
        event_sizes = statsbomb_event_sizes(cache.read_json(tree_document), selected_matches)
        cached_events = cache.cached_documents([match["events_path"] for match in selected_matches])
        cached_match_ids = set()
        for document in cached_events:
            match_id = int(document.path.stem)
            if document.size_bytes != event_sizes[match_id]:
                raise EventMinerDiscoveryError(
                    f"Cached event size differs from pinned repository tree: {document.source_path}"
                )
            cached_match_ids.add(match_id)
    except (EventMinerCacheError, EventMinerDiscoveryError) as error:
        raise EventMinerError(str(error)) from error

    discovery_mode = discovery.get("mode", "competition_season")
    if not competitions:
        competitions = [{
            "competition_id": discovery["competition_id"],
            "season_id": discovery["season_id"],
            "country_name": None,
            "competition_name": None,
            "season_name": None,
            "metadata_path": discovery["metadata_path"],
        }]
    competition_coverage = []
    for competition in competitions:
        season_matches = [
            match for match in selected_matches
            if match["metadata_path"] == competition["metadata_path"]
        ]
        competition_coverage.append({
            **competition,
            "selected_match_count": len(season_matches),
            "selected_match_ids": [match["match_id"] for match in season_matches],
            "event_bytes": sum(event_sizes[match["match_id"]] for match in season_matches),
        })

    event_bytes = sum(event_sizes.values())
    cached_event_bytes = sum(event_sizes[match_id] for match_id in cached_match_ids)
    inventory_documents = [*metadata_documents, tree_document]
    metadata_bytes = sum(document.size_bytes for document in inventory_documents)
    selected_match_ids = [match["match_id"] for match in selected_matches]
    coverage = {
        "mode": discovery_mode,
        "status": "complete",
        "competition_season_count": len(competition_coverage),
        "selected_match_count": len(selected_match_ids),
        "selected_match_ids": selected_match_ids,
        "competition_seasons": competition_coverage,
    }
    storage_estimate = {
        "method": "exact_sizes_from_commit_pinned_github_repository_tree",
        "units": "bytes",
        "event_file_count": len(selected_match_ids),
        "event_bytes": event_bytes,
        "already_cached_event_file_count": len(cached_match_ids),
        "already_cached_event_bytes": cached_event_bytes,
        "remaining_event_download_file_count": len(selected_match_ids) - len(cached_match_ids),
        "remaining_event_download_bytes": event_bytes - cached_event_bytes,
        "inventory_metadata_file_count": len(inventory_documents),
        "inventory_metadata_bytes": metadata_bytes,
        "selected_cohort_cache_bytes_after_event_download": event_bytes + metadata_bytes,
        "excludes": ["cache-manifest.json", "derived_exports", "filesystem_allocation_overhead", "unrelated_cached_files"],
    }
    maximum = discovery.get("max_remaining_event_download_bytes")
    if maximum is not None:
        storage_estimate["max_remaining_event_download_bytes"] = maximum
        storage_estimate["within_download_cap"] = storage_estimate["remaining_event_download_bytes"] <= maximum
    inventory = {
        "schema_version": 1,
        "status": "complete",
        "source_commit": source["commit"],
        "coverage": coverage,
        "storage_estimate": storage_estimate,
        "event_downloads": {"status": "not_requested"},
        "failure_policy": "abort_without_promoting_partial_inventory",
    }
    revisions = _source_revisions(repository_root)
    config_file = Path(config["config_path"])
    license_document = next(document for document in metadata_documents if document.source_path == "LICENSE.pdf")
    provenance = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "output_path": str(final_output),
        "canonicalization": {
            "run_specific_fields": ["created_at", "output_path", "cache_mode"],
            "method": "Remove the declared run-specific fields, then compare canonical JSON.",
        },
        "experiment": config.get("experiment", {}),
        "source_config": {
            "path": _portable_path(config_file, repository_root),
            "sha256": hashlib.sha256(config_file.read_bytes()).hexdigest(),
        },
        "upstream": {
            "name": "StatsBomb Open Data",
            "commit": source["commit"],
            "attribution": "StatsBomb Open Data; the Public Data User Agreement applies.",
            "agreement_version": f"pinned-commit:{source['commit']}",
            "agreement": license_document.provenance(Path(source["cache_dir"])),
            "redistribution": "Local pipeline-validation artifacts only; upstream JSON and derived annotations are not published by this exporter.",
        },
        "raw_files": [
            document.provenance(Path(source["cache_dir"]))
            for document in sorted(inventory_documents, key=lambda document: document.source_path)
        ],
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "package_revision": revisions["package_revision"],
            "exporter_version": EXPORTER_VERSION,
        },
        "dirty_worktree": revisions["dirty_worktree"],
        "source_code": revisions,
        "cache_mode": "offline" if effective_offline else "online",
        "event_downloads": {"status": "not_requested"},
    }
    paths = export_inventory(final_output, inventory, provenance)
    return {
        "summary": {
            "coverage": {
                key: value for key, value in coverage.items()
                if key not in {"selected_match_ids", "competition_seasons"}
            },
            "storage_estimate": storage_estimate,
        },
        "paths": paths,
    }
