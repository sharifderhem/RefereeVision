from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .eventminer_audit import execute_pilot_assertions, load_pilot_assertions
from .eventminer_cache import EventMinerCacheError, StatsBombCache, sha256_file
from .eventminer_export import export_metadata, validate_output_destination
from .eventminer_schema import EXPORTER_VERSION, require_valid_incidents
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
    if not isinstance(source, dict) or source.get("adapter") != "statsbomb":
        raise EventMinerError("source.adapter must be statsbomb")
    if not isinstance(export, dict) or not isinstance(matches, list) or not matches:
        raise EventMinerError("EventMiner config requires export and nonempty matches sections")

    source["cache_dir"] = str(_resolve_path(config_path, source.get("cache_dir"), "source.cache_dir"))
    license_path = source.get("license_path", "LICENSE.pdf")
    if license_path != "LICENSE.pdf":
        raise EventMinerError("source.license_path must be the pinned LICENSE.pdf")
    timeout = source.get("http_timeout_seconds", 30)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise EventMinerError("source.http_timeout_seconds must be positive")
    source["http_timeout_seconds"] = timeout
    export["output_dir"] = str(_resolve_path(config_path, export.get("output_dir"), "export.output_dir"))
    export["pre_roll_seconds"] = _number(export.get("pre_roll_seconds"), "export.pre_roll_seconds")
    export["post_roll_seconds"] = _number(export.get("post_roll_seconds"), "export.post_roll_seconds")
    config["assertions_path"] = str(_resolve_path(config_path, config.get("assertions_path"), "assertions_path"))
    config["config_path"] = str(config_path)
    config["repository_root"] = str(_repository_root(config_path))

    match_ids = set()
    for position, match in enumerate(matches):
        if not isinstance(match, dict) or isinstance(match.get("match_id"), bool) or not isinstance(match.get("match_id"), int):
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


def run_eventminer(config_path: str | Path, output_dir: str | Path | None = None) -> dict[str, Any]:
    config = load_eventminer_config(config_path)
    final_output = Path(output_dir).expanduser().resolve() if output_dir is not None else Path(config["export"]["output_dir"])
    repository_root = Path(config["repository_root"])
    if _inside(final_output, repository_root / "original_studio"):
        raise EventMinerError("Output directory cannot be inside preserved original_studio")
    validate_output_destination(final_output)
    assertions = load_pilot_assertions(config["assertions_path"], source_commit=config["source"].get("commit"))

    source = config["source"]
    try:
        cache = StatsBombCache(
            source["cache_dir"],
            source["commit"],
            timeout_seconds=source["http_timeout_seconds"],
        )
        required_paths = ["LICENSE.pdf"]
        for match in config["matches"]:
            required_paths.extend([match["events_path"], match["metadata_path"]])
        documents = cache.documents(required_paths)
        by_source_path = {document.source_path: document for document in documents}
        revisions = _source_revisions(repository_root)
        provenance_fields = {
            "dirty_worktree": revisions["dirty_worktree"],
            "package_revision": revisions["package_revision"],
            "code_revision": revisions["git_revision"],
        }
        incidents = []
        raw_event_documents = {}
        resolved_inputs = []
        for match in sorted(config["matches"], key=lambda item: item["match_id"]):
            match_id = match["match_id"]
            event_document = by_source_path[match["events_path"]]
            metadata_document = by_source_path[match["metadata_path"]]
            metadata = _match_metadata(cache.read_json(metadata_document), match_id)
            events = cache.read_json(event_document)
            if not isinstance(events, list):
                raise EventMinerError(f"Events for match {match_id} must be a JSON array")
            raw_event_documents[match_id] = events
            input_hashes = {
                "events": event_document.sha256,
                "match_metadata": metadata_document.sha256,
            }
            incidents.extend(
                adapt_statsbomb_events(
                    events,
                    match_id=match_id,
                    match_metadata=metadata,
                    source_commit=source["commit"],
                    input_hashes=input_hashes,
                    pre_roll_seconds=config["export"]["pre_roll_seconds"],
                    post_roll_seconds=config["export"]["post_roll_seconds"],
                    provenance_fields=provenance_fields,
                )
            )
            resolved_inputs.append({
                "match_id": match_id,
                "events": str(event_document.path),
                "match_metadata": str(metadata_document.path),
                "events_sha256": event_document.sha256,
                "match_metadata_sha256": metadata_document.sha256,
            })
    except (EventMinerCacheError, StatsBombAdaptationError) as error:
        raise EventMinerError(str(error)) from error

    require_valid_incidents(incidents)
    assertion_audit = execute_pilot_assertions(
        assertions,
        incidents,
        raw_event_documents,
        source["commit"],
    )
    config_file = Path(config["config_path"])
    license_document = by_source_path["LICENSE.pdf"]
    raw_files = [document.provenance(Path(source["cache_dir"])) for document in documents]
    created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    provenance = {
        "schema_version": 1,
        "created_at": created_at,
        "output_path": str(final_output),
        "canonicalization": {
            "run_specific_fields": ["created_at", "output_path"],
            "method": "Remove only these two fields, then compare canonical JSON; every scientific and input field remains unchanged.",
        },
        "experiment": config.get("experiment", {}),
        "source_config": {
            "path": _portable_path(config_file, repository_root),
            "sha256": hashlib.sha256(config_file.read_bytes()).hexdigest(),
        },
        "resolved_inputs": resolved_inputs,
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
        "assertions_sha256": hashlib.sha256(Path(config["assertions_path"]).read_bytes()).hexdigest(),
        "media": {
            "status": "blocked",
            "reason": "No authorized matching footage is registered in this metadata milestone.",
        },
    }
    paths = export_metadata(
        final_output,
        incidents,
        [match["match_id"] for match in config["matches"]],
        assertion_audit,
        provenance,
    )
    return {"summary": json.loads(paths["summary.json"].read_text(encoding="utf-8")), "paths": paths}
