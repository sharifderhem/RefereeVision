from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

from .eventminer_schema import canonical_json_bytes


_FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
DEFAULT_RAW_REPOSITORY = "https://raw.githubusercontent.com/statsbomb/open-data"
DEFAULT_API_REPOSITORY = "https://api.github.com/repos/statsbomb/open-data"


class EventMinerCacheError(RuntimeError):
    pass


@dataclass(frozen=True)
class CachedDocument:
    source_path: str
    path: Path
    url: str
    sha256: str
    size_bytes: int

    def provenance(self, cache_root: Path) -> dict[str, Any]:
        try:
            local_path = self.path.resolve().relative_to(cache_root.resolve()).as_posix()
        except ValueError:
            local_path = self.path.resolve().as_posix()
        return {
            "source_path": self.source_path,
            "cache_path": local_path,
            "url": self.url,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def validate_source_path(source_path: str) -> str:
    path = PurePosixPath(source_path)
    if not source_path or path.is_absolute() or "\\" in source_path or any(part in {"", ".", ".."} for part in path.parts):
        raise EventMinerCacheError(f"Unsafe StatsBomb source path: {source_path!r}")
    return path.as_posix()


class StatsBombCache:
    def __init__(
        self,
        cache_dir: str | Path,
        commit: str,
        *,
        timeout_seconds: float = 30.0,
        raw_repository: str = DEFAULT_RAW_REPOSITORY,
        api_repository: str = DEFAULT_API_REPOSITORY,
        offline: bool = False,
    ) -> None:
        if _FULL_COMMIT.fullmatch(commit) is None:
            raise EventMinerCacheError("StatsBomb source must be pinned to a full lowercase commit SHA")
        if timeout_seconds <= 0:
            raise EventMinerCacheError("HTTP timeout must be positive")
        if not isinstance(offline, bool):
            raise EventMinerCacheError("Offline mode must be boolean")
        self.commit = commit
        self.timeout_seconds = timeout_seconds
        self.offline = offline
        self.root = Path(cache_dir).expanduser().resolve() / commit
        self.raw_base_url = f"{raw_repository.rstrip('/')}/{commit}"
        self.repository_tree_url = f"{api_repository.rstrip('/')}/git/trees/{commit}?recursive=1"
        self.repository_tree_path = "_metadata/repository-tree.json"
        self.manifest_path = self.root / "cache-manifest.json"

    def documents(self, source_paths: list[str]) -> list[CachedDocument]:
        normalized_paths = sorted(set(validate_source_path(path) for path in source_paths))
        if not self.offline:
            self.root.mkdir(parents=True, exist_ok=True)
        manifest = self._load_manifest()
        documents = []
        for source_path in normalized_paths:
            document, manifest = self._document(source_path, manifest)
            documents.append(document)
        return documents

    def cached_documents(self, source_paths: list[str]) -> list[CachedDocument]:
        normalized_paths = sorted(set(validate_source_path(path) for path in source_paths))
        manifest = self._load_manifest()
        documents = []
        for source_path in normalized_paths:
            document = self._existing_document(source_path, manifest)
            if document is not None:
                documents.append(document)
        return documents

    def repository_tree(self) -> CachedDocument:
        source_path = self.repository_tree_path
        if not self.offline:
            self.root.mkdir(parents=True, exist_ok=True)
        manifest = self._load_manifest()
        document = self._existing_document(source_path, manifest, url=self.repository_tree_url)
        if document is not None:
            return document
        if self.offline:
            raise EventMinerCacheError(
                f"Required pinned source is not available in the offline cache: {source_path}"
            )
        content = self._fetch(self.repository_tree_url)
        destination = self.root / Path(*PurePosixPath(source_path).parts)
        actual_hash = sha256_bytes(content)
        record = manifest["files"].get(source_path)
        if record is not None and actual_hash != record["sha256"]:
            raise EventMinerCacheError(f"Pinned source hash mismatch after retrieval: {source_path}")
        atomic_write_bytes(destination, content)
        manifest["files"][source_path] = {
            "url": self.repository_tree_url,
            "commit": self.commit,
            "sha256": actual_hash,
            "size_bytes": len(content),
            "retrieved_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        atomic_write_bytes(self.manifest_path, canonical_json_bytes(manifest, pretty=True))
        return self._cached_document(source_path, destination, self.repository_tree_url, actual_hash)

    def read_json(self, document: CachedDocument) -> Any:
        try:
            content = document.path.read_bytes()
        except OSError as error:
            raise EventMinerCacheError(f"Cannot read cached source {document.path}: {error}") from error
        if sha256_bytes(content) != document.sha256:
            raise EventMinerCacheError(f"Cached source changed after validation: {document.path}")
        try:
            return json.loads(content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise EventMinerCacheError(f"Malformed upstream JSON in {document.source_path}: {error}") from error

    def _load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {"schema_version": 1, "commit": self.commit, "files": {}}
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise EventMinerCacheError(f"Invalid cache provenance {self.manifest_path}: {error}") from error
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or manifest.get("commit") != self.commit:
            raise EventMinerCacheError("Cache provenance schema or commit mismatch")
        if not isinstance(manifest.get("files"), dict):
            raise EventMinerCacheError("Cache provenance files must be an object")
        return manifest

    def _existing_document(
        self,
        source_path: str,
        manifest: dict[str, Any],
        *,
        url: str | None = None,
    ) -> CachedDocument | None:
        destination = self.root / Path(*PurePosixPath(source_path).parts)
        url = url or f"{self.raw_base_url}/{quote(source_path, safe='/')}"
        record = manifest["files"].get(source_path)
        if record is not None:
            self._validate_record(record, source_path, url)
            if destination.is_file():
                actual_hash = sha256_file(destination)
                if actual_hash != record["sha256"]:
                    raise EventMinerCacheError(f"Cached source hash mismatch: {source_path}")
                if record.get("size_bytes") is not None and destination.stat().st_size != record["size_bytes"]:
                    raise EventMinerCacheError(f"Cached source size mismatch: {source_path}")
                return self._cached_document(source_path, destination, url, actual_hash)
        elif destination.exists():
            raise EventMinerCacheError(f"Cached source has no provenance record: {destination}")
        return None

    def _document(self, source_path: str, manifest: dict[str, Any]) -> tuple[CachedDocument, dict[str, Any]]:
        destination = self.root / Path(*PurePosixPath(source_path).parts)
        url = f"{self.raw_base_url}/{quote(source_path, safe='/')}"
        document = self._existing_document(source_path, manifest, url=url)
        if document is not None:
            return document, manifest
        record = manifest["files"].get(source_path)
        if self.offline:
            raise EventMinerCacheError(f"Required pinned source is not available in the offline cache: {source_path}")
        content = self._fetch(url)
        actual_hash = sha256_bytes(content)
        if record is not None and actual_hash != record["sha256"]:
            raise EventMinerCacheError(f"Pinned source hash mismatch after retrieval: {source_path}")
        atomic_write_bytes(destination, content)
        manifest["files"][source_path] = {
            "url": url,
            "commit": self.commit,
            "sha256": actual_hash,
            "size_bytes": len(content),
            "retrieved_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        atomic_write_bytes(self.manifest_path, canonical_json_bytes(manifest, pretty=True))
        return self._cached_document(source_path, destination, url, actual_hash), manifest

    def _validate_record(self, record: Any, source_path: str, url: str) -> None:
        if not isinstance(record, dict):
            raise EventMinerCacheError(f"Invalid cache provenance for {source_path}")
        if record.get("commit") != self.commit or record.get("url") != url:
            raise EventMinerCacheError(f"Cache source commit or URL mismatch: {source_path}")
        if not isinstance(record.get("sha256"), str) or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None:
            raise EventMinerCacheError(f"Invalid cached hash for {source_path}")
        if record.get("size_bytes") is not None and (not isinstance(record["size_bytes"], int) or record["size_bytes"] < 0):
            raise EventMinerCacheError(f"Invalid cached size for {source_path}")

    def _cached_document(self, source_path: str, path: Path, url: str, digest: str) -> CachedDocument:
        return CachedDocument(source_path, path, url, digest, path.stat().st_size)

    def _fetch(self, url: str) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": "football-referee-eventminer/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise EventMinerCacheError(f"Failed to retrieve pinned source {url}: {error}") from error
