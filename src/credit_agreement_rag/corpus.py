"""The corpus manifest (corpus/documents.toml) and its lock file (corpus/manifest.lock.json)."""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

from pydantic import BaseModel

from credit_agreement_rag.models import ManifestEntry

DEFAULT_MANIFEST = Path("corpus/documents.toml")
DEFAULT_LOCK = Path("corpus/manifest.lock.json")


def load_manifest(path: Path = DEFAULT_MANIFEST) -> list[ManifestEntry]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    entries = [ManifestEntry.model_validate(row) for row in data["documents"]]
    ids = [e.id for e in entries]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate document ids in {path}")
    return entries


class LockEntry(BaseModel):
    filename: str
    url: str
    sha256: str
    bytes: int
    fetched_at: str


class ManifestLock(BaseModel):
    documents: dict[str, LockEntry] = {}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_lock(path: Path = DEFAULT_LOCK) -> ManifestLock:
    if not path.exists():
        return ManifestLock()
    return ManifestLock.model_validate_json(path.read_text(encoding="utf-8"))


def save_lock(lock: ManifestLock, path: Path = DEFAULT_LOCK) -> None:
    """Write the lock with sorted keys and a trailing newline, so diffs stay small."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = lock.model_dump(mode="json")
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
