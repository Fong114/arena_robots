"""Weights manifest fetcher and SHA-256 resolver for arena_legged."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path

import yaml
from arena_planners.weights import ChecksumError as _PlannersChecksumError
from arena_planners.weights import Fetched, ManifestError, cache_root, fetch, manifest_path, read, sha256_file


class ChecksumError(_PlannersChecksumError, ValueError):
    """Raised when a fetched or cached weight blob fails SHA-256 verification."""


def package_dir() -> Path:
    """Return the installed or source arena_legged share directory containing weights.yaml."""
    source_root = Path(__file__).resolve().parents[1]
    if (source_root / "weights.yaml").is_file():
        return source_root
    from ament_index_python.packages import get_package_share_directory

    return Path(get_package_share_directory("arena_legged"))


def ensure_weights(manifest_dir: Path | None = None, cache: Path | None = None) -> Iterator[Fetched]:
    """Fetch and SHA-256 verify every entry in arena_legged's weights.yaml."""
    return fetch(manifest_dir or package_dir(), cache=cache)


def resolve_weights(key: str, manifest_dir: Path | None = None, cache: Path | None = None) -> Path:
    """Fetch and SHA-256 verify the one entry `key`, and return its cached blob Path inside cache_root()."""
    base = manifest_dir or package_dir()
    entries = {entry.dest: entry for entry in read(base)}
    if key not in entries:
        raise KeyError(f"Unknown weights key {key!r}, available: {sorted(entries)}")
    entry = entries[key]
    target_cache = (cache_root() if cache is None else cache).resolve()
    (item,) = (item for item in yaml.safe_load(manifest_path(base).read_text())["files"] if item["dest"] == key)
    with tempfile.TemporaryDirectory() as scratch:
        manifest_path(Path(scratch)).write_text(yaml.safe_dump({"files": [item]}))
        try:
            list(fetch(Path(scratch), cache=target_cache))
        except _PlannersChecksumError as exc:
            raise ChecksumError(str(exc)) from exc
        resolved = (Path(scratch) / entry.dest).resolve()
    if not resolved.is_relative_to(target_cache):
        raise ValueError(f"Resolved weights path {resolved} escapes cache root {target_cache}")
    actual = sha256_file(resolved)
    if actual != entry.sha256:
        raise ChecksumError(f"{resolved}: sha256 mismatch, expected {entry.sha256}, got {actual}")
    return resolved


__all__ = [
    "ChecksumError",
    "Fetched",
    "ManifestError",
    "cache_root",
    "ensure_weights",
    "fetch",
    "package_dir",
    "read",
    "resolve_weights",
]
