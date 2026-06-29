# src/audio_transcription_pipeline/manifests.py
"""Atomic writes + per-stage version manifests. See SPEC §7.3, §11.2."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def write_atomic(path: Path, content: str) -> None:
    """Write content to path atomically: write to .tmp, fsync, rename.

    Guarantees: either path has full previous content OR full new content.
    Never a partial state (SPEC §11.2).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    # write + fsync
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_atomic_bytes(path: Path, content: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_manifest(manifest_path: Path, data: dict[str, Any]) -> None:
    write_atomic(Path(manifest_path), json.dumps(data, indent=2, sort_keys=True) + "\n")


def read_manifest(manifest_path: Path) -> dict[str, Any] | None:
    p = Path(manifest_path)
    if not p.exists() or p.stat().st_size == 0:
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def cache_valid(artifact_path: Path, manifest_path: Path, expected: dict[str, Any]) -> bool:
    """Stage cache is valid iff artifact exists + size>0 + manifest matches expected fields.

    'expected' MUST contain the same keys the manifest stored (model_id, prompt_version,
    input_hashes, and any other stage-specific fields). Missing keys in the manifest
    count as mismatch.
    """
    a = Path(artifact_path)
    if not a.exists() or a.stat().st_size == 0:
        return False
    manifest = read_manifest(manifest_path)
    if manifest is None:
        return False
    for key, want in expected.items():
        if manifest.get(key) != want:
            return False
    return True
