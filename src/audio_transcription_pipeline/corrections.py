# src/audio_transcription_pipeline/corrections.py
"""Corrections overlay.

Reads output/<job_id>/corrections.jsonl (snapshot-read at Stage 30 start).
Each entry: {chunk_index, original, corrected, reason, recorded_at, match_type?}.
`match_type` defaults to 'first'; values: 'exact', 'first', 'all'.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def load_corrections(path: Path) -> list[dict[str, Any]]:
    """Snapshot-read JSONL. Tolerate exactly one invalid/unterminated trailing line."""
    p = Path(path)
    if not p.exists():
        return []
    raw = p.read_text(encoding="utf-8").splitlines()
    out: list[dict[str, Any]] = []
    for i, line in enumerate(raw):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError as e:
            if i == len(raw) - 1:
                log.warning("corrections.jsonl trailing line invalid, skipping: %s", e)
                continue
            raise  # non-trailing invalid = fatal (per SPEC)
        d.setdefault("match_type", "first")
        out.append(d)
    return out


def apply_corrections(*, chunk_index: int, text: str, entries: list[dict[str, Any]]) -> str:
    """Overlay corrections targeting chunk_index onto text. Returns new text."""
    result = text
    for e in entries:
        if e.get("chunk_index") != chunk_index:
            continue
        original = e["original"]
        corrected = e["corrected"]
        mt = e.get("match_type", "first")
        if mt == "exact":
            if result == original:
                result = corrected
        elif mt == "all":
            if original in result:
                result = result.replace(original, corrected)
            else:
                log.warning(
                    "correction original not found (chunk=%d, match=all): %r", chunk_index, original
                )
        else:  # "first" (default)
            if original in result:
                result = result.replace(original, corrected, 1)
            else:
                log.warning(
                    "correction original not found (chunk=%d, match=first): %r",
                    chunk_index,
                    original,
                )
    return result
