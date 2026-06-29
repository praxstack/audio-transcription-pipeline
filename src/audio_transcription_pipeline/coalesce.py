"""Cross-chunk same-speaker coalescing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

BLOCK_RE = re.compile(
    r"\*\*(SPEAKER_\d\d|UNKNOWN)\s*·\s*(\d{2}):(\d{2}):(\d{2})\*\*\n(.*?)(?=\n\*\*(?:SPEAKER_\d\d|UNKNOWN)\s*·|\Z)",
    re.DOTALL,
)


@dataclass
class Block:
    speaker: str
    start_seconds: int
    text: str


def parse_blocks(md: str) -> list[Block]:
    blocks: list[Block] = []
    for m in BLOCK_RE.finditer(md):
        speaker = m.group(1)
        h, mm, s = int(m.group(2)), int(m.group(3)), int(m.group(4))
        start = h * 3600 + mm * 60 + s
        text = m.group(5).strip()
        blocks.append(Block(speaker, start, text))
    return blocks


def _render_block(b: Block) -> str:
    """Render a speaker turn block with an Obsidian block anchor ().

    The `^tHH:MM:SS` suffix lets other documents (chart.md, ACTIONS.md)
    deep-link back to the exact turn via `[[transcript.human#tHH:MM:SS|...]]`.
    """
    h = b.start_seconds // 3600
    m = (b.start_seconds % 3600) // 60
    s = b.start_seconds % 60
    ts = f"{h:02d}:{m:02d}:{s:02d}"
    return f"**{b.speaker} · {ts}**\n{b.text}\n^t{ts}"


CHUNK_SECONDS = 60  # Chunk boundary for cross-boundary merge rule


def _diarization_gap(
    prev_start: int,
    curr_start: int,
    turns: list[dict[str, Any]],
    speaker: str | None = None,
) -> float | None:
    """Compute the silence gap between prev block end and curr block start.

    Returns the gap in seconds if we can derive it from diarization, else None.
    Phase A3: lookup is speaker-scoped when `speaker` is provided — otherwise,
    overlapping turns from a different speaker (crosstalk) can poison the lookup
    and yield a bogus gap. When multiple same-speaker turns contain the probe
    point, prefer the one whose end (for prev) or start (for curr) is closest
    to the probe point so the reported gap reflects the nearest boundary.
    """
    candidates = turns if speaker is None else [t for t in turns if t.get("speaker") == speaker]

    # prev_turn_end: among same-speaker turns containing prev_start, pick the one
    # whose .end is nearest to prev_start (tightest bound on "when prev speech ended").
    prev_turn_end = None
    best_delta = None
    for t in candidates:
        if t["start"] <= prev_start < t["end"]:
            delta = t["end"] - prev_start
            if best_delta is None or delta < best_delta:
                best_delta = delta
                prev_turn_end = t["end"]
    if prev_turn_end is None:
        return None

    # curr_turn_start: among same-speaker turns containing curr_start, pick the one
    # whose .start is nearest to curr_start (tightest bound on "when curr speech began").
    curr_turn_start = None
    best_delta = None
    for t in candidates:
        if t["start"] <= curr_start < t["end"]:
            delta = curr_start - t["start"]
            if best_delta is None or delta < best_delta:
                best_delta = delta
                curr_turn_start = t["start"]
    if curr_turn_start is None:
        return None
    return float(curr_turn_start) - float(prev_turn_end)


def _same_speaker_across_chunk_boundary(
    prev_start: int, curr_start: int, speaker: str, turns: list[dict[str, Any]]
) -> bool:
    """True if prev and curr straddle a single chunk boundary AND the same speaker's
    diarization turn spans that boundary continuously."""
    # Only applies when prev and curr are in adjacent chunks (not separated by many chunks)
    if (curr_start // CHUNK_SECONDS) - (prev_start // CHUNK_SECONDS) != 1:
        return False
    # Find the chunk boundary between them (a multiple of CHUNK_SECONDS)
    boundary = ((prev_start // CHUNK_SECONDS) + 1) * CHUNK_SECONDS
    if not (prev_start < boundary <= curr_start):
        return False
    # Is there a single turn of `speaker` spanning the boundary?
    for t in turns:
        if t["speaker"] == speaker and t["start"] < boundary < t["end"]:
            return True
    return False


def coalesce_speaker_blocks(md: str, *, turns: list[dict[str, Any]]) -> str:
    """Merge consecutive same-speaker blocks when the design notes rule fires.

    Rule: merge two consecutive blocks iff same speaker AND (diarization gap ≤ 1.5s
    between their turns, OR they cross a 60s chunk boundary and the same speaker's
    diarization turn spans that boundary).

    Post-condition invariant: for any pair of consecutive blocks in the output,
    either the speakers differ, or the diarization gap is > 1.5s AND they do not
    cross a chunk boundary with continuous-same-speaker diarization.
    """
    blocks = parse_blocks(md)
    if not blocks:
        return md

    merged: list[Block] = [blocks[0]]
    for i in range(1, len(blocks)):
        prev = merged[-1]
        curr = blocks[i]
        if prev.speaker != curr.speaker:
            merged.append(curr)
            continue
        # Same speaker: check 's two merge conditions
        gap = _diarization_gap(prev.start_seconds, curr.start_seconds, turns, speaker=curr.speaker)
        close_gap = gap is not None and 0 <= gap <= 1.5
        across_boundary = _same_speaker_across_chunk_boundary(
            prev.start_seconds,
            curr.start_seconds,
            curr.speaker,
            turns,
        )
        if close_gap or across_boundary:
            prev.text = prev.text + " " + curr.text
        else:
            merged.append(curr)
    return "\n\n".join(_render_block(b) for b in merged)
