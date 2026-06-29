"""Timestamp helpers for the transcript pipeline.

See the design notes (three frames) and (floor-not-round rule).
"""

from __future__ import annotations

import re

TS_RE = re.compile(r"\[(\d{2}):(\d{2}):(\d{2})\]")
SPEAKER_LABEL_RE = re.compile(r"(\*\*SPEAKER_\d\d|\*\*UNKNOWN)\s*·\s*(\d{2}):(\d{2}):(\d{2})(\*\*)")


def to_source_time(seconds: float, session_start_offset_seconds: int) -> str:
    """Prepared-relative → source-absolute HH:MM:SS string.

    Uses floor (int()) not round() per : audio pointer precision matters more
    than ±1s drift in labels. A speaker starting at 12.743s gets "00:00:12".
    """
    total = int(seconds) + session_start_offset_seconds
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def shift_timestamps(markdown: str, offset_seconds: int) -> str:
    """Shift every [HH:MM:SS] and **SPEAKER_NN · HH:MM:SS** in markdown by offset_seconds."""
    if offset_seconds == 0:
        return markdown

    def _sub_bracket(m: re.Match) -> str:
        h, mm, s = int(m.group(1)), int(m.group(2)), int(m.group(3))
        total = h * 3600 + mm * 60 + s + offset_seconds
        return f"[{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}]"

    def _sub_speaker(m: re.Match) -> str:
        prefix, h, mm, s, suffix = (
            m.group(1),
            int(m.group(2)),
            int(m.group(3)),
            int(m.group(4)),
            m.group(5),
        )
        total = h * 3600 + mm * 60 + s + offset_seconds
        return f"{prefix} · {total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}{suffix}"

    out = TS_RE.sub(_sub_bracket, markdown)
    out = SPEAKER_LABEL_RE.sub(_sub_speaker, out)
    return out
