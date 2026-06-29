"""Degenerate-loop detection for Voxtral output (§8.1).

Voxtral Small 24B occasionally loops a 10-30 char phrase until maxTokens is hit.
We do NOT cap tokens to fix this — per user directive, maxTokens stays generous.
Instead we detect the loop post-response and truncate at its start.
"""
from __future__ import annotations

from collections import Counter


def _phrase_counts(text: str, window: int, step: int) -> Counter[str]:
    return Counter(text[i : i + window] for i in range(0, len(text) - window + 1, step))


def has_degenerate_loop(text: str, window: int = 30, threshold: int = 6, step: int = 5) -> bool:
    """Return True if any <window>-char substring appears >= <threshold> times via stride <step>."""
    if len(text) < window * threshold:
        return False
    counts = _phrase_counts(text, window, step)
    return any(c >= threshold for c in counts.values())


def truncate_at_loop(text: str, window: int = 30, threshold: int = 6, step: int = 5) -> str:
    """If a degenerate loop is detected, truncate text at the first occurrence of any looping phrase."""
    if not has_degenerate_loop(text, window, threshold, step):
        return text
    counts = _phrase_counts(text, window, step)
    looping = [ph for ph, c in counts.items() if c >= threshold]
    cut = len(text)
    for ph in looping:
        idx = text.find(ph)
        if 0 <= idx < cut:
            cut = idx
    return text[:cut].rstrip()
