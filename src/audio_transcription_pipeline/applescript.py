"""AppleScript escape + notification builder. See the design notesS2.

User directive: cost is NOT surfaced in notification body.
"""

from __future__ import annotations


def applescript_escape(s: str) -> str:
    """Drop control chars; escape backslash and double-quote for AppleScript literal."""
    s = "".join(c for c in s if c.isprintable())
    return s.replace("\\", "\\\\").replace('"', '\\"')


def build_notify_script(session_title: str, duration_str: str) -> str:
    """Build the osascript -e payload. Cost is NOT included (user directive)."""
    title = applescript_escape(session_title)
    dur = applescript_escape(duration_str)
    body = f"{title} · {dur}"
    return f'display notification "{body}" with title "Transcript ready" sound name "Glass"'
