# src/audio_transcription_pipeline/stages/report.py
"""Stage 60: metadata + run_report + macOS notification."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from ..applescript import build_notify_script
from ..manifests import write_atomic
from ..run_report import write_success_report


def maybe_notify(*, enabled: bool, session_title: str, duration_str: str) -> None:
    """macOS desktop notification on completion. No-op elsewhere. Safe against injection."""
    if not enabled or sys.platform != "darwin":
        return
    script = build_notify_script(session_title, duration_str)
    subprocess.run(["osascript", "-e", script], check=False, shell=False)


def run_report_stage(*, job_id: str, output_dir: Path, duration_min: float,
                     cost_usd: float, artifacts: list[dict[str, Any]],
                     totals: dict[str, Any], session_title: str,
                     notify: bool = True) -> None:
    write_success_report(
        output_dir / "run_report.md",
        job_id=job_id, duration_min=duration_min, cost_usd=cost_usd,
        artifacts=artifacts, totals=totals,
    )
    maybe_notify(enabled=notify, session_title=session_title,
                 duration_str=f"{duration_min:.0f} min")
