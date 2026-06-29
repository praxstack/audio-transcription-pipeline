# src/audio_transcription_pipeline/run_report.py
"""Metadata + run_report.md writer + cost estimator (informational only).

User directive: NO cost gating, NO --max-cost-usd, NO pre-flight abort.
Cost appears only in metadata.json and run_report.md for curiosity.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .manifests import write_atomic


BEDROCK_PRICING_USD_PER_M = {
    "mistral.voxtral-small-24b-2507": {"input": 1.00, "output": 3.00},
    "us.anthropic.claude-opus-4-7":    {"input": 5.00, "output": 25.00},
    "us.anthropic.claude-opus-4-6-v1": {"input": 5.00, "output": 25.00},
}


def estimate_cost(usage_by_model: dict[str, dict[str, int]]) -> float:
    total = 0.0
    for model, tokens in usage_by_model.items():
        price = BEDROCK_PRICING_USD_PER_M.get(model)
        if not price:
            continue
        total += (tokens.get("input", 0) / 1e6) * price["input"]
        total += (tokens.get("output", 0) / 1e6) * price["output"]
    return round(total, 2)


def write_success_report(out_path: Path, *, job_id: str, duration_min: float, cost_usd: float,
                          artifacts: list[dict[str, Any]], totals: dict[str, Any]) -> None:
    lines = [
        f"# Run Report — {job_id}",
        f"_Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}_",
        "",
        f"**Duration:** {duration_min:.1f} min",
        f"**Cost estimate:** ~${cost_usd:.2f} (informational only; authoritative in AWS Cost Explorer)",
        "",
        "## Artifacts",
    ]
    for a in artifacts:
        lines.append(f"- `{a['path']}` ({a.get('size_bytes', '?')} bytes)")
    lines += ["", "## Token usage", "```json", json.dumps(totals, indent=2), "```", ""]
    write_atomic(out_path, "\n".join(lines))


def write_failure_report(out_path: Path, *, job_id: str, stage: str,
                          error_category: str, error_message: str,
                          last_completed_stage: str | None, cost_so_far: float,
                          output_dir: Path) -> None:
    body = (
        f"# Run Report (FAILED) — {job_id}\n\n"
        f"Stage failed: **{stage}**\n"
        f"Error category: `{error_category}`\n"
        f"Error message:\n```\n{error_message}\n```\n\n"
        f"Last completed stage: {last_completed_stage or 'none'}\n"
        f"Cost so far (estimate): ${cost_so_far:.2f}\n\n"
        f"## Resume\n"
        f"Re-run the exact same `transcribe-session` command. "
        f"Partial artifacts preserved at: `{output_dir}`.\n\n"
        f"Logs: `run.log`\n"
    )
    write_atomic(out_path, body)
