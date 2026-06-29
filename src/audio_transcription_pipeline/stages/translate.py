from __future__ import annotations

from pathlib import Path
from typing import Any

from ..bedrock_client import call_context, invoke_opus47
from ..manifests import cache_valid, sha256_text, write_atomic, write_manifest
from ..prompts import TRANSLATE_PROMPT_VERSION, TRANSLATE_SYSTEM


def run_translate(rt: Any, *, human_md: Path, out_path: Path) -> dict[str, Any]:
    human_text = human_md.read_text(encoding="utf-8")
    manifest_path = out_path.with_suffix(out_path.suffix + ".manifest.json")
    expected = {
        "stage": "translate",
        "prompt_version": TRANSLATE_PROMPT_VERSION,
        "input_sha256": sha256_text(human_text),
    }
    if cache_valid(out_path, manifest_path, expected):
        return {"translate_input": 0, "translate_output": 0, "cached": True}
    with call_context(rt, "translate"):
        text, usage = invoke_opus47(
            rt,
            system=TRANSLATE_SYSTEM,
            user=f"Translate this transcript to English:\n\n<transcript>\n{human_text}\n</transcript>",
        )
    write_atomic(out_path, text)
    write_manifest(manifest_path, expected)
    return {
        "translate_input": usage.get("inputTokens", 0),
        "translate_output": usage.get("outputTokens", 0),
        "cached": False,
    }
