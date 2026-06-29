"""Stage 30: per-chunk humanize with corrections overlay + cross-chunk coalesce.

See SPEC §5.3, §8.3, §2.S2 D-3, §2 N4-addendum.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, FIRST_EXCEPTION, wait
from pathlib import Path
from typing import Any

from ..bedrock_client import call_context, invoke_opus47
from ..coalesce import coalesce_speaker_blocks
from ..corrections import apply_corrections
from ..errors import TranscriptionError
from ..manifests import cache_valid, sha256_text, write_atomic, write_manifest
from ..prompts import HUMANIZE_PROMPT_VERSION, HUMANIZE_SYSTEM, HUMANIZE_USER_TEMPLATE
from ..speakers import SpeakerConfig, apply_mapping
from ..spell_corrections import SpellCorrectionsConfig, render_spell_corrections_block
from ..timestamps import to_source_time


def _turns_in_window(turns: list[dict[str, Any]], start: float, end: float) -> list[dict[str, Any]]:
    out = []
    for t in turns:
        if t["end"] <= start or t["start"] >= end:
            continue
        out.append({"start": max(t["start"], start), "end": min(t["end"], end), "speaker": t["speaker"]})
    return out


def _humanize_chunk(rt, chunk_index: int, chunk_start: int, chunk_end: float,
                     corrected_text: str, turns: list[dict[str, Any]],
                     session_start_offset_seconds: int,
                     spell_corrections_block: str = "") -> tuple[str, dict]:
    window_turns = _turns_in_window(turns, chunk_start, chunk_end)
    user = HUMANIZE_USER_TEMPLATE.format(
        start=chunk_start + session_start_offset_seconds,
        end=chunk_end + session_start_offset_seconds,
        start_hms=to_source_time(chunk_start, session_start_offset_seconds),
        end_hms=to_source_time(chunk_end, session_start_offset_seconds),
        turns_json=json.dumps(window_turns, indent=2),
        corrected_text=corrected_text,
        spell_corrections_block=spell_corrections_block,
    )
    text, usage = invoke_opus47(
        rt,
        system=HUMANIZE_SYSTEM,
        user=user,
        enable_prompt_cache=True,  # OD-6 (§20.4): HUMANIZE_SYSTEM is static + ~4KB
        # Thread-safe per-call stage context (parallel N=4 workers)
        call_stage="humanize",
        call_chunk_index=chunk_index,
    )
    if not text.strip():
        # Defensive fallback: single UNKNOWN block with the raw text
        text = f"**UNKNOWN · {to_source_time(chunk_start, session_start_offset_seconds)}**\n{corrected_text}"
    return text, usage


def run_humanize(
    rt: Any,
    *,
    corrected_dir: Path,
    turns: list[dict[str, Any]],
    out_path: Path,
    session_start_offset_seconds: int,
    chunk_seconds: int = 60,
    corrections: list[dict[str, Any]] | None = None,
    concurrency: int = 4,
    speakers_config: SpeakerConfig | None = None,
    spell_corrections: SpellCorrectionsConfig | None = None,
) -> dict[str, Any]:
    """Run humanize across all corrected chunks; writes out_path atomically.

    S2.5: manifest-based cache. Input SHAs include every corrected/chunk,
    the turns list, session_start_offset_seconds, and — if provided — the
    speakers config SHA. Bumping any of these invalidates the cache.
    """
    chunks = sorted(Path(corrected_dir).glob("chunk_*.txt"))
    corrections = corrections or []
    header_lines = [
        # T3.10: cssclass frontmatter lets Obsidian apply Devanagari-aware
        # line-height (1.75) + Newsreader/Noto Serif Devanagari pair via the
        # transcription-brief.css snippet's `.transcript-human` rule.
        "---",
        "cssclass: transcript-human",
        "---",
        "",
        "# Transcript (code-switched, speaker-labeled)",
        "_Scripting: Voxtral Small 24B + Opus 4.7 script-fix._",
        "_Diarization: pyannote/speaker-diarization-community-1._",
        "",
    ]

    # S2.5: cache-key the humanize artifact. Hash every input that can affect
    # the mapped transcript: prompt version, corrected chunks, turns, offset,
    # speakers mapping. Corrections are intentionally NOT in the key so that
    # editing corrections.jsonl invalidates via the corrected/ chunk stage,
    # not here.
    manifest_path = out_path.with_suffix(out_path.suffix + ".manifest.json")
    corrected_concat_sha = sha256_text("\x00".join(c.read_text(encoding="utf-8") for c in chunks))
    import json as _json
    turns_sha = sha256_text(_json.dumps(turns, sort_keys=True, ensure_ascii=False))
    speakers_sha = speakers_config.sha256 if speakers_config is not None else "none"
    spell_corrections_sha = (
        spell_corrections.sha256 if spell_corrections is not None else "none"
    )
    expected = {
        "stage": "humanize",
        "prompt_version": HUMANIZE_PROMPT_VERSION,
        "corrected_sha256": corrected_concat_sha,
        "turns_sha256": turns_sha,
        "session_start_offset_seconds": session_start_offset_seconds,
        "speakers_sha256": speakers_sha,
        "spell_corrections_sha256": spell_corrections_sha,
    }
    if cache_valid(out_path, manifest_path, expected):
        return {
            "humanize_input": 0,
            "humanize_output": 0,
            "cached": True,
            "speaker_mapping_applied": {},
        }

    usages = [None] * len(chunks)
    outputs: list[str | None] = [None] * len(chunks)

    # Render the spell-corrections block once (string is reused across all chunks;
    # empty string when no corrections, so the prompt is byte-identical to the
    # pre-T1.3 template for sessions without a dictionary).
    spell_corrections_block = (
        render_spell_corrections_block(spell_corrections) if spell_corrections is not None else ""
    )

    # Derive end of audio from diarization turns for last-chunk cap (SPEC §8.6 last-chunk-shorter rule)
    _audio_end_seconds: float = max((float(t["end"]) for t in turns), default=float("inf"))

    def _process(i: int):
        """Run one chunk. Any error is wrapped with chunk_index in context."""
        chunk_path = chunks[i]
        chunk_start = i * chunk_seconds
        chunk_end = min(float(chunk_start + chunk_seconds), _audio_end_seconds)
        try:
            corrected_text = apply_corrections(
                chunk_index=i, text=chunk_path.read_text(encoding="utf-8"), entries=corrections,
            )
            text, usage = _humanize_chunk(rt, i, chunk_start, chunk_end, corrected_text,
                                           turns, session_start_offset_seconds,
                                           spell_corrections_block=spell_corrections_block)
        except TranscriptionError as e:
            # Preserve the original category but add chunk_index so operators can triage.
            e.context["chunk_index"] = i
            raise
        except Exception as e:
            # Wrap any non-TranscriptionError so the caller sees a clean taxonomy.
            raise TranscriptionError(
                "humanize_failed",
                chunk_index=i,
                reason=f"{type(e).__name__}: {e}",
            ) from e
        outputs[i] = text
        usages[i] = usage

    if concurrency > 1:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futures = {ex.submit(_process, i): i for i in range(len(chunks))}
            done, _ = wait(futures, return_when=FIRST_EXCEPTION)
            # If any future failed, cancel the rest and raise the first failure.
            first_exc = None
            for fut in done:
                exc = fut.exception()
                if exc is not None:
                    first_exc = exc
                    break
            if first_exc is not None:
                for fut in futures:
                    fut.cancel()
                # Wait for in-flight futures to settle so ThreadPoolExecutor exits cleanly.
                wait(futures)
                raise first_exc
            # All futures succeeded — make sure any remaining results are collected.
            for fut in futures:
                fut.result()  # will re-raise if anything snuck through (shouldn't)
    else:
        for i in range(len(chunks)):
            _process(i)

    body = "\n\n".join(o for o in outputs if o)
    coalesced = coalesce_speaker_blocks(body, turns=turns)
    # Apply speaker mapping at the presentation layer, AFTER coalesce so
    # merged same-speaker blocks get the name once per block boundary.
    mapping_counts: dict[str, int] = {}
    if speakers_config is not None and speakers_config.mapping:
        coalesced, mapping_counts = apply_mapping(coalesced, speakers_config.mapping)
    final = "\n".join(header_lines) + coalesced + "\n"
    write_atomic(out_path, final)
    write_manifest(manifest_path, expected)
    return {
        "humanize_input": sum(u.get("inputTokens", 0) for u in usages if u),
        "humanize_output": sum(u.get("outputTokens", 0) for u in usages if u),
        "cached": False,
        "speaker_mapping_applied": mapping_counts,
    }
