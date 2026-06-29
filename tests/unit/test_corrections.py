# tests/unit/test_corrections.py
import json
from pathlib import Path

from audio_transcription_pipeline.corrections import apply_corrections, load_corrections


def _write_jsonl(path: Path, entries: list[dict]):
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")


def test_load_corrections_returns_empty_when_missing(tmp_path: Path):
    assert load_corrections(tmp_path / "missing.jsonl") == []


def test_load_corrections_parses_valid_entries(tmp_path: Path):
    p = tmp_path / "c.jsonl"
    _write_jsonl(
        p,
        [
            {
                "chunk_index": 0,
                "original": "next",
                "corrected": "nxt",
                "reason": "typo",
                "recorded_at": "2026-05-02T00:00:00Z",
            },
            {
                "chunk_index": 1,
                "original": "session",
                "corrected": "Session",
                "reason": "caps",
                "recorded_at": "2026-05-02T00:00:00Z",
            },
        ],
    )
    entries = load_corrections(p)
    assert len(entries) == 2
    assert entries[0]["chunk_index"] == 0
    assert entries[1]["match_type"] == "first"  # default


def test_load_corrections_tolerates_trailing_invalid_line(tmp_path: Path):
    p = tmp_path / "c.jsonl"
    p.write_text(
        json.dumps(
            {"chunk_index": 0, "original": "x", "corrected": "y", "reason": "", "recorded_at": ""}
        )
        + "\n{"  # incomplete trailing line
    )
    entries = load_corrections(p)
    assert len(entries) == 1  # trailing invalid line dropped with warning


def test_apply_corrections_first_match(tmp_path: Path):
    entries = [{"chunk_index": 0, "original": "next", "corrected": "nxt", "match_type": "first"}]
    corrected = apply_corrections(chunk_index=0, text="The next step next move.", entries=entries)
    assert corrected == "The nxt step next move."


def test_apply_corrections_all_match(tmp_path: Path):
    entries = [{"chunk_index": 0, "original": "next", "corrected": "nxt", "match_type": "all"}]
    corrected = apply_corrections(chunk_index=0, text="next next next", entries=entries)
    assert corrected == "nxt nxt nxt"


def test_apply_corrections_exact_match(tmp_path: Path):
    entries = [
        {"chunk_index": 0, "original": "hello", "corrected": "goodbye", "match_type": "exact"}
    ]
    assert apply_corrections(chunk_index=0, text="hello", entries=entries) == "goodbye"
    assert (
        apply_corrections(chunk_index=0, text="hello world", entries=entries) == "hello world"
    )  # not exact


def test_apply_corrections_missing_original_logs_warning(tmp_path: Path, caplog):
    import logging

    entries = [{"chunk_index": 0, "original": "missing", "corrected": "x", "match_type": "first"}]
    with caplog.at_level(logging.WARNING):
        out = apply_corrections(chunk_index=0, text="unchanged", entries=entries)
    assert out == "unchanged"
    assert any("not found" in r.message.lower() for r in caplog.records)


def test_apply_corrections_ignores_other_chunks(tmp_path: Path):
    entries = [{"chunk_index": 5, "original": "next", "corrected": "nxt", "match_type": "all"}]
    out = apply_corrections(chunk_index=0, text="next next", entries=entries)
    assert out == "next next"


def test_apply_corrections_duplicate_original_applied_in_file_order(tmp_path: Path):
    """the design notesS2 + : duplicate (chunk_index, original) entries
    apply in file-append order."""
    entries = [
        {"chunk_index": 0, "original": "foo", "corrected": "bar", "match_type": "first"},
        {"chunk_index": 0, "original": "foo", "corrected": "baz", "match_type": "first"},
    ]
    # First entry: "foo foo" -> "bar foo"; second: "bar foo" -> "bar baz"
    assert apply_corrections(chunk_index=0, text="foo foo", entries=entries) == "bar baz"
