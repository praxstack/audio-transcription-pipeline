# tests/unit/test_manifests.py
from pathlib import Path

from audio_transcription_pipeline.manifests import cache_valid, read_manifest, write_manifest


def test_write_and_read_manifest(tmp_path: Path):
    m = {
        "stage": "humanize",
        "model_id": "us.anthropic.claude-opus-4-7",
        "prompt_version": "2026-05-02",
        "input_hashes": {"corrected_full.txt": "abc"},
    }
    path = tmp_path / ".manifests" / "humanize.json"
    write_manifest(path, m)
    assert path.exists()
    assert read_manifest(path) == m


def test_read_manifest_missing_returns_none(tmp_path: Path):
    assert read_manifest(tmp_path / "missing.json") is None


def test_cache_valid_true_when_everything_matches(tmp_path: Path):
    artifact = tmp_path / "transcript.human.md"
    artifact.write_text("content")
    manifest = tmp_path / ".manifests" / "humanize.json"
    write_manifest(
        manifest, {"model_id": "X", "prompt_version": "V", "input_hashes": {"a.txt": "h"}}
    )
    assert (
        cache_valid(
            artifact,
            manifest,
            expected={
                "model_id": "X",
                "prompt_version": "V",
                "input_hashes": {"a.txt": "h"},
            },
        )
        is True
    )


def test_cache_invalid_on_prompt_version_mismatch(tmp_path: Path):
    artifact = tmp_path / "transcript.human.md"
    artifact.write_text("content")
    manifest = tmp_path / ".manifests" / "humanize.json"
    write_manifest(manifest, {"model_id": "X", "prompt_version": "OLD", "input_hashes": {}})
    assert (
        cache_valid(
            artifact,
            manifest,
            expected={
                "model_id": "X",
                "prompt_version": "NEW",
                "input_hashes": {},
            },
        )
        is False
    )


def test_cache_invalid_on_missing_artifact(tmp_path: Path):
    manifest = tmp_path / ".manifests" / "x.json"
    write_manifest(manifest, {"model_id": "X", "prompt_version": "V", "input_hashes": {}})
    assert (
        cache_valid(
            tmp_path / "does_not_exist",
            manifest,
            expected={
                "model_id": "X",
                "prompt_version": "V",
                "input_hashes": {},
            },
        )
        is False
    )


def test_cache_invalid_on_missing_manifest(tmp_path: Path):
    artifact = tmp_path / "x.md"
    artifact.write_text("content")
    assert (
        cache_valid(
            artifact,
            tmp_path / "missing.json",
            expected={
                "model_id": "X",
                "prompt_version": "V",
                "input_hashes": {},
            },
        )
        is False
    )


def test_cache_invalid_on_zero_byte_artifact(tmp_path: Path):
    artifact = tmp_path / "x.md"
    artifact.write_text("")
    manifest = tmp_path / ".manifests" / "x.json"
    write_manifest(manifest, {"model_id": "X", "prompt_version": "V", "input_hashes": {}})
    assert (
        cache_valid(
            artifact,
            manifest,
            expected={
                "model_id": "X",
                "prompt_version": "V",
                "input_hashes": {},
            },
        )
        is False
    )


def test_read_manifest_malformed_json_returns_none(tmp_path: Path):
    from audio_transcription_pipeline.manifests import read_manifest

    p = tmp_path / "bad.json"
    p.write_text("not valid json at all")
    assert read_manifest(p) is None


def test_sha256_text_known_vector():
    from audio_transcription_pipeline.manifests import sha256_text

    # echo -n "hello" | shasum -a 256
    assert (
        sha256_text("hello") == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    )


def test_sha256_file_matches_text(tmp_path: Path):
    from audio_transcription_pipeline.manifests import sha256_file, sha256_text

    p = tmp_path / "x.txt"
    p.write_text("hello")
    assert sha256_file(p) == sha256_text("hello")
