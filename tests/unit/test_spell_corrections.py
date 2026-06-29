# tests/unit/test_spell_corrections.py
from pathlib import Path

import pytest

from audio_transcription_pipeline.spell_corrections import (
    SpellCorrectionsConfig,
    load_spell_corrections,
    render_spell_corrections_block,
)


def test_empty_when_both_paths_absent(tmp_path: Path):
    cfg = load_spell_corrections(project_path=None, session_path=None)
    assert isinstance(cfg, SpellCorrectionsConfig)
    assert cfg.mapping == {}
    assert cfg.sha256 == ""  # or a canonical empty-sha; match speakers.py convention


def test_project_only_loads_mapping(tmp_path: Path):
    proj = tmp_path / "project.yaml"
    proj.write_text("mapping:\n  kubernetis: Kubernetes\n  post gres: Postgres\n")
    cfg = load_spell_corrections(project_path=proj, session_path=None)
    assert cfg.mapping == {"kubernetis": "Kubernetes", "post gres": "Postgres"}
    assert cfg.sha256  # non-empty


def test_session_override_wins_per_key(tmp_path: Path):
    proj = tmp_path / "project.yaml"
    sess = tmp_path / "session.yaml"
    proj.write_text("mapping:\n  kubernetis: Kubernetes\n  post gres: Postgres\n")
    sess.write_text("mapping:\n  kubernetis: Kubernetes Engine\n")  # override one key, keep other
    cfg = load_spell_corrections(project_path=proj, session_path=sess)
    assert cfg.mapping == {"kubernetis": "Kubernetes Engine", "post gres": "Postgres"}


def test_sha256_is_deterministic(tmp_path: Path):
    proj = tmp_path / "project.yaml"
    proj.write_text("mapping:\n  kubernetis: Kubernetes\n")
    cfg1 = load_spell_corrections(project_path=proj, session_path=None)
    cfg2 = load_spell_corrections(project_path=proj, session_path=None)
    assert cfg1.sha256 == cfg2.sha256
    # Different content → different sha
    proj.write_text("mapping:\n  kubernetis: Kubernetes Engine\n")
    cfg3 = load_spell_corrections(project_path=proj, session_path=None)
    assert cfg3.sha256 != cfg1.sha256


def test_invalid_yaml_raises(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("mapping: [ not-a-mapping\n")  # broken YAML
    with pytest.raises(ValueError, match="not valid YAML"):
        load_spell_corrections(project_path=bad, session_path=None)


def test_non_mapping_top_level_raises(tmp_path: Path):
    # Top level must be a YAML mapping; a list should fail loudly.
    bad = tmp_path / "bad.yaml"
    bad.write_text("- one\n- two\n")
    with pytest.raises(ValueError, match="must be a YAML mapping"):
        load_spell_corrections(project_path=bad, session_path=None)


def test_render_spell_corrections_block_empty():
    """Block is empty string when no corrections — humanize prompt stays unchanged."""
    cfg = SpellCorrectionsConfig(mapping={}, notes="", source_paths=[], sha256="")
    assert render_spell_corrections_block(cfg) == ""


def test_render_spell_corrections_block_wraps_in_xml_tag():
    cfg = SpellCorrectionsConfig(
        mapping={"kubernetis": "Kubernetes", "post gres": "Postgres"},
        notes="",
        source_paths=[],
        sha256="abc",
    )
    rendered = render_spell_corrections_block(cfg)
    assert rendered.startswith("\n<spell_corrections>")
    assert rendered.endswith("</spell_corrections>")
    # Each mapping pair appears on a line in the block, stable-ordered by key.
    lines = [
        line.strip()
        for line in rendered.splitlines()
        if line.strip() and not line.strip().startswith("<")
    ]
    assert lines == ["kubernetis: Kubernetes", "post gres: Postgres"]
