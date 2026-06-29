"""Spell-correction dictionary: wrong spelling → correct spelling.

Two-tier configuration, mirroring `speakers.py`:
- **project-level default** at `<repo>/.config/spell_corrections.yaml` (gitignored)
- **per-session override** at `<out_dir>/spell_corrections.yaml`

Loader precedence: session override wins **per-key**, not wholesale. The
merged mapping's SHA256 is recorded in the humanize stage manifest, so
editing either file invalidates the humanize cache and forces a re-render.

Keys are the wrong spelling (as the ASR model emits them); values are the
correction the script-repair model should substitute at humanize merge time.

Not to be confused with `corrections.py` — that is an unrelated runtime
overlay keyed by `output/<job>/corrections.jsonl` for per-chunk edits.

Schema (documented; YAML is not formally validated):
    mapping:
      kubernetis: Kubernetes
      post gres: Postgres
    notes: |
      Optional free text. Kept for audit; not used at render time.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class SpellCorrectionsConfig:
    """Result of `load_spell_corrections`. Stable-hashable via `sha256`."""

    mapping: dict[str, str] = field(default_factory=dict)
    notes: str = ""
    source_paths: list[Path] = field(default_factory=list)
    sha256: str = ""


def _compute_sha(mapping: dict[str, str]) -> str:
    """Deterministic hash of the merged mapping — bytes-identical mapping → identical sha."""
    canonical = json.dumps({k: mapping[k] for k in sorted(mapping)}, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_single(path: Path | None) -> tuple[dict[str, str], str]:
    """Return (mapping, notes) from one YAML file. Empty if path absent or unreadable."""
    if path is None or not Path(path).exists():
        return {}, ""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        # Surface as a clean Python error rather than an opaque YAML stack trace;
        # cli_v2 can wrap this in a TranscriptionError if desired.
        raise ValueError(f"spell_corrections.yaml at {path} is not valid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ValueError(f"spell_corrections.yaml at {path} must be a YAML mapping at top level")
    mapping = raw.get("mapping") or {}
    if not isinstance(mapping, dict):
        raise ValueError(f"spell_corrections.yaml at {path}: 'mapping' must be a dict")
    # Coerce all values to str; reject non-string keys.
    clean: dict[str, str] = {}
    for k, v in mapping.items():
        if not isinstance(k, str):
            raise ValueError(
                f"spell_corrections.yaml at {path}: mapping keys must be strings, got {type(k).__name__}"
            )
        clean[k] = str(v)
    notes = raw.get("notes", "") or ""
    if not isinstance(notes, str):
        notes = str(notes)
    return clean, notes


def load_spell_corrections(
    project_path: Path | None = None,
    session_path: Path | None = None,
) -> SpellCorrectionsConfig:
    """Return the merged spell-corrections config. Session override > project > empty.

    Session keys override project keys one-at-a-time (per-key merge), mirroring
    speakers.py. If both files are absent the returned config has an empty
    mapping and sha256 == "" so the humanize manifest can record a sentinel
    ("none") without confusing it with a real merged-empty dict.
    """
    project_map, project_notes = _load_single(project_path)
    session_map, session_notes = _load_single(session_path)
    merged = dict(project_map)
    merged.update(session_map)  # session keys win per-key
    notes = session_notes or project_notes
    source_paths: list[Path] = []
    if project_map and project_path is not None:
        source_paths.append(Path(project_path))
    if session_map and session_path is not None:
        source_paths.append(Path(session_path))
    return SpellCorrectionsConfig(
        mapping=merged,
        notes=notes,
        source_paths=source_paths,
        sha256=_compute_sha(merged) if merged else "",
    )


def render_spell_corrections_block(cfg: SpellCorrectionsConfig) -> str:
    """Render the mapping as a `<spell_corrections>...</spell_corrections>` block.

    Empty mapping → empty string (humanize prompt stays byte-for-byte unchanged
    for sessions that don't need corrections). Non-empty → leading newline +
    XML-tag delimiter (matches the `<corrected>` data-vs-instruction
    convention enforced in HUMANIZE_SYSTEM rule 8/9), one `key: value` per
    line, keys sorted for deterministic output.
    """
    if not cfg.mapping:
        return ""
    body = "\n".join(f"{k}: {v}" for k, v in sorted(cfg.mapping.items()))
    return f"\n<spell_corrections>\n{body}\n</spell_corrections>"
