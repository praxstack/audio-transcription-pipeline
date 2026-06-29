"""Speaker-identity mapping: SPEAKER_NN → display name.

Two-tier configuration:
- **project-level default** at `<repo>/.config/speakers.yaml` (gitignored)
- **per-session override** at `<out_dir>/speakers.yaml`

Loader precedence: session override > project default > empty. The merged
mapping's SHA256 is recorded in the humanize stage manifest, so editing
either file invalidates the humanize cache and forces a re-render.

Schema (documented; YAML is not formally validated):
    mapping:
      # Short form — display name only. export_class defaults to
      # quoted_with_attribution_false (the safe default).
      SPEAKER_00: Dr Pallavi
      # Long form — opt in to attributed-verbatim export for specific speakers.
      SPEAKER_01:
        display_name: Prax Lannister
        export_class: quoted_with_attribution_true
    notes: |
      Optional free text. Kept for audit; not used at render time.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


VALID_EXPORT_CLASSES = frozenset({
    "quoted_with_attribution_true",
    "quoted_with_attribution_false",
})

DEFAULT_EXPORT_CLASS = "quoted_with_attribution_false"


@dataclass
class SpeakerConfig:
    """Result of `load_speakers_yaml`. Stable-hashable via `sha256`."""
    mapping: dict[str, str] = field(default_factory=dict)
    notes: str = ""
    source_path: Path | None = None
    sha256: str = ""
    export_class_by_speaker: dict[str, str] = field(default_factory=dict)


_EMPTY_SHA = hashlib.sha256(json.dumps({}, sort_keys=True).encode("utf-8")).hexdigest()


def _compute_sha(mapping: dict[str, str]) -> str:
    """Deterministic hash of the merged mapping — bytes-identical mapping → identical sha."""
    canonical = json.dumps({k: mapping[k] for k in sorted(mapping)}, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_single(path: Path | None) -> tuple[dict[str, str], dict[str, str], str]:
    """Return (mapping, export_class_by_speaker, notes) from one YAML file.

    Empty mapping + empty classes + empty notes if path absent or unreadable.
    Each speaker entry may be either a bare string (display name only;
    export_class defaults to the safe `quoted_with_attribution_false`) or a
    dict with `display_name` and optional `export_class`.
    """
    if path is None or not Path(path).exists():
        return {}, {}, ""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        # Surface as a clean Python error rather than an opaque YAML stack trace;
        # cli_v2 can wrap this in a TranscriptionError if desired.
        raise ValueError(f"speakers.yaml at {path} is not valid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ValueError(f"speakers.yaml at {path} must be a YAML mapping at top level")
    mapping = raw.get("mapping") or {}
    if not isinstance(mapping, dict):
        raise ValueError(f"speakers.yaml at {path}: 'mapping' must be a dict")
    clean: dict[str, str] = {}
    classes: dict[str, str] = {}
    for k, v in mapping.items():
        if not isinstance(k, str):
            raise ValueError(
                f"speakers.yaml at {path}: mapping keys must be strings, "
                f"got {type(k).__name__}"
            )
        if isinstance(v, dict):
            display_name = v.get("display_name")
            if display_name is None:
                raise ValueError(
                    f"speakers.yaml at {path}: mapping[{k!r}] dict entry "
                    "requires a 'display_name' field"
                )
            clean[k] = str(display_name)
            ec = v.get("export_class", DEFAULT_EXPORT_CLASS)
            if not isinstance(ec, str) or ec not in VALID_EXPORT_CLASSES:
                raise ValueError(
                    f"speakers.yaml at {path}: mapping[{k!r}] has invalid "
                    f"export_class {ec!r}; must be one of "
                    f"{sorted(VALID_EXPORT_CLASSES)}"
                )
            classes[k] = ec
        else:
            clean[k] = str(v)
            classes[k] = DEFAULT_EXPORT_CLASS
    notes = raw.get("notes", "") or ""
    if not isinstance(notes, str):
        notes = str(notes)
    return clean, classes, notes


def load_speakers_yaml(
    project_path: Path | None = None,
    session_path: Path | None = None,
) -> SpeakerConfig:
    """Return the merged speaker config. Session override > project default > empty."""
    project_map, project_classes, project_notes = _load_single(project_path)
    session_map, session_classes, session_notes = _load_single(session_path)
    merged = dict(project_map)
    merged.update(session_map)  # session keys win
    merged_classes = dict(project_classes)
    merged_classes.update(session_classes)
    # Pick the richer notes field — session's notes if present, else project's.
    notes = session_notes or project_notes
    # Record the source path that supplied at least one override, else project.
    source = session_path if session_map else (project_path if project_map else None)
    return SpeakerConfig(
        mapping=merged,
        notes=notes,
        source_path=Path(source) if source else None,
        sha256=_compute_sha(merged),
        export_class_by_speaker=merged_classes,
    )


def apply_mapping(md: str, mapping: dict[str, str]) -> tuple[str, dict[str, int]]:
    """Substitute `**SPEAKER_NN · HH:MM:SS**` → `**<display> · HH:MM:SS**`.

    Returns (mapped_md, per_speaker_counts). Non-ASCII display names and names
    with regex metacharacters (like "Dr. Pallavi (she/her)") are handled by
    re.escape on the pattern side and literal-replacement on the output.

    Unmapped speakers pass through unchanged. Counts only include speakers
    that were both in `mapping` AND appeared in the input.
    """
    if not mapping:
        return md, {}
    counts: dict[str, int] = {}
    out = md
    for speaker_id, display_name in mapping.items():
        pattern = r"\*\*" + re.escape(speaker_id) + r" · "
        # lambda does the literal replacement so any regex metacharacter in
        # display_name (e.g. parentheses, backslash) is passed through intact.
        replacement = f"**{display_name} · "
        out, n = re.subn(pattern, lambda m, r=replacement: r, out)
        if n > 0:
            counts[speaker_id] = n
    return out, counts
