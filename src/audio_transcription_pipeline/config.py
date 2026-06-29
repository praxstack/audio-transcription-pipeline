# src/audio_transcription_pipeline/config.py
"""pipeline.toml config surface (T1.2).

Runtime knobs only (chunk seconds, concurrency, model IDs, thinking effort,
maxTokens). Data surfaces (speakers.yaml,
spell_corrections.yaml, pseudonyms.yaml) stay under .config/.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class BedrockConfig:
    region: str = "us-east-1"
    voxtral_model_id: str = "mistral.voxtral-small-24b-2507"
    opus_model_id: str = "us.anthropic.claude-opus-4-7"


@dataclass
class StagesConfig:
    voxtral_chunk_seconds: int = 60
    humanize_concurrency: int = 4
    # Standing rule: extended thinking enabled by default on Opus.
    # Values: "high" | "medium" | "low" | "off". "off" means emit no output_config.
    thinking_effort_scriptfix: str = "high"
    thinking_effort_insights: str = "high"
    thinking_effort_humanize: str = "high"
    thinking_effort_notes: str = "high"
    use_structured_output: bool = False
    # Standing rule: maxTokens at model maximums. NEVER downgrade. No cost gating.
    max_tokens_opus: int = 128000
    max_tokens_voxtral: int = 16000


@dataclass
class Config:
    bedrock: BedrockConfig = field(default_factory=BedrockConfig)
    stages: StagesConfig = field(default_factory=StagesConfig)


def load_config(path: Path | None) -> Config:
    if path is None or not Path(path).exists():
        return Config()
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return Config(
        bedrock=BedrockConfig(**data.get("bedrock", {})),
        stages=StagesConfig(**data.get("stages", {})),
    )


_EFFORT_FIELD = {
    "scriptfix": "thinking_effort_scriptfix",
    "insights":  "thinking_effort_insights",
    "humanize":  "thinking_effort_humanize",
    "notes":     "thinking_effort_notes",
}


def build_opus_request_fields(stages: StagesConfig, stage: str) -> dict[str, Any]:
    """Return additionalModelRequestFields dict for an Opus 4.7 Converse call.

    Bedrock shape: {"output_config": {"effort": "<high|medium|low>"}}.
    Do NOT emit Anthropic-native {"thinking": {"type": "enabled", ...}} —
    Bedrock rejects it for Opus 4.7.  # ANTHROPIC-NATIVE-REJECTED

    Reserved for future callers that assemble Converse call kwargs directly
    (structured-output path lands in T4.4). Production stages today route
    through `invoke_opus47` in `bedrock_client.py`, which internally constructs
    the same shape from `thinking_effort=...`. If this helper is still unused
    when T4.4 ships, delete it per YAGNI.
    """
    if stage not in _EFFORT_FIELD:
        raise ValueError(
            f"unknown stage {stage!r}; known stages: {sorted(_EFFORT_FIELD)}"
        )
    effort = getattr(stages, _EFFORT_FIELD[stage])
    if effort == "off":
        return {}
    return {"output_config": {"effort": effort}}


def build_opus_inference_config(stages: StagesConfig) -> dict[str, Any]:
    """Converse API inferenceConfig for Opus 4.7 -- model-max tokens."""
    return {"maxTokens": stages.max_tokens_opus}


def build_voxtral_inference_config(stages: StagesConfig) -> dict[str, Any]:
    """Converse API inferenceConfig for Voxtral -- model-max tokens."""
    return {"maxTokens": stages.max_tokens_voxtral}
