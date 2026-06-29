# src/audio_transcription_pipeline/bedrock_client.py
"""Bedrock Converse wrapper. See the design notes error taxonomy.

Key invariants:
- Opus 4.7 rejects `temperature` — MUST NOT be in inferenceConfig.
- Voxtral body cap ~2MB → content is raw bytes, format='wav'.
- Every known Bedrock exception is mapped to TranscriptionError.
- Response parsing is defensive: skip tool_use blocks, fall back on empty.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import boto3
import botocore.config
from botocore.exceptions import BotoCoreError, ClientError

from .errors import TranscriptionError
from .loop_guard import truncate_at_loop

log = logging.getLogger(__name__)


VOXTRAL_MODEL_ID = "mistral.voxtral-small-24b-2507"
OPUS_47_MODEL_ID = "us.anthropic.claude-opus-4-7"
OPUS_46_MODEL_ID = "us.anthropic.claude-opus-4-6-v1"
ALLOWED_OPUS_MODEL_IDS = frozenset({OPUS_47_MODEL_ID, OPUS_46_MODEL_ID})

# Hard ceilings validated at call time. Opus 4.7 maxTokens ceiling on Bedrock
# is 128_000; exceeding it is a misconfiguration, not a model constraint to
# negotiate. Voxtral is enforced in invoke_voxtral.
_OPUS_MAX_TOKENS_CEILING = 128_000


def make_bedrock_client(region: str | None = None) -> Any:
    resolved = (
        region or os.environ.get("BEDROCK_REGION") or os.environ.get("AWS_REGION") or "us-east-1"
    )
    return boto3.client(
        "bedrock-runtime",
        region_name=resolved,
        config=botocore.config.Config(
            read_timeout=1800,
            connect_timeout=30,
            # "adaptive" mode uses a client-side token bucket that adjusts to 429s.
            # This is what Bedrock TPM-style throttling actually requires; "standard"
            # retries a narrow set with fixed jittered backoff and is insufficient
            # under sustained throttling bursts.
            retries={"max_attempts": 6, "mode": "adaptive"},
        ),
    )


def extract_text(response: dict) -> str:
    """Return the first text block from a Bedrock Converse response.

    Skips tool_use / other block types. Returns "" on empty content.
    """
    content = response.get("output", {}).get("message", {}).get("content", []) or []
    for block in content:
        if isinstance(block, dict) and "text" in block:
            return block["text"]
    return ""


class _CallContext:
    """Small context manager used by stage code to tag which stage + chunk each
    Bedrock call belongs to. Values are read by _emit_calls_log inside invoke_opus47.
    Thread-local would be correct for parallel humanize; for now we store on the
    `rt` object directly and rely on humanize's worker-level context to set+clear.
    """

    def __init__(self, rt: Any, stage: str, chunk_index: int | None = None):
        self.rt = rt
        self.stage = stage
        self.chunk_index = chunk_index
        self._prev_stage = None
        self._prev_chunk = None

    def __enter__(self):
        self._prev_stage = getattr(self.rt, "_calls_logger_stage", None)
        self._prev_chunk = getattr(self.rt, "_calls_logger_chunk_index", None)
        self.rt._calls_logger_stage = self.stage
        self.rt._calls_logger_chunk_index = self.chunk_index
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.rt._calls_logger_stage = self._prev_stage
        self.rt._calls_logger_chunk_index = self._prev_chunk


def call_context(rt: Any, stage: str, chunk_index: int | None = None) -> _CallContext:
    """Helper used by stage modules to tag subsequent invoke_opus47 calls."""
    return _CallContext(rt, stage, chunk_index)


def _emit_calls_log(
    rt: Any,
    stage: str,
    model_id: str,
    usage: dict[str, Any],
    latency_ms: float,
    *,
    chunk_index: int | None = None,
    thinking_effort: str | None = None,
) -> None:
    """Best-effort emit to rt._calls_logger if attached. Never raises."""
    writer = getattr(rt, "_calls_logger", None)
    if writer is None:
        return
    record: dict[str, Any] = {
        "stage": stage,
        "model_id": model_id,
        "input_tokens": int(usage.get("inputTokens", 0) or 0),
        "output_tokens": int(usage.get("outputTokens", 0) or 0),
        "latency_ms": round(float(latency_ms), 1),
    }
    if chunk_index is not None:
        record["chunk_index"] = int(chunk_index)
    if thinking_effort is not None:
        record["thinking_effort"] = thinking_effort
    # cache token fields if Bedrock returned them
    for src, dst in (
        ("cacheReadInputTokens", "cache_read_tokens"),
        ("cacheWriteInputTokens", "cache_creation_tokens"),
        ("cacheCreationInputTokens", "cache_creation_tokens"),
    ):
        v = usage.get(src)
        if v is not None:
            record[dst] = int(v)
    try:
        writer.emit(record)
    except Exception as e:  # pragma: no cover — never break a live run for logging
        log.warning("calls.jsonl emit failed: %s", e)


def _classify_client_error(
    e: ClientError,
    *,
    rt: Any = None,
    model_id: str | None = None,
    region: str | None = None,
) -> TranscriptionError:
    code = e.response.get("Error", {}).get("Code", "")
    msg = e.response.get("Error", {}).get("Message", "")
    # Resolve region: explicit arg > rt.meta.region_name > empty string.
    if region is None and rt is not None:
        region = getattr(getattr(rt, "meta", None), "region_name", None)
    region = region or ""
    if code in ("AccessDeniedException", "UnauthorizedOperation") or "bearer" in msg.lower():
        return TranscriptionError("bedrock_auth_failed")
    if code == "ValidationException":
        m = msg.lower()
        if (
            ("access" in m)
            or ("not enabled" in m)
            or ("not found" in m)
            or ("not authorized" in m)
            or ("is not" in m and "enabled" in m)
        ):
            return TranscriptionError(
                "bedrock_model_not_available", model_id=model_id or "", region=region
            )
    if code in ("ThrottlingException", "ServiceQuotaExceededException"):
        return TranscriptionError("bedrock_quota_exhausted", attempts=6)
    return TranscriptionError("bedrock_unknown", code=code, message=msg)


def invoke_voxtral(
    rt,
    wav_bytes: bytes,
    max_tokens: int = 16000,
    *,
    chunk_index: int | None = None,
) -> tuple[str, dict]:
    """Voxtral transcription call. Returns (text_with_loop_guard, usage_dict).

    Emits a per-call record to `rt._calls_logger` if one is attached.
    """
    from .prompts import VOXTRAL_PROMPT

    t0 = time.time()
    try:
        resp = rt.converse(
            modelId=VOXTRAL_MODEL_ID,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"audio": {"format": "wav", "source": {"bytes": wav_bytes}}},
                        {"text": VOXTRAL_PROMPT},
                    ],
                }
            ],
            inferenceConfig={"maxTokens": max_tokens, "temperature": 0.0},
        )
    except ClientError as e:
        raise _classify_client_error(e, rt=rt, model_id=VOXTRAL_MODEL_ID) from e
    except BotoCoreError as e:
        raise TranscriptionError(
            "bedrock_network_failed", error_type=type(e).__name__, detail=str(e)[:300]
        ) from e
    latency_ms = (time.time() - t0) * 1000
    text = extract_text(resp)
    text = truncate_at_loop(text)
    usage = resp.get("usage", {}) or {}
    _emit_calls_log(rt, "voxtral", VOXTRAL_MODEL_ID, usage, latency_ms, chunk_index=chunk_index)
    return text, usage


def invoke_opus47(
    rt,
    system: str,
    user: str,
    max_tokens: int = 128000,
    model_id: str = OPUS_47_MODEL_ID,
    additional_model_request_fields: dict | None = None,
    enable_prompt_cache: bool = False,
    thinking_effort: str | None = None,
    *,
    call_stage: str | None = None,
    call_chunk_index: int | None = None,
) -> tuple[str, dict]:
    """Opus 4.7 text-only call. NO temperature.

    thinking_effort: one of "low" | "medium" | "high". Sets
    additionalModelRequestFields.output_config.effort on Bedrock. Opus 4.7
    on Bedrock uses adaptive thinking by default; this knob raises the
    deliberation level for reasoning-heavy stages (scriptfix, insights).
    Leave as None for transformation stages (humanize, translate).

    Note: the Anthropic-native {"type": "enabled", "budget_tokens": N}
    shape is NOT supported on Bedrock for Opus 4.7 — the model rejects it
    as ValidationException. Confirmed empirically against us-east-1 on
    2026-05-04.  # ANTHROPIC-NATIVE-REJECTED

    For Opus 4.6 with 1M context beta, pass model_id=OPUS_46_MODEL_ID
    and additional_model_request_fields={"anthropic_beta": ["context-1m-2025-08-07"]}.
    """
    if model_id not in ALLOWED_OPUS_MODEL_IDS:
        raise ValueError(
            f"invoke_opus47 called with unknown model_id={model_id!r}; "
            f"must be one of {sorted(ALLOWED_OPUS_MODEL_IDS)}"
        )
    if max_tokens > _OPUS_MAX_TOKENS_CEILING:
        raise ValueError(
            f"invoke_opus47 max_tokens={max_tokens} exceeds Opus ceiling {_OPUS_MAX_TOKENS_CEILING}"
        )
    if not user.strip():
        return "", {"inputTokens": 0, "outputTokens": 0}
    system_block: list[dict[str, Any]] = [{"text": system}]
    if enable_prompt_cache:
        system_block.append({"cachePoint": {"type": "default"}})
    kwargs: dict[str, Any] = dict(
        modelId=model_id,
        system=system_block,
        messages=[{"role": "user", "content": [{"text": user}]}],
        inferenceConfig={"maxTokens": max_tokens},  # NO temperature
    )
    extra: dict[str, Any] = dict(additional_model_request_fields or {})
    if thinking_effort is not None:
        if thinking_effort not in ("low", "medium", "high"):
            raise ValueError(
                f"thinking_effort must be one of low|medium|high, got {thinking_effort!r}"
            )
        extra["output_config"] = {"effort": thinking_effort}
    if extra:
        kwargs["additionalModelRequestFields"] = extra
    t0 = time.time()
    try:
        resp = rt.converse(**kwargs)
    except ClientError as e:
        raise _classify_client_error(e, rt=rt, model_id=model_id) from e
    except BotoCoreError as e:
        raise TranscriptionError(
            "bedrock_network_failed", error_type=type(e).__name__, detail=str(e)[:300]
        ) from e
    latency_ms = (time.time() - t0) * 1000
    text = extract_text(resp)
    usage = resp.get("usage", {}) or {}
    # Explicit kwargs take precedence (thread-safe for parallel humanize).
    # Otherwise fall back to the rt-attached stage context (single-threaded stages).
    _stage = call_stage or getattr(rt, "_calls_logger_stage", None) or "other"
    _chunk = (
        call_chunk_index
        if call_chunk_index is not None
        else getattr(rt, "_calls_logger_chunk_index", None)
    )
    _emit_calls_log(
        rt,
        _stage,
        model_id,
        usage,
        latency_ms,
        chunk_index=_chunk,
        thinking_effort=thinking_effort,
    )
    if resp.get("stopReason") == "max_tokens":
        log.warning(
            "Opus max_tokens stopReason fired at %d cap — prompt produced an unexpected long response; "
            "output is partial. Consider investigating the prompt.",
            max_tokens,
        )
    return text, resp.get("usage", {})
