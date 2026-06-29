# tests/unit/test_bedrock_client.py
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from audio_transcription_pipeline.bedrock_client import (
    extract_text,
    invoke_opus47,
    invoke_voxtral,
)
from audio_transcription_pipeline.errors import TranscriptionError


def _response(text: str, stop_reason: str = "end_turn") -> dict:
    return {
        "output": {"message": {"content": [{"text": text}]}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": 100, "outputTokens": 50},
    }


def test_extract_text_happy():
    assert extract_text(_response("hello")) == "hello"


def test_extract_text_empty_content():
    assert extract_text({"output": {"message": {"content": []}}}) == ""


def test_extract_text_tool_use_block_skipped():
    resp = {
        "output": {
            "message": {
                "content": [
                    {"toolUse": {"name": "foo"}},
                    {"text": "real"},
                ]
            }
        }
    }
    assert extract_text(resp) == "real"


def test_invoke_voxtral_returns_text_and_usage():
    mock = MagicMock()
    mock.converse.return_value = _response("transcribed")
    text, usage = invoke_voxtral(mock, b"fake_wav_bytes")
    assert text == "transcribed"
    assert usage == {"inputTokens": 100, "outputTokens": 50}
    # Verify call shape
    kwargs = mock.converse.call_args.kwargs
    assert kwargs["modelId"] == "mistral.voxtral-small-24b-2507"
    assert kwargs["inferenceConfig"]["maxTokens"] == 16000
    assert kwargs["inferenceConfig"]["temperature"] == 0.0
    content = kwargs["messages"][0]["content"]
    # must have audio + text in that order
    assert content[0]["audio"]["format"] == "wav"
    assert content[0]["audio"]["source"]["bytes"] == b"fake_wav_bytes"


def test_invoke_voxtral_loop_guard_truncates():
    mock = MagicMock()
    looped = "good start. " + ("यह सब कुछ में है। " * 80)
    mock.converse.return_value = _response(looped)
    text, _ = invoke_voxtral(mock, b"x")
    assert text.startswith("good start")
    assert text.count("यह सब कुछ में है") < 6


def test_invoke_opus47_rejects_temperature_via_bedrock_not_in_call():
    mock = MagicMock()
    mock.converse.return_value = _response("opus output")
    invoke_opus47(mock, system="sys", user="usr")
    kwargs = mock.converse.call_args.kwargs
    assert "temperature" not in kwargs["inferenceConfig"], (
        "Opus 4.7 rejects temperature; must not be in inferenceConfig"
    )
    assert kwargs["inferenceConfig"]["maxTokens"] == 128000


def test_invoke_opus47_empty_response_returns_empty_string():
    mock = MagicMock()
    mock.converse.return_value = {
        "output": {"message": {"content": []}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 10, "outputTokens": 0},
    }
    text, _ = invoke_opus47(mock, system="sys", user="usr")
    assert text == ""


def test_invoke_opus47_max_tokens_stop_reason_warns_but_returns_partial(caplog):
    import logging

    mock = MagicMock()
    mock.converse.return_value = _response("partial content", stop_reason="max_tokens")
    with caplog.at_level(logging.WARNING):
        text, _ = invoke_opus47(mock, system="sys", user="usr")
    assert text == "partial content"
    assert any("max_tokens" in r.message for r in caplog.records), (
        "max_tokens stopReason must log a warning (shouldn't fire at 128k cap)"
    )


def test_invoke_opus47_bedrock_auth_error_wrapped():
    from botocore.exceptions import ClientError

    mock = MagicMock()
    err = ClientError(
        error_response={"Error": {"Code": "AccessDeniedException", "Message": "denied"}},
        operation_name="Converse",
    )
    mock.converse.side_effect = err
    with pytest.raises(TranscriptionError) as exc_info:
        invoke_opus47(mock, system="sys", user="usr")
    assert exc_info.value.category == "bedrock_auth_failed"


def test_invoke_opus47_botocore_network_error_wrapped():
    from botocore.exceptions import EndpointConnectionError

    mock = MagicMock()
    err = EndpointConnectionError(endpoint_url="https://bedrock.example.com/")
    mock.converse.side_effect = err
    with pytest.raises(TranscriptionError) as exc_info:
        invoke_opus47(mock, system="sys", user="usr")
    assert exc_info.value.category == "bedrock_network_failed"
    assert "EndpointConnectionError" in str(exc_info.value)


def test_invoke_opus47_throttling_error_has_no_sentinel_placeholders():
    from botocore.exceptions import ClientError

    mock = MagicMock()
    err = ClientError(
        error_response={"Error": {"Code": "ThrottlingException", "Message": "rate exceeded"}},
        operation_name="Converse",
    )
    mock.converse.side_effect = err
    with pytest.raises(TranscriptionError) as exc_info:
        invoke_opus47(mock, system="sys", user="usr")
    assert exc_info.value.category == "bedrock_quota_exhausted"
    msg = str(exc_info.value)
    assert "{" not in msg  # no unsubstituted template variables
    # Adaptive retry mode uses 6 attempts (5 retries + 1 original).
    assert "6 automatic retries" in msg


def test_validation_exception_temperature_not_misclassified():
    """Regression: 'temperature is deprecated for this model' must NOT classify as bedrock_model_not_available."""
    from botocore.exceptions import ClientError

    from audio_transcription_pipeline.bedrock_client import _classify_client_error

    err = ClientError(
        error_response={
            "Error": {
                "Code": "ValidationException",
                "Message": "`temperature` is deprecated for this model.",
            }
        },
        operation_name="Converse",
    )
    result = _classify_client_error(err, model_id="us.anthropic.claude-opus-4-7")
    # Not a model-access error; should fall through to bedrock_unknown
    assert result.category != "bedrock_model_not_available"


def test_validation_exception_model_not_available_classified():
    from botocore.exceptions import ClientError

    from audio_transcription_pipeline.bedrock_client import _classify_client_error

    for msg in [
        "Model us.anthropic.claude-opus-4-7 is not enabled for your account.",
        "Model not found.",
        "You are not authorized to invoke this model.",
    ]:
        err = ClientError(
            error_response={"Error": {"Code": "ValidationException", "Message": msg}},
            operation_name="Converse",
        )
        result = _classify_client_error(err, model_id="test-model", region="us-east-1")
        assert result.category == "bedrock_model_not_available", f"wrong category for: {msg!r}"


def test_classify_client_error_uses_client_region(monkeypatch):
    """O1: _classify_client_error must fall back to rt.meta.region_name when region kwarg is absent."""
    from unittest.mock import MagicMock

    from botocore.exceptions import ClientError

    from audio_transcription_pipeline.bedrock_client import _classify_client_error

    fake_rt = MagicMock()
    fake_rt.meta.region_name = "us-east-1"
    err = ClientError(
        error_response={
            "Error": {
                "Code": "ValidationException",
                "Message": "You don't have access to this model. Request access...",
            }
        },
        operation_name="Converse",
    )
    result = _classify_client_error(err, rt=fake_rt, model_id="us.anthropic.claude-opus-4-7")
    assert result.category == "bedrock_model_not_available"
    # The region must resolve to us-east-1 in the rendered message.
    assert "us-east-1" in str(result)
    # Empty-region sentinel should NOT appear.
    assert "region  for this" not in str(result)


def test_invoke_opus47_rejects_unknown_model_id():
    """O3: allow-list guard."""
    from unittest.mock import MagicMock

    import pytest

    from audio_transcription_pipeline.bedrock_client import invoke_opus47

    mock = MagicMock()
    with pytest.raises(ValueError, match="unknown model_id"):
        invoke_opus47(mock, system="s", user="u", model_id="us.anthropic.claude-sonnet-4-6")


def test_invoke_opus47_rejects_oversized_max_tokens():
    """O3: max_tokens ceiling guard."""
    from unittest.mock import MagicMock

    import pytest

    from audio_transcription_pipeline.bedrock_client import invoke_opus47

    mock = MagicMock()
    with pytest.raises(ValueError, match="exceeds Opus ceiling"):
        invoke_opus47(mock, system="s", user="u", max_tokens=128_001)
