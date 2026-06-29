"""Error message catalog per SPEC §12.5.

Every user-facing error uses the problem + cause + fix + link template.
Bare boto3 / urllib stack traces MUST NOT reach the user under any
non-debug condition; they get wrapped in TranscriptionError.
"""
from __future__ import annotations


MESSAGES: dict[str, str] = {
    "bedrock_auth_failed": (
        "Bedrock rejected your credentials on the first model call.\n"
        "AWS_BEARER_TOKEN_BEDROCK is either unset, empty, or invalid.\n"
        "Fix: export AWS_BEARER_TOKEN_BEDROCK=<your-token> in your shell, "
        "or add it to ~/.zshrc.local and run `source ~/.zshrc`.\n"
        "Get a token: https://console.aws.amazon.com/iam/home#/users"
    ),
    "bedrock_model_not_available": (
        "The Bedrock model {model_id} is not enabled in region {region} for this account.\n"
        "Your account has not requested access to this model, or the request is still pending.\n"
        "Fix: visit the Bedrock console, click 'Request model access' for this model. "
        "Anthropic-model approvals are usually instant.\n"
        "Link: https://console.aws.amazon.com/bedrock/home?region={region}#/modelaccess"
    ),
    "pyannote_gated_model_not_accepted": (
        "Hugging Face rejected the pyannote model download with 401 Unauthorized.\n"
        "Your HF_TOKEN is valid but you have not accepted the gated-model license for "
        "pyannote/speaker-diarization-community-1.\n"
        "Fix: visit the model page, click 'Agree and access repository', then re-run. "
        "Verify with: hf auth whoami\n"
        "Link: https://huggingface.co/pyannote/speaker-diarization-community-1"
    ),
    "ffmpeg_not_found": (
        "ffmpeg is required for audio preparation but was not found on your PATH.\n"
        "Install ffmpeg (includes ffprobe used for chunk validation).\n"
        "Fix: brew install ffmpeg\n"
        "Verify: ffmpeg -version"
    ),
    "ffprobe_not_found": (
        "ffprobe is required for audio inspection but was not found on your PATH.\n"
        "ffprobe ships with ffmpeg.\n"
        "Fix: brew install ffmpeg\n"
        "Verify: ffprobe -version"
    ),
    "bedrock_quota_exhausted": (
        "Bedrock throttled your request after {attempts} automatic retries.\n"
        "Your account's per-model tokens-per-minute quota was exceeded.\n"
        "Fix: re-run the exact same command to resume from the last cached chunk. "
        "Partial progress (if any) is preserved in the output directory."
    ),
    "bedrock_unknown": (
        "Bedrock returned an unexpected error: {code}\n"
        "{message}\n"
        "Fix: re-run the same command. If it persists, capture the exact Bedrock error code + region + model ID from run.log and file an issue."
    ),
    "bedrock_network_failed": (
        "Network error talking to Bedrock: {error_type}.\n"
        "{detail}\n"
        "Fix: check your network connection and AWS endpoint configuration, then re-run. "
        "If `AWS_BEARER_TOKEN_BEDROCK` is set but your endpoint rejects it, verify the region with the `bedrock-runtime` endpoint URL."
    ),
    "missing_input_file": (
        "The input file does not exist: {input_path}\n"
        "Check the path and try again."
    ),
    "insights_whitelist_violation": (
        "Insights generation cited books outside the whitelist: {titles}.\n"
        "This is a hard safety gate in --insights-strict mode.\n"
        "Fix: review the insights output, edit the whitelist if titles should be allowed, or drop --insights-strict."
    ),
    "chart_blocked_by_parse_warnings": (
        "chart.md refused to render: the notes or insights parser emitted "
        "{warnings} warning(s) this run.\n"
        "A dropped line in the output transcript is a data-integrity event.\n"
        "Fix: check `run.log` for 'dropped unattached line' messages, resolve the "
        "underlying Markdown drift, and re-run. See `metadata.json::parse_warnings`."
    ),
    "ffprobe_failed": (
        "ffprobe failed to read the source audio: returncode={returncode}.\n"
        "stderr (last 300 chars): {stderr}\n"
        "Fix: verify the file at {path} is a valid audio or video file. "
        "If this is a screen recording, try `ffprobe <path>` manually to see the full error."
    ),
    "humanize_failed": (
        "Humanize stage failed on chunk {chunk_index}: {reason}.\n"
        "The humanize stage is atomic — no partial transcript is written on failure.\n"
        "Fix: re-run the same command. Per-chunk candidates are cached, so only the humanize "
        "call for the failed chunk will be re-issued."
    ),
}


def format_message(category: str, **kwargs) -> str:
    template = MESSAGES.get(category)
    if template is None:
        return f"[{category}] (no message template registered; contact maintainer)"
    try:
        return template.format(**kwargs)
    except KeyError as missing:
        return f"[{category}] (template variable {missing} missing; raw template:\n{template})"


class TranscriptionError(Exception):
    """Wraps every user-facing pipeline error. See §12.5."""

    def __init__(self, category: str, **context):
        self.category = category
        self.context = context
        super().__init__(format_message(category, **context))


class UnsupportedBedrockCombination(Exception):
    """Opus 4.7 on Bedrock rejects tool_use + response_format in the same
    Converse call with a 400. We guard at the call site (T4.4) rather than
    let the model return an opaque ValidationException.
    """
