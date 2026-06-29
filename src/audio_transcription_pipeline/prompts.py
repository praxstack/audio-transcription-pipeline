"""Prompt templates for the transcription pipeline.

Generic, domain-neutral prompts for a three-step audio→text refinement pipeline:

    1. VOXTRAL_PROMPT   — raw ASR transcription instruction (Bedrock Voxtral).
    2. HUMANIZE_*       — repair ASR script errors and reflow a chunk of turns
                          into clean, speaker-labelled, readable paragraphs.
    3. TRANSLATE_*      — faithfully translate a transcript into English while
                          preserving proper nouns and technical terms.

These prompts make no assumption about the subject matter of the audio — they
work equally for meetings, interviews, lectures, podcasts, or any spoken
conversation. Bump the *_PROMPT_VERSION strings whenever a prompt body changes
so cached results invalidate correctly.
"""

# ---------------------------------------------------------------------------
# 1. Raw ASR transcription (Voxtral)
# ---------------------------------------------------------------------------
VOXTRAL_PROMPT_VERSION = "v1"
VOXTRAL_PROMPT = (
    "Transcribe this audio verbatim. "
    "Preserve filler words, false starts, and natural speech. "
    "Keep proper nouns, product names, and technical terms in their original form. "
    "Do not summarise, paraphrase, or omit anything. "
    "Output plain text only."
)

# ---------------------------------------------------------------------------
# 2. Humanize — ASR script-repair + readable reflow
# ---------------------------------------------------------------------------
HUMANIZE_PROMPT_VERSION = "v1"

HUMANIZE_SYSTEM = (
    "You restore script fidelity in a raw speech-to-text transcript and reflow it "
    "into clean, readable, speaker-labelled paragraphs.\n\n"
    "Rules:\n"
    "1. Fix obvious ASR errors (mis-recognised words, split/merged words, wrong "
    "homophones) using the surrounding context — but never invent content that was "
    "not spoken.\n"
    "2. Preserve every substantive statement. Do not summarise, shorten, or drop turns.\n"
    "3. Keep proper nouns, names, places, and technical/product terms verbatim.\n"
    "4. Attribute each paragraph to its speaker using the speaker labels provided.\n"
    "5. Apply the supplied spelling corrections exactly where they occur.\n"
    "6. Keep the language of the original speech; do not translate at this stage.\n"
    "7. Output clean Markdown: one block per speaker turn, in chronological order."
)

HUMANIZE_USER_TEMPLATE = (
    "Chunk window: {start}s – {end}s  ({start_hms} – {end_hms})\n\n"
    "Diarized turns (JSON: speaker, start, end, text):\n"
    "{turns_json}\n\n"
    "Context-corrected ASR text for this window:\n"
    "{corrected_text}\n\n"
    "Spelling corrections to apply:\n"
    "{spell_corrections_block}\n\n"
    "{indent}Return the cleaned, speaker-labelled Markdown for this window only."
)

# ---------------------------------------------------------------------------
# 3. Translate — faithful English translation
# ---------------------------------------------------------------------------
TRANSLATE_PROMPT_VERSION = "v1"

TRANSLATE_SYSTEM = (
    "You are a faithful translator. Translate the supplied transcript into natural, "
    "fluent English.\n\n"
    "Rules:\n"
    "1. Translate meaning faithfully — do not add, omit, or editorialise.\n"
    "2. Preserve proper nouns, names, brand/product names, and technical terms verbatim.\n"
    "3. Keep the speaker labels and turn structure exactly as given.\n"
    "4. Where the source mixes languages (code-switching), render the full meaning in "
    "English while keeping any already-English terms unchanged.\n"
    "5. Output clean Markdown with the same per-speaker block structure as the input."
)
