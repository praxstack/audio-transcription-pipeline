from audio_transcription_pipeline.coalesce import coalesce_speaker_blocks, parse_blocks

SAMPLE_MD = """**SPEAKER_00 · 00:00:00**
hello first part

**SPEAKER_00 · 00:00:59**
continuing across chunk boundary

**SPEAKER_01 · 00:01:05**
different speaker speaks

**SPEAKER_01 · 00:01:30**
same speaker 25s later"""


def test_parse_blocks_extracts_speaker_and_timestamp():
    blocks = parse_blocks(SAMPLE_MD)
    assert len(blocks) == 4
    assert blocks[0].speaker == "SPEAKER_00"
    assert blocks[0].start_seconds == 0
    assert blocks[1].start_seconds == 59


def test_coalesce_merges_same_speaker_across_chunk_boundary():
    out = coalesce_speaker_blocks(
        SAMPLE_MD,
        turns=[
            {"start": 0.0, "end": 58.5, "speaker": "SPEAKER_00"},
            {"start": 58.5, "end": 65.0, "speaker": "SPEAKER_00"},  # same speaker, crosses 60s
            {"start": 65.0, "end": 85.0, "speaker": "SPEAKER_01"},
            {"start": 85.0, "end": 95.0, "speaker": "SPEAKER_01"},
        ],
    )
    # First two SPEAKER_00 blocks (00:00:00 + 00:00:59) should be merged
    lines = out.splitlines()
    speaker_00_starts = sum(1 for ln in lines if "**SPEAKER_00" in ln)
    assert speaker_00_starts == 1, "expected merge of same-speaker blocks across chunk boundary"


def test_coalesce_preserves_different_speakers():
    md = """**SPEAKER_00 · 00:00:00**
first

**SPEAKER_01 · 00:00:30**
second"""
    turns = [
        {"start": 0.0, "end": 30.0, "speaker": "SPEAKER_00"},
        {"start": 30.0, "end": 60.0, "speaker": "SPEAKER_01"},
    ]
    out = coalesce_speaker_blocks(md, turns=turns)
    assert "**SPEAKER_00" in out
    assert "**SPEAKER_01" in out


def test_coalesce_does_not_merge_large_gap_same_speaker():
    """the design notes post-condition: consecutive same-speaker blocks with gap > 1.5s
    and NOT crossing a chunk boundary must NOT merge (even if diarization shows
    continuous same speaker)."""
    md = """**SPEAKER_00 · 00:00:00**
first

**SPEAKER_00 · 00:10:00**
much later"""
    # Diarization: one continuous SPEAKER_00 turn across the whole thing
    turns = [{"start": 0.0, "end": 700.0, "speaker": "SPEAKER_00"}]
    out = coalesce_speaker_blocks(md, turns=turns)
    # Both headers should still be present
    assert out.count("**SPEAKER_00") == 2


def test_coalesce_empty_turns_does_not_merge():
    """the design notes when pyannote returned zero turns (silent session), we
    cannot verify continuity, so do NOT merge (safe default)."""
    md = """**SPEAKER_00 · 00:00:00**
first

**SPEAKER_00 · 00:05:00**
second"""
    out = coalesce_speaker_blocks(md, turns=[])
    assert out.count("**SPEAKER_00") == 2


def test_coalesce_gap_just_over_1_5s_does_not_merge():
    """Boundary test: gap of exactly 2s between same-speaker turns should NOT merge."""
    md = """**SPEAKER_00 · 00:00:00**
first

**SPEAKER_00 · 00:00:05**
second"""
    # diarization says prev turn ended at 3.0, next started at 5.0 → gap = 2.0s
    turns = [
        {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"},
        {"start": 5.0, "end": 10.0, "speaker": "SPEAKER_00"},
    ]
    out = coalesce_speaker_blocks(md, turns=turns)
    assert out.count("**SPEAKER_00") == 2  # NOT merged, gap > 1.5s


def test_coalesce_gap_under_1_5s_merges():
    """Boundary test: gap of 1.0s between same-speaker turns MUST merge."""
    md = """**SPEAKER_00 · 00:00:00**
first

**SPEAKER_00 · 00:00:05**
second"""
    # diarization: prev ends at 4.0, next starts at 5.0 → gap = 1.0s (≤ 1.5s)
    turns = [
        {"start": 0.0, "end": 4.0, "speaker": "SPEAKER_00"},
        {"start": 5.0, "end": 10.0, "speaker": "SPEAKER_00"},
    ]
    out = coalesce_speaker_blocks(md, turns=turns)
    assert out.count("**SPEAKER_00") == 1  # merged


def test_coalesce_speaker_scoped_lookup_when_turns_overlap():
    """Phase A3: pyannote emits overlapping turns for crosstalk. If we pick the
    first turn that contains prev_start WITHOUT scoping by speaker, we can read
    the wrong turn's .end and produce a bogus gap. The lookup must be
    speaker-scoped: only turns whose speaker matches the block's speaker.

    Scenario: SPEAKER_00 block at 00:00:00 says "hello"; SPEAKER_00 block at
    00:00:03 says "continued". Diarization has an overlapping SPEAKER_01 turn
    that starts BEFORE 0 (-1s..+10s) representing crosstalk. Without
    speaker-scoping, the lookup may pick the SPEAKER_01 turn and read its .end
    (10s) for prev_turn_end → gap = curr_turn_start(3) - 10 = -7 → the code
    treats this as close_gap=False (gap must be >=0 AND <=1.5) so it does
    NOT merge even though the same-speaker case deserves a merge.

    With proper speaker-scoping, prev_turn_end = 3.0 (SPEAKER_00's end),
    curr_turn_start = 3.0 → gap = 0.0 → merges correctly.
    """
    md = """**SPEAKER_00 · 00:00:00**
hello

**SPEAKER_00 · 00:00:03**
continued"""
    # The SPEAKER_01 turn overlaps SPEAKER_00 (crosstalk).
    # Ordering in the list shouldn't matter — speaker-scoping must handle it.
    turns = [
        {"start": -1.0, "end": 10.0, "speaker": "SPEAKER_01"},
        {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"},
        {"start": 3.0, "end": 8.0, "speaker": "SPEAKER_00"},
    ]
    out = coalesce_speaker_blocks(md, turns=turns)
    assert out.count("**SPEAKER_00") == 1, (
        "speaker-scoped lookup should have computed gap=0 and merged both SPEAKER_00 blocks"
    )
