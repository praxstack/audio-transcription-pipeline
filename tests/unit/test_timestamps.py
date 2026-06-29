import pytest
from audio_transcription_pipeline.timestamps import to_source_time, shift_timestamps


def test_to_source_time_floors_not_rounds():
    assert to_source_time(12.743, 0) == "00:00:12"
    assert to_source_time(12.999, 0) == "00:00:12"
    assert to_source_time(13.000, 0) == "00:00:13"


def test_to_source_time_offset():
    assert to_source_time(12.743, 600) == "00:10:12"
    assert to_source_time(0.0, 3600) == "01:00:00"


def test_to_source_time_cross_hour():
    assert to_source_time(59.9, 0) == "00:00:59"
    assert to_source_time(60.0, 0) == "00:01:00"
    assert to_source_time(3599.9, 0) == "00:59:59"
    assert to_source_time(3600.0, 0) == "01:00:00"


def test_shift_timestamps_in_markdown():
    md = "**SPEAKER_01 · 00:00:12**\nhello\n\n**SPEAKER_00 · 00:01:05**\nworld"
    shifted = shift_timestamps(md, 600)
    assert "00:10:12" in shifted
    assert "00:11:05" in shifted
    assert "**SPEAKER_01" in shifted  # labels preserved


def test_shift_timestamps_zero_offset_is_noop():
    md = "**SPEAKER_00 · 00:05:00**"
    assert shift_timestamps(md, 0) == md
