"""audio-transcription-pipeline — command-line interface.

A multi-stage pipeline that turns a raw audio/video recording into a clean,
speaker-labelled, optionally-translated Markdown transcript:

    prepare    normalise the source media into 16 kHz mono WAV (ffmpeg)
    chunk      split the WAV into fixed-length windows for parallel ASR
    diarize    label speaker turns locally with pyannote
    humanize   repair ASR script errors + reflow into readable paragraphs
               (AWS Bedrock — Voxtral ASR + Claude script-fix)
    translate  faithfully translate the transcript into English (Bedrock)
    report     print a run summary (and an optional desktop notification)

Each stage is also importable from ``audio_transcription_pipeline.stages``.
This CLI exposes them as subcommands so a stage can be run in isolation or
chained into your own orchestration.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def _cmd_prepare(args: argparse.Namespace) -> int:
    from .stages.prepare import prepare_audio

    prepare_audio(Path(args.source), Path(args.out))
    print(f"prepared → {args.out}")
    return 0


def _cmd_chunk(args: argparse.Namespace) -> int:
    from .stages.chunking import chunk_wav

    chunk_wav(Path(args.wav), Path(args.out_dir), seconds=args.seconds)
    print(f"chunked {args.wav} → {args.out_dir} ({args.seconds}s windows)")
    return 0


def _cmd_diarize(args: argparse.Namespace) -> int:
    from .stages.diarize import run_diarization

    run_diarization(
        prepared_wav=Path(args.wav),
        out_json=Path(args.out),
        hf_token=args.hf_token,
        cache_dir=Path(args.cache_dir),
    )
    print(f"diarized → {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="atp",
        description="Audio/video → clean speaker-labelled Markdown transcript.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("prepare", help="normalise media to 16 kHz mono WAV")
    sp.add_argument("source")
    sp.add_argument("out")
    sp.set_defaults(func=_cmd_prepare)

    sc = sub.add_parser("chunk", help="split a WAV into fixed-length windows")
    sc.add_argument("wav")
    sc.add_argument("out_dir")
    sc.add_argument("--seconds", type=int, default=60)
    sc.set_defaults(func=_cmd_chunk)

    sd = sub.add_parser("diarize", help="label speaker turns locally (pyannote)")
    sd.add_argument("wav")
    sd.add_argument("out")
    sd.add_argument("--hf-token", required=True, help="HuggingFace token for pyannote")
    sd.add_argument("--cache-dir", default=".cache")
    sd.set_defaults(func=_cmd_diarize)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
