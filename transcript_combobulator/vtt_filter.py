"""Rewrite a speaker's VTT from the pipeline's saved JSON, filtered by confidence.

No whisper inference: reads <stem>_transcription.json written by the pipeline
and re-emits the VTT with the same dedup rules, keeping only segments at or
above the confidence threshold.
"""

import argparse
import sys
from pathlib import Path

from transcript_combobulator.config import (
    WHISPER_CONFIDENCE_THRESHOLD,
    get_output_path_for_input,
    vtt_path_for_input,
)
from transcript_combobulator.whisper import WhisperError, regenerate_vtt_with_confidence


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="combobulator filter-vtt", description=__doc__
    )
    parser.add_argument(
        "input_file", help="Original input audio (locates the JSON and VTT)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=WHISPER_CONFIDENCE_THRESHOLD,
        help=f"Minimum confidence 0-100 (default {WHISPER_CONFIDENCE_THRESHOLD})",
    )
    parser.add_argument(
        "--session",
        help="Session the audio was run under (default: its folder under tmp/input/)",
    )
    args = parser.parse_args(argv)

    # As `run` names its output: a linked folder counts as the folder it points
    # to, a linked track as the link.
    given = Path(args.input_file)
    input_file = given.parent.resolve() / given.name
    output_dir = get_output_path_for_input(input_file, args.session)
    json_path = output_dir / f"{input_file.stem}_transcription.json"
    vtt_path = vtt_path_for_input(input_file, args.session)
    try:
        kept = regenerate_vtt_with_confidence(json_path, vtt_path, args.threshold)
    except WhisperError as e:
        print(f"Error: {e}")
        sys.exit(1)
    print(f"Wrote {len(kept)} cues at confidence >= {args.threshold} to {vtt_path}")
