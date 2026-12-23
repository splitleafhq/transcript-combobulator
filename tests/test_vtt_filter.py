"""Tests for the filter-vtt command."""

import json

import pytest

from transcript_combobulator import config
from transcript_combobulator.vtt_filter import main


@pytest.mark.parametrize(
    "in_session_folder,args",
    [(False, ["--session", "night"]), (True, [])],
    ids=["session_named", "symlink_in_session_folder"],
)
def test_rewrites_the_vtt_the_session_run_wrote(
    in_session_folder, args, tmp_path, monkeypatch
):
    monkeypatch.setattr(config, "INPUT_DIR", tmp_path / "input")
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "output")
    audio = tmp_path / "bundle" / "1-dm.flac"
    audio.parent.mkdir()
    audio.touch()
    if in_session_folder:
        link = tmp_path / "input" / "night" / "1-dm.flac"
        link.parent.mkdir(parents=True)
        link.symlink_to(audio)
        audio = link
    output = tmp_path / "output" / "night" / "1-dm"
    output.mkdir(parents=True)
    segments = [
        {"start": 0.0, "end": 1.0, "text": "sure", "confidence": 90.0},
        {"start": 5.0, "end": 6.0, "text": "unsure", "confidence": 20.0},
    ]
    (output / "1-dm_transcription.json").write_text(json.dumps({"segments": segments}))

    main([str(audio), "--threshold", "50", *args])

    assert (output / "1-dm.vtt").read_text() == (
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nsure\n\n"
    )
