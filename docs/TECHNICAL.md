# Technical Implementation

Implementation details for developers and advanced users.

## Architecture

- **Voice Activity Detection (VAD)** - Silero VAD model segments audio by speech detection
- **Whisper Transcription** - OpenAI Whisper for speech-to-text with confidence scoring
- **Username-based Directory Mapping** - Handles dynamic user positions (Discord Craig bot)
- **Environment-based Configuration** - All settings via .env files

## Processing Pipeline

1. **Audio Conversion** - FLAC/MP3/etc → 16kHz WAV (optimal for Whisper)
2. **Voice Activity Detection** - Segments audio by speech vs silence
3. **Individual Transcription** - Each segment → text with timestamps
4. **User Combination** - All segments per user → one VTT file
5. **Session Combination** - All users → chronological session transcript
6. **Chunking** - The session transcript is split into `CHUNKS` parts; one with fewer lines than parts, or fewer than 5, stays whole

## Configuration Options

### Audio Processing
- `SAMPLE_RATE=16000` - Whisper optimal sample rate
- `VAD_THRESHOLD=0.5` - Speech detection sensitivity (0.0-1.0)
- `VAD_MIN_SPEECH_DURATION=0.25` - Preserve short replies and spoken numbers
- `VAD_MIN_SILENCE_DURATION=3.0` - Minimum silence to split; longer islands reduce Whisper encoder calls
- `PADDING_SECONDS=0.3` - Audio padding around segments

### Whisper Configuration
- `WHISPER_RUNTIME=openai` - Engine: `openai` (stock openai-whisper, the default) or `mlx` (mlx-whisper on the Apple Silicon GPU; needs `make install EXTRAS=dev,mac` and `make setup-whisper`). Part of the inference cache fingerprint
- `WHISPER_MODEL=large-v3-turbo` - Model size/speed tradeoff
- `WHISPER_DEVICE=cpu` - Processing device for the `openai` runtime (`cpu`, `cuda`, `mps`); ignored by `mlx`
- `WHISPER_LANGUAGE=en` - Language code
- `WHISPER_TEMPERATURE=0.0` - Deterministic output
- `WHISPER_WORD_TIMESTAMPS=false` - Disabled for performance
- `WHISPER_CONDITION_ON_PREVIOUS=false` - Prevent context contamination between speech islands
- `WHISPER_CARRY_INITIAL_PROMPT=true` - Reapply configured vocabulary in every internal decode window
- `WHISPER_CONFIDENCE_THRESHOLD=50.0` - Default threshold of `filter-vtt`; a normal run applies no confidence filter

### Combination Settings
- `DEDUPE_WINDOW_SECONDS=2.0` - A repeated line within this gap is a hallucination, not speech
- `INCLUDE_TIMESTAMPS=false` - Include timing in output
- `SKIP_FILTERS="[AUDIO OUT],[BLANK_AUDIO]"` - Content filtering
- `CHUNKS=1` - Split the session transcript into N parts (`.env.example` sets 2); combining again removes parts it no longer writes

### Parallel Processing
- `PARALLEL_JOBS=2` - Number of long-lived file workers
- `TORCH_THREADS=0` - Threads per worker; zero splits available CPUs across active workers
- `WORKER_NICE=10` - Worker niceness increment; zero keeps normal priority

## Username Mapping System

Handles dynamic user positions (Discord Craig bot assigns numbers by join order):

```bash
# Audio file: 3-cadderly.flac
# Directory: 3-cadderly/
# Username extraction: cadderly
# Environment mapping: TRANSCRIPT_2_USERNAME="cadderly"
```

Patterns supported:
- `{number}-{username}` (e.g., "3-cadderly", the input stem)
- Direct username match (directory name in username mapping)

## Performance Optimizations

- **Word timestamps disabled** - Prevents hanging on some segments
- **Longer speech islands** - Avoids paying for a 30-second Whisper window after every short pause
- **Direct WAV decoding** - Passes segment arrays to Whisper without an FFmpeg process per segment
- **Immediate file writing** - Prevents large memory buffers
- **Model reuse** - Load Whisper once per long-lived batch worker
- **Structured telemetry** - Persist session, file, stage, and VAD-chunk timings as JSON
- **One-time worker setup** - Applies priority and Torch limits once instead of once per file

## File Organization

```
tmp/
├── input/                     # Source audio files
│   └── session-name/
│       └── {number}-{username}.{ext}
├── output/                    # Generated files
│   └── session-name/
│       ├── {number}-{username}/            # Per-speaker (input stem)
│       │   ├── {number}-{username}.vtt     # Speaker transcript
│       │   ├── *_segment_*.wav             # VAD segments
│       │   └── *_mapping.json              # Segment metadata
│       └── {session}-combined*.txt         # Session transcripts
```

## Error Handling

- A segment that fails is skipped and the rest still run; the file then fails, so a rerun retries it
- Clear error messages for configuration issues
- Progressive logging for long-running processes
- An unsupported audio format is left out by `make run` and refused by `make run-single`

## Memory Management

- Process segments individually (no accumulation)
- Each clip is saved to the checkpoint as it finishes; the VTT is written once, at the end
- Working audio (converted WAVs and clips) stays, about 2 GB per full session, so a rerun can resume
- Monitor Whisper model memory usage

## Integration Points

- Environment variable override: `ENV_FILE=.env.custom make run folder=path/to/session`
- Session-specific processing: `make combine-transcripts session=name`
- Single file processing: `make run-single file=path/to/file`
- Resumable workflow: the next `make run` continues an interrupted one

## Dependencies

- **Python 3.11+** - Core runtime; uv installs the version in `.python-version`
- **ffmpeg** - Audio conversion
- **OpenAI Whisper** - Speech recognition
- **Silero VAD** - Voice activity detection
- **PyTorch** - Neural network backend
- **soundfile** - Audio file I/O
