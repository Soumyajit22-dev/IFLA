# IFLA — Multi-Model Audio Transcription Agent

Transcribes a folder of audio files with **three** speech-to-text models and writes
**one CSV per model**, so you can compare their output side by side:

| Model | Backend | Language handling for Bodo |
|-------|---------|----------------------------|
| **Whisper** | `faster-whisper` (local) | Auto-detects language. Bodo isn't a Whisper language, so output lands in the nearest script (usually Hindi/Assamese Devanagari). |
| **Google STT** | `google-cloud-speech` (cloud) | Bodo unsupported → approximated with `as-IN` + alternatives (`hi-IN`, `bn-IN`). |
| **XLS-R** | `transformers` Wav2Vec2 CTC (local) | No auto-detect; language is fixed by the checkpoint. Use **MMS** for real Bodo (see below). |

Each CSV has exactly these columns:

```
Audio_filename, transcript, validation
```

`validation` is always left **blank** — it's for you to fill in by hand when checking quality.

## Layout

```
audio/                 # drop your audio files here
output/
  whisper.csv
  google_stt.csv
  xls_r.csv
transcribers/          # one module per backend
config.py              # all settings (env-overridable)
agent.py               # CLI entry point
```

## Setup

```bash
# System dependency for decoding mp3/m4a/etc.
brew install ffmpeg            # macOS

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The deps are heavy. You only need the ones for the backend(s) you actually run:

- **Whisper only:** `pandas librosa soundfile faster-whisper`
- **XLS-R only:** `pandas librosa soundfile transformers torch`
- **Google only:** `pandas librosa soundfile google-cloud-speech`

If a backend's dependency (or Google's credentials) is missing, that model is **skipped with a
message** — the other models still run.

## Usage

```bash
python agent.py --list             # show audio files + per-model status (works with 0 files)
python agent.py --model whisper    # run just Whisper
python agent.py --model google     # run just Google STT
python agent.py --model xlsr       # run just XLS-R
python agent.py                    # run all three
python agent.py --overwrite        # re-transcribe everything (ignore existing rows)
```

**Resume:** by default, files already present in a model's CSV are skipped, so you can stop and
re-run without redoing work. Rows that errored (`[ERROR: ...]` in the transcript cell) are retried.

## Google credentials

```bash
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
python agent.py --model google
```

Without this, the Google model is skipped cleanly.

## Bodo (brx) support — important

Bodo is low-resource and **not natively supported by Whisper or Google STT**. For the most accurate
Bodo transcription, point the XLS-R backend at Meta **MMS**, which shares the Wav2Vec2 loader and
*does* include Bodo:

```bash
export XLSR_MODEL_ID=facebook/mms-1b-all
export XLSR_TARGET_LANG=brx
python agent.py --model xlsr
```

## Configuration (all via environment variables)

| Variable | Default | Purpose |
|----------|---------|---------|
| `AUDIO_DIR` / `OUTPUT_DIR` | `./audio` / `./output` | I/O folders |
| `WHISPER_MODEL_SIZE` | `large-v3` | `tiny`…`large-v3` |
| `WHISPER_LANGUAGE` | _(unset → auto)_ | Force a language code |
| `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE` | `auto` / `int8` | CPU/GPU tuning |
| `GOOGLE_PRIMARY_LANG` | `as-IN` | Google primary language |
| `GOOGLE_ALT_LANGS` | `hi-IN,bn-IN` | Comma-sep. alternatives (auto-detect) |
| `XLSR_MODEL_ID` | `facebook/wav2vec2-large-xlsr-53` | XLS-R / MMS checkpoint |
| `XLSR_TARGET_LANG` | _(unset)_ | MMS adapter language, e.g. `brx` |
| `XLSR_CHUNK_SEC` | `30` | Chunk size for long audio |

> The default `wav2vec2-large-xlsr-53` is the **base** XLS-R; for usable text you should supply a
> fine-tuned checkpoint (or use the MMS settings above). The agent records a clear error row if a
> checkpoint can't decode.
