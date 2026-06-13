"""Central configuration for the transcription agent.

Every setting can be overridden with an environment variable so you can compare
models / languages without editing code.
"""
import os
from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
AUDIO_DIR = Path(os.getenv("AUDIO_DIR", ROOT / "audio"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", ROOT / "output"))

# Audio file extensions the agent will pick up from AUDIO_DIR.
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac"}

# All backends resample to this (16 kHz mono is what every model expects).
TARGET_SR = 16000

# --- CSV schema (one CSV per model, identical columns) ---------------------
CSV_COLUMNS = ["Audio_filename", "transcript", "validation"]

# Output filename per model.
CSV_FILENAMES = {
    "whisper": "whisper.csv",
    "google": "google_stt.csv",
    "xlsr": "xls_r.csv",
}

# --- Whisper ---------------------------------------------------------------
# Model size: tiny, base, small, medium, large-v3 ...
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "large-v3")
# None => automatic language detection (recommended for Bodo, which is not a
# Whisper-supported language; output lands in the nearest script).
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE") or None
# cpu / cuda / auto
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto")
# int8 keeps CPU memory low; use float16 on GPU.
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

# --- Google Cloud Speech-to-Text -------------------------------------------
# Bodo (brx) is NOT supported by Google STT. We approximate auto-detection with
# a supported primary language + alternatives (Bodo uses Devanagari; Assamese /
# Hindi / Bengali are the closest supported neighbours).
GOOGLE_PRIMARY_LANG = os.getenv("GOOGLE_PRIMARY_LANG", "as-IN")
GOOGLE_ALT_LANGS = [
    c.strip()
    for c in os.getenv("GOOGLE_ALT_LANGS", "hi-IN,bn-IN").split(",")
    if c.strip()
]

# --- XLS-R / Wav2Vec2 ------------------------------------------------------
# XLS-R cannot auto-detect language: it needs a fine-tuned CTC checkpoint.
# Default is a multilingual XLS-R fine-tune. For real Bodo support, set
# XLSR_MODEL_ID=facebook/mms-1b-all and XLSR_TARGET_LANG=brx (Meta MMS shares
# the Wav2Vec2 loader and DOES include Bodo).
XLSR_MODEL_ID = os.getenv(
    "XLSR_MODEL_ID", "facebook/wav2vec2-large-xlsr-53"
)
# Only used by MMS-style checkpoints (adapter language). Leave empty otherwise.
XLSR_TARGET_LANG = os.getenv("XLSR_TARGET_LANG") or None
XLSR_DEVICE = os.getenv("XLSR_DEVICE", "auto")
# Seconds per chunk for long audio (bounds memory).
XLSR_CHUNK_SEC = int(os.getenv("XLSR_CHUNK_SEC", "30"))
