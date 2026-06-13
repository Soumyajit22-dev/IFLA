"""Shared base class and audio helper for all transcription backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from config import TARGET_SR


class SkipModel(Exception):
    """Raised when a whole backend is unavailable (missing dependency, missing
    credentials, ...). The agent catches this, reports it, and moves on to the
    next model instead of crashing the run."""


def load_audio_16k_mono(path: str | Path) -> np.ndarray:
    """Load any supported audio file as a mono float32 waveform at 16 kHz.

    Centralising this means every backend handles mixed formats
    (wav/mp3/m4a/flac/...) the same way. Requires `librosa` (+ ffmpeg for
    compressed formats).
    """
    import librosa  # imported lazily so backends that take a path don't need it

    audio, _ = librosa.load(str(path), sr=TARGET_SR, mono=True)
    return audio.astype("float32")


class BaseTranscriber(ABC):
    """Interface every backend implements.

    Subclasses load their model lazily (on first `transcribe`) so that simply
    constructing the object is cheap and import-safe.
    """

    #: short, stable identifier used for the CSV filename / logs
    name: str = "base"

    @abstractmethod
    def transcribe(self, audio_path: str | Path) -> str:
        """Return the transcript for a single audio file as a plain string."""
        raise NotImplementedError
