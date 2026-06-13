"""Transcription backends for the agent.

Each backend is imported lazily by name so that missing optional dependencies
(e.g. torch, google-cloud-speech) only break the backend that needs them.
"""
from .base import BaseTranscriber, SkipModel, load_audio_16k_mono


def get_transcriber(name: str) -> BaseTranscriber:
    """Factory: build a transcriber by short name. Imports happen here so a
    missing dependency for one backend never blocks the others."""
    if name == "whisper":
        from .whisper_transcriber import WhisperTranscriber
        return WhisperTranscriber()
    if name == "google":
        from .google_transcriber import GoogleTranscriber
        return GoogleTranscriber()
    if name == "xlsr":
        from .xlsr_transcriber import XLSRTranscriber
        return XLSRTranscriber()
    raise ValueError(f"Unknown model '{name}'. Choose from: whisper, google, xlsr.")


__all__ = [
    "BaseTranscriber",
    "SkipModel",
    "load_audio_16k_mono",
    "get_transcriber",
]
