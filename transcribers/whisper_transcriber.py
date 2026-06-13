"""Whisper backend (via faster-whisper) with automatic language detection."""
from __future__ import annotations

from pathlib import Path

import config
from .base import BaseTranscriber, SkipModel


class WhisperTranscriber(BaseTranscriber):
    name = "whisper"

    def __init__(self) -> None:
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise SkipModel(
                "faster-whisper not installed. `pip install faster-whisper`"
            ) from e

        device = config.WHISPER_DEVICE
        if device == "auto":
            try:
                import torch  # optional; only to detect CUDA
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"

        compute_type = config.WHISPER_COMPUTE_TYPE
        if device == "cpu" and compute_type == "float16":
            compute_type = "int8"  # float16 is GPU-only

        print(
            f"  [whisper] loading model '{config.WHISPER_MODEL_SIZE}' "
            f"(device={device}, compute={compute_type})..."
        )
        self._model = WhisperModel(
            config.WHISPER_MODEL_SIZE, device=device, compute_type=compute_type
        )
        return self._model

    def transcribe(self, audio_path: str | Path) -> str:
        model = self._load()
        # faster-whisper reads the file directly (handles its own decoding).
        segments, info = model.transcribe(
            str(audio_path),
            language=config.WHISPER_LANGUAGE,  # None => auto-detect
            vad_filter=True,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        lang = getattr(info, "language", "?")
        prob = getattr(info, "language_probability", 0.0) or 0.0
        print(f"  [whisper] detected language={lang} (p={prob:.2f})")
        return text
