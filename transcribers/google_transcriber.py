"""Google Cloud Speech-to-Text backend.

Bodo is not a supported language, so we approximate auto-detection using a
supported primary language code plus alternatives (see config). Sync recognise
has a ~60s limit, so long audio is split into <=55s chunks and concatenated --
this avoids needing a GCS bucket.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import config
from .base import BaseTranscriber, SkipModel, load_audio_16k_mono

_CHUNK_SEC = 55  # stay safely under Google's 60s sync limit


class GoogleTranscriber(BaseTranscriber):
    name = "google"

    def __init__(self) -> None:
        self._client = None

    def _load(self):
        if self._client is not None:
            return self._client
        try:
            from google.cloud import speech
        except ImportError as e:
            raise SkipModel(
                "google-cloud-speech not installed. "
                "`pip install google-cloud-speech`"
            ) from e
        try:
            self._client = speech.SpeechClient()
        except Exception as e:  # missing/invalid credentials
            raise SkipModel(
                "Google credentials not configured. Set "
                "GOOGLE_APPLICATION_CREDENTIALS to a service-account JSON. "
                f"({type(e).__name__}: {e})"
            ) from e
        return self._client

    def transcribe(self, audio_path: str | Path) -> str:
        client = self._load()  # raises SkipModel if dep/creds missing
        from google.cloud import speech  # safe now: _load validated availability
        audio = load_audio_16k_mono(audio_path)  # float32 in [-1, 1]
        pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")

        config_obj = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=config.TARGET_SR,
            language_code=config.GOOGLE_PRIMARY_LANG,
            alternative_language_codes=config.GOOGLE_ALT_LANGS,
            enable_automatic_punctuation=True,
        )

        chunk_samples = _CHUNK_SEC * config.TARGET_SR
        parts: list[str] = []
        for start in range(0, len(pcm16), chunk_samples):
            chunk = pcm16[start : start + chunk_samples]
            req_audio = speech.RecognitionAudio(content=chunk.tobytes())
            response = client.recognize(config=config_obj, audio=req_audio)
            for result in response.results:
                if result.alternatives:
                    parts.append(result.alternatives[0].transcript.strip())
        return " ".join(p for p in parts if p).strip()
