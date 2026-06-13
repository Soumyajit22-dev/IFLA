"""XLS-R / Wav2Vec2 backend (HuggingFace transformers, CTC decoding).

Works with any Wav2Vec2ForCTC checkpoint. The same loader also covers Meta MMS
(facebook/mms-1b-all), which is the recommended upgrade for real Bodo support
because it actually includes the `brx` adapter -- set XLSR_MODEL_ID and
XLSR_TARGET_LANG=brx in config / env.

Note: XLS-R has no language auto-detection; the language is fixed by whichever
fine-tuned checkpoint you load.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import config
from .base import BaseTranscriber, SkipModel, load_audio_16k_mono


class XLSRTranscriber(BaseTranscriber):
    name = "xlsr"

    def __init__(self) -> None:
        self._model = None
        self._processor = None
        self._device = "cpu"

    def _load(self):
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor, Wav2Vec2ForCTC
        except ImportError as e:
            raise SkipModel(
                "transformers/torch not installed. "
                "`pip install transformers torch`"
            ) from e

        device = config.XLSR_DEVICE
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device

        model_id = config.XLSR_MODEL_ID
        print(f"  [xlsr] loading model '{model_id}' (device={device})...")

        proc_kwargs, model_kwargs = {}, {}
        if config.XLSR_TARGET_LANG:  # MMS-style adapter language
            proc_kwargs["target_lang"] = config.XLSR_TARGET_LANG
            model_kwargs["target_lang"] = config.XLSR_TARGET_LANG
            model_kwargs["ignore_mismatched_sizes"] = True

        try:
            self._processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
            self._model = Wav2Vec2ForCTC.from_pretrained(model_id, **model_kwargs)
        except Exception as e:
            raise SkipModel(
                f"Could not load XLS-R checkpoint '{model_id}'. "
                "Make sure it is a fine-tuned Wav2Vec2ForCTC model (the base "
                "XLS-R without fine-tuning cannot produce text). "
                f"({type(e).__name__}: {e})"
            ) from e

        if config.XLSR_TARGET_LANG and hasattr(self._model, "load_adapter"):
            self._model.load_adapter(config.XLSR_TARGET_LANG)

        self._model.to(device).eval()

    def transcribe(self, audio_path: str | Path) -> str:
        self._load()  # raises SkipModel if transformers/torch missing
        import torch  # safe now: _load validated availability

        audio = load_audio_16k_mono(audio_path)

        chunk_samples = config.XLSR_CHUNK_SEC * config.TARGET_SR
        parts: list[str] = []
        for start in range(0, len(audio), chunk_samples):
            chunk = audio[start : start + chunk_samples]
            if chunk.size == 0:
                continue
            inputs = self._processor(
                chunk, sampling_rate=config.TARGET_SR, return_tensors="pt"
            )
            input_values = inputs.input_values.to(self._device)
            with torch.no_grad():
                logits = self._model(input_values).logits
            pred_ids = torch.argmax(logits, dim=-1)
            text = self._processor.batch_decode(pred_ids)[0].strip()
            if text:
                parts.append(text)
        return " ".join(parts).strip()
