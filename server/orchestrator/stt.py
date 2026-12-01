import asyncio
import logging
import numpy as np
from faster_whisper import WhisperModel

log = logging.getLogger("stt")

LONG_FORM_SAMPLES = 16000 * 28


class SpeechToText:
    def __init__(self, model: str, compute: str, language: str, download_root: str):
        log.info("loading whisper %s (%s)", model, compute)
        self.model = WhisperModel(model, device="cuda", compute_type=compute, download_root=download_root)
        self.language = language
        self.lock = asyncio.Lock()
        self.warm_up()

    def warm_up(self) -> None:
        self._transcribe(np.zeros(16000, dtype=np.float32))

    def _transcribe(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=False,
            without_timestamps=len(audio) < LONG_FORM_SAMPLES,
        )
        return " ".join(s.text.strip() for s in segments).strip()

    async def transcribe(self, pcm16: np.ndarray) -> str:
        audio = pcm16.astype(np.float32) / 32768.0
        async with self.lock:
            return await asyncio.to_thread(self._transcribe, audio)
