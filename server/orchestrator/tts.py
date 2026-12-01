import logging
import re
from collections.abc import AsyncIterator

import httpx

log = logging.getLogger("tts")

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[.!?])$")
_FIRST_CLAUSE = re.compile(r"(?<=[,;:])\s+")


class SentenceChunker:
    """Accumulates streamed tokens and yields speakable units.

    The first unit may be cut at a clause boundary once it is long enough, so the
    first audio starts before the model finishes its first sentence.
    """

    def __init__(self, first_clause_min_chars: int = 16, first_chunk_max_words: int = 4):
        self.buf = ""
        self.emitted = 0
        self.first_clause_min_chars = first_clause_min_chars
        self.first_chunk_max_words = first_chunk_max_words

    def push(self, text: str) -> list[str]:
        self.buf += text
        out: list[str] = []
        while True:
            m = _SENTENCE_END.search(self.buf)
            if m and m.end() > 0 and m.start() > 0:
                out.append(self.buf[: m.start()].strip())
                self.buf = self.buf[m.end():]
                self.emitted += 1
                continue
            if self.emitted == 0 and len(self.buf) >= self.first_clause_min_chars:
                c = _FIRST_CLAUSE.search(self.buf)
                if c:
                    out.append(self.buf[: c.start()].strip())
                    self.buf = self.buf[c.end():]
                    self.emitted += 1
                    continue
                words = self.buf.split(" ")
                if len(words) > self.first_chunk_max_words:
                    out.append(" ".join(words[: self.first_chunk_max_words]).strip())
                    self.buf = " ".join(words[self.first_chunk_max_words:])
                    self.emitted += 1
                    continue
            break
        return [s for s in out if s]

    def flush(self) -> list[str]:
        s = self.buf.strip()
        self.buf = ""
        return [s] if s else []


class TextToSpeech:
    def __init__(self, base_url: str, voice: str, speed: float):
        self.voice = voice
        self.speed = speed
        self.client = httpx.AsyncClient(base_url=base_url, timeout=httpx.Timeout(30.0, connect=5.0))

    async def warm_up(self, extra_voices: tuple[str, ...] = ()) -> None:
        for voice in (self.voice, *extra_voices):
            try:
                async for _ in self.synthesize("Ready.", voice=voice):
                    pass
                log.info("tts warm: %s", voice)
            except httpx.HTTPError as e:
                log.warning("tts warm-up failed for voice %s: %s", voice, e)

    async def synthesize(self, text: str, voice: str | None = None, speed: float | None = None) -> AsyncIterator[bytes]:
        body = {
            "model": "kokoro",
            "input": text,
            "voice": voice or self.voice,
            "speed": speed or self.speed,
            "response_format": "pcm",
            "stream": True,
        }
        async with self.client.stream("POST", "/v1/audio/speech", json=body) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes(4096):
                if chunk:
                    yield chunk
