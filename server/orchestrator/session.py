import asyncio
import json
import logging
import time
from dataclasses import dataclass

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from .claude_tool import ClaudeBackground
from . import wake
from .config import settings
from .llm import LocalLlm
from .stt import SpeechToText
from .timing import TurnTiming
from .tts import SentenceChunker, TextToSpeech
from .vad import CHUNK, SileroVad

log = logging.getLogger("session")

CHUNK_MS = CHUNK * 1000 / 16000


@dataclass
class Services:
    stt: SpeechToText
    tts: TextToSpeech
    vad_model_path: str


class Session:
    """One WebSocket connection: VAD, end-of-turn, STT, LLM, TTS, barge-in, background Claude."""

    def __init__(self, ws: WebSocket, services: Services):
        self.ws = ws
        self.stt = services.stt
        self.tts = services.tts
        self.vad = SileroVad(services.vad_model_path)
        self.llm = LocalLlm(settings.ollama_url, settings.llm_model, settings.llm_num_ctx, settings.max_history_turns)
        self.claude = ClaudeBackground(settings.anthropic_api_key, settings.claude_model, settings.claude_max_tokens, settings.claude_effort)

        self.pending = bytearray()
        self.speech_frames: list[np.ndarray] = []
        self.in_speech = False
        self.speech_ms = 0.0
        self.silence_ms = 0.0
        self.ptt_active = False
        self.ptt_mode = False
        self.voice: str | None = None
        self.speed: float | None = None
        self.silence_limit_ms = float(settings.vad_silence_ms)
        self.tools = True
        self.wake_words: list[str] = []
        self.sleep_words: list[str] = list(wake.SLEEP_WORDS)
        self.awake = True
        self.idle_limit_s = 0.0
        self.last_heard = time.perf_counter()
        self.options: list[dict] = []
        self.option_turns = 0

        self.turn = 0
        self.play_end = 0.0
        self.speaking_announced = False
        self.end_watch: asyncio.Task | None = None
        self.response_task: asyncio.Task | None = None
        self.speculative_stt: asyncio.Task | None = None
        self.send_lock = asyncio.Lock()
        self.background_queue: asyncio.Queue[str] = asyncio.Queue()
        self.closed = False

    async def send_json(self, obj: dict) -> None:
        if self.closed:
            return
        try:
            async with self.send_lock:
                await self.ws.send_text(json.dumps(obj))
        except (WebSocketDisconnect, RuntimeError):
            self.closed = True

    async def send_audio(self, data: bytes) -> None:
        if self.closed:
            return
        try:
            async with self.send_lock:
                await self.ws.send_bytes(data)
        except (WebSocketDisconnect, RuntimeError):
            self.closed = True
            return
        now = time.perf_counter()
        self.play_end = max(self.play_end, now) + len(data) / 2 / settings.tts_sample_rate

    @property
    def speaking(self) -> bool:
        return time.perf_counter() < self.play_end

    async def _watch_playback_end(self) -> None:
        while time.perf_counter() < self.play_end:
            await asyncio.sleep(min(0.25, max(0.02, self.play_end - time.perf_counter())))
        if self.speaking_announced:
            self.speaking_announced = False
            await self.send_json({"type": "speaking_ended", "cancelled": False})

    async def _stop_speaking(self, cancelled: bool) -> None:
        self.play_end = 0.0
        if self.end_watch and not self.end_watch.done():
            self.end_watch.cancel()
        if self.speaking_announced:
            self.speaking_announced = False
            await self.send_json({"type": "speaking_ended", "cancelled": cancelled})

    async def run(self) -> None:
        await self.send_json({"type": "hello", "tts_sample_rate": settings.tts_sample_rate, "input_sample_rate": settings.input_sample_rate})
        drainer = asyncio.create_task(self._drain_background())
        idler = asyncio.create_task(self._watch_idle())
        try:
            while not self.closed:
                try:
                    msg = await self.ws.receive()
                except (WebSocketDisconnect, RuntimeError):
                    break
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    await self._on_audio(msg["bytes"])
                elif msg.get("text") is not None:
                    await self._on_control(json.loads(msg["text"]))
        finally:
            self.closed = True
            drainer.cancel()
            idler.cancel()
            await self._cancel_response()
            await self.claude.close()

    async def _on_control(self, msg: dict) -> None:
        t = msg.get("type")
        if t == "ptt":
            self.ptt_mode = True
            down = msg.get("state") == "down"
            if down and not self.ptt_active:
                self.ptt_active = True
                self._start_speech()
            elif not down and self.ptt_active:
                self.ptt_active = False
                await self._end_of_turn()
        elif t == "config":
            self.voice = msg.get("voice") or None
            self.speed = float(msg["speed"]) if msg.get("speed") else None
            log.info("voice set to %s speed %s", self.voice or "default", self.speed or "default")
            await self.send_json({"type": "config_ack", "voice": self.voice or settings.tts_voice, "speed": self.speed or settings.tts_speed})
        elif t == "wake":
            was_off = not self.wake_words
            self.wake_words = [str(w).strip() for w in msg.get("words") or [] if str(w).strip()]
            self.sleep_words = [str(w) for w in msg.get("sleep_words") or wake.SLEEP_WORDS]
            if msg.get("idle_s") is not None:
                self.idle_limit_s = float(msg["idle_s"])
            if not self.wake_words:
                self.awake = True
            elif msg.get("awake") is not None:
                self.awake = bool(msg["awake"])
            elif was_off:
                self.awake = False
            self.last_heard = time.perf_counter()
            log.info("wake words %s, awake %s, idle %s s", self.wake_words, self.awake, self.idle_limit_s)
            await self.send_json({"type": "wake_ack", "words": self.wake_words, "awake": self.awake, "idle_s": self.idle_limit_s})
        elif t == "choose":
            self.options = [o for o in msg.get("options") or [] if o.get("id") is not None]
            self.option_turns = int(msg.get("turns") or 3)
        elif t == "script":
            if msg.get("reset"):
                self.llm.reset(settings.max_history_turns)
                self.tools = True
                self.silence_limit_ms = float(settings.vad_silence_ms)
            if msg.get("clear"):
                await self._cancel_response()
                self.llm.history = []
            if msg.get("system"):
                self.llm.system_prompt = str(msg["system"])
            if msg.get("tools") is not None:
                self.tools = bool(msg["tools"])
            if msg.get("silence_ms"):
                self.silence_limit_ms = float(msg["silence_ms"])
            if msg.get("history_turns"):
                self.llm.max_history_turns = int(msg["history_turns"])
            log.info("script set: %s chars, tools %s, silence %s ms", len(self.llm.system_prompt), self.tools, self.silence_limit_ms)
            await self.send_json({"type": "script_ack", "silence_ms": self.silence_limit_ms, "tools": self.tools})
        elif t == "note":
            text = str(msg.get("text", "")).strip()
            if not text:
                return
            if msg.get("respond") and self.awake:
                asyncio.create_task(self._note_then_speak(text))
            else:
                self.llm.add_note(text)
            await self.send_json({"type": "note_ack", "text": text, "respond": bool(msg.get("respond"))})
        elif t == "ping":
            await self.send_json({"type": "pong", "t": msg.get("t"), "server_t": time.time()})
        elif t == "text":
            await self._cancel_response()
            timing = TurnTiming(self._next_turn())
            timing.mark("eot")
            self.response_task = asyncio.create_task(self._route(str(msg.get("text", "")), timing, spoken=False))

    async def _on_audio(self, data: bytes) -> None:
        self.pending += data
        frame_bytes = CHUNK * 2
        while len(self.pending) >= frame_bytes:
            frame = np.frombuffer(bytes(self.pending[:frame_bytes]), dtype=np.int16)
            del self.pending[:frame_bytes]
            await self._on_frame(frame)

    async def _on_frame(self, frame: np.ndarray) -> None:
        if self.ptt_mode:
            if self.ptt_active:
                self.speech_frames.append(frame)
            return
        prob = self.vad.probability(frame.astype(np.float32) / 32768.0)
        if prob >= settings.vad_threshold:
            if not self.in_speech:
                self._start_speech()
            self.speech_ms += CHUNK_MS
            self.silence_ms = 0.0
            self.speech_frames.append(frame)
            if self.speaking and self.speech_ms >= settings.barge_in_min_speech_ms:
                await self._barge_in()
            return
        if not self.in_speech:
            return
        self.speech_frames.append(frame)
        if self.silence_ms == 0.0 and self.speech_ms >= settings.vad_min_speech_ms:
            self._speech_end_time = time.perf_counter()
            self._kick_speculative_stt()
        self.silence_ms += CHUNK_MS
        if self.silence_ms >= self.silence_limit_ms:
            if self.speech_ms >= settings.vad_min_speech_ms:
                await self._end_of_turn()
            else:
                self._reset_speech()

    def _start_speech(self) -> None:
        asyncio.create_task(self.send_json({"type": "user_speech_start"}))
        self.last_heard = time.perf_counter()
        self.in_speech = True
        self.speech_ms = 0.0
        self.silence_ms = 0.0
        self.speech_frames = []
        self._cancel_speculative()

    def _reset_speech(self) -> None:
        self.in_speech = False
        self.speech_frames = []
        self.speech_ms = 0.0
        self.silence_ms = 0.0
        self._cancel_speculative()

    def _cancel_speculative(self) -> None:
        if self.speculative_stt and not self.speculative_stt.done():
            self.speculative_stt.cancel()
        self.speculative_stt = None

    def _kick_speculative_stt(self) -> None:
        self._cancel_speculative()
        audio = np.concatenate(self.speech_frames)
        self._speculative_started = time.perf_counter()
        self.speculative_stt = asyncio.create_task(self._timed_stt(audio))

    async def _timed_stt(self, audio: np.ndarray) -> tuple[str, float]:
        text = await self.stt.transcribe(audio)
        return text, time.perf_counter()

    def _next_turn(self) -> int:
        self.turn += 1
        return self.turn

    async def _barge_in(self) -> None:
        log.info("barge-in")
        await self._cancel_response()
        await self.send_json({"type": "interrupt"})

    async def _end_of_turn(self) -> None:
        timing = TurnTiming(self._next_turn())
        timing.marks["speech_end"] = getattr(self, "_speech_end_time", time.perf_counter())
        timing.mark("eot")
        frames = self.speech_frames
        spec = self.speculative_stt
        spec_started = getattr(self, "_speculative_started", None)
        self.in_speech = False
        self.speech_frames = []
        self.speculative_stt = None
        self.vad.reset()
        if not frames:
            return
        await self.send_json({"type": "user_speech_end"})
        await self._cancel_response()
        self.response_task = asyncio.create_task(self._respond(frames, spec, spec_started, timing))

    async def _cancel_response(self) -> None:
        task = self.response_task
        self.response_task = None
        if task and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        await self._stop_speaking(cancelled=True)

    async def _respond(self, frames: list[np.ndarray], spec: asyncio.Task | None, spec_started: float | None, timing: TurnTiming) -> None:
        if spec is not None and spec_started is not None:
            timing.marks["stt_start"] = spec_started
            text, done_at = await spec
            timing.marks["stt_done"] = done_at
        else:
            timing.mark("stt_start")
            text = await self.stt.transcribe(np.concatenate(frames))
            timing.mark("stt_done")
        if not text or len(text.strip(" .")) < 2:
            log.info("empty transcript, ignoring")
            await self.send_json({"type": "transcript", "text": text, "final": True})
            return
        await self._route(text, timing, spoken=True)

    async def _route(self, text: str, timing: TurnTiming, spoken: bool) -> None:
        if self.wake_words and not self.awake:
            rest = wake.after_wake(text, self.wake_words) if spoken else text
            if rest is None:
                await self.send_json({"type": "ignored"})
                return
            self.awake = True
            self.last_heard = time.perf_counter()
            command = len(wake.words_of(rest)) >= 2
            log.info("awake%s", " with a request" if command else "")
            await self.send_json({"type": "awake", "command": command})
            if not command:
                return
            text = rest
        elif self.wake_words and wake.asks_sleep(text, self.sleep_words):
            await self.send_json({"type": "transcript", "text": text, "final": True})
            await self._sleep("asked")
            return
        if spoken:
            await self.send_json({"type": "transcript", "text": text, "final": True})
        if self.options:
            choice, declined = wake.pick(text, self.options)
            self.option_turns -= 1
            if choice is not None:
                self.options = []
                log.info("chose %s", choice)
                await self.send_json({"type": "chosen", "id": choice})
                return
            if declined or self.option_turns <= 0:
                self.options = []
        await self._handle_user_text(text, timing)

    async def _sleep(self, reason: str) -> None:
        self.awake = False
        self.options = []
        log.info("asleep (%s)", reason)
        await self.send_json({"type": "asleep", "reason": reason})

    async def _watch_idle(self) -> None:
        while not self.closed:
            await asyncio.sleep(1)
            if not (self.wake_words and self.awake and self.idle_limit_s):
                continue
            if self.speaking or self.in_speech or (self.response_task and not self.response_task.done()):
                self.last_heard = time.perf_counter()
            elif time.perf_counter() - self.last_heard > self.idle_limit_s:
                await self._sleep("idle")

    async def _handle_user_text(self, text: str, timing: TurnTiming) -> None:
        self.llm.add_user(f"[{time.strftime('%a %m/%d %I:%M %p')}] {text}")
        await self._generate_and_speak(timing)

    async def _generate_and_speak(self, timing: TurnTiming) -> None:
        timing.mark("llm_start")
        chunker = SentenceChunker()
        full_text = ""
        tool_calls = []
        tts_queue: asyncio.Queue[str | None] = asyncio.Queue()
        speaker = asyncio.create_task(self._speak_worker(tts_queue, timing))
        try:
            async for ev in self.llm.stream(tools=self.tools):
                if ev.text:
                    timing.mark("llm_first_token")
                    full_text += ev.text
                    for sentence in chunker.push(ev.text):
                        await tts_queue.put(sentence)
                if ev.tool_calls:
                    tool_calls.extend(ev.tool_calls)
            timing.mark("llm_done")
            for sentence in chunker.flush():
                await tts_queue.put(sentence)
            self.llm.add_assistant(full_text, [
                {"function": {"name": tc.name, "arguments": tc.arguments}} for tc in tool_calls
            ] or None)
            if tool_calls:
                follow = await self._run_tools(tool_calls, tts_queue, timing)
                full_text = (full_text + " " + follow).strip()
            await tts_queue.put(None)
            await speaker
            await self.send_json({"type": "assistant_text", "text": full_text})
            summary = timing.summary()
            log.info("turn %s timing %s", timing.turn, summary)
            await self.send_json({"type": "timing", **summary})
        except asyncio.CancelledError:
            speaker.cancel()
            if full_text:
                self.llm.add_assistant(full_text + " [interrupted]")
                await self.send_json({"type": "assistant_text", "text": full_text, "interrupted": True})
            raise

    async def _run_tools(self, tool_calls, tts_queue: asyncio.Queue, timing: TurnTiming) -> str:
        for tc in tool_calls:
            if tc.name != "ask_claude":
                self.llm.add_tool_result(tc.name, "Unknown tool.")
                continue
            question = str(tc.arguments.get("question", "")).strip()
            context = str(tc.arguments.get("context", "")).strip()
            if not question:
                self.llm.add_tool_result(tc.name, "No question given.")
                continue
            handed = self.claude.ask(question, context, self.llm.history, self.background_queue)
            note = "Handed off to the background model." if handed else "Background model is not configured; answer briefly yourself and say so."
            self.llm.add_tool_result(tc.name, note)
            await self.send_json({"type": "handoff", "question": question, "accepted": handed})
        chunker = SentenceChunker()
        follow = ""
        async for ev in self.llm.stream(tools=False):
            if ev.text:
                follow += ev.text
                for s in chunker.push(ev.text):
                    await tts_queue.put(s)
        for s in chunker.flush():
            await tts_queue.put(s)
        if follow:
            self.llm.add_assistant(follow)
        return follow

    async def _speak_worker(self, q: asyncio.Queue, timing: TurnTiming) -> None:
        first = True
        try:
            while True:
                sentence = await q.get()
                if sentence is None:
                    break
                if first:
                    timing.mark("tts_start")
                async for chunk in self.tts.synthesize(sentence, self.voice, self.speed):
                    if first:
                        timing.mark("tts_first_audio")
                        self.speaking_announced = True
                        await self.send_json({"type": "speaking_started", "text": sentence})
                        timing.mark("first_audio_sent")
                        first = False
                    await self.send_audio(chunk)
        finally:
            if self.speaking_announced:
                if self.end_watch and not self.end_watch.done():
                    self.end_watch.cancel()
                self.end_watch = asyncio.create_task(self._watch_playback_end())

    async def _idle(self) -> None:
        while self.speaking or (self.response_task and not self.response_task.done()) or self.in_speech:
            await asyncio.sleep(0.15)

    async def _note_then_speak(self, text: str) -> None:
        await self._idle()
        if self.closed:
            return
        self.last_heard = time.perf_counter()
        self.llm.add_note(text)
        timing = TurnTiming(self._next_turn())
        timing.mark("eot")
        self.response_task = asyncio.create_task(self._generate_and_speak(timing))

    async def _drain_background(self) -> None:
        while not self.closed:
            answer = await self.background_queue.get()
            await self._idle()
            await asyncio.sleep(0.6)
            self.llm.add_background(answer)
            await self.send_json({"type": "background_answer", "text": answer})
            timing = TurnTiming(self._next_turn())
            timing.mark("eot")
            self.response_task = asyncio.create_task(self._generate_and_speak(timing))
