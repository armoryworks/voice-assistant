"""Shared client session: mic -> server WebSocket -> speaker, barge-in, levels, state.

Front ends (CLI, TUI, face) construct a VoiceSession, pass an on_event callback,
and await run(). Events are the server's JSON messages plus local ones:
  connected, disconnected, state {state}, mic_level/out_level are read as attributes.
"""
import asyncio
import json
import math
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd
import websockets

IN_RATE = 16000
IN_BLOCK = 320
STATES = ("connecting", "listening", "hearing", "thinking", "speaking")
AEC_UNIT = "voice-ec.service"
AEC_SOURCE = "voice_ec_source"
AEC_DEVICE = "voice_ec"
IDLE_S = 45
IDLE_IN_TASK_S = 600
HALF_DUPLEX_TAIL_S = 0.35
INBOX = "~/.local/share/voice-client/inbox"


def _systemctl(*args: str) -> None:
    subprocess.run(["systemctl", "--user", *args], check=False, capture_output=True)


def _aec_present() -> bool:
    r = subprocess.run(["pactl", "list", "short", "sources"], check=False, capture_output=True, text=True)
    return AEC_SOURCE in r.stdout


async def aec_start(timeout: float = 5.0) -> bool:
    await asyncio.to_thread(_systemctl, "start", AEC_UNIT)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if await asyncio.to_thread(_aec_present):
            return True
        await asyncio.sleep(0.1)
    return False


async def aec_stop() -> None:
    await asyncio.to_thread(_systemctl, "stop", AEC_UNIT)


def _rms(pcm: bytes) -> float:
    if not pcm:
        return 0.0
    a = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    return float(min(1.0, math.sqrt(float(np.mean(a * a))) / 6000.0))


class Playback:
    """Ring-buffered output stream. flush() drops everything queued, instantly."""

    def __init__(self, rate: int, device, on_level):
        self.rate = rate
        self.lock = threading.Lock()
        self.buf = bytearray()
        self.on_level = on_level
        self.first_play_t: float | None = None
        self.last_play_t = 0.0
        self.stream = sd.RawOutputStream(samplerate=rate, channels=1, dtype="int16", blocksize=480, device=device, callback=self._cb, latency="low")
        self.stream.start()

    def _cb(self, outdata, frames, t, status):
        need = frames * 2
        with self.lock:
            chunk = bytes(self.buf[:need])
            del self.buf[:need]
            if chunk:
                self.last_play_t = time.perf_counter()
                if self.first_play_t is None:
                    self.first_play_t = self.last_play_t
        outdata[: len(chunk)] = chunk
        if len(chunk) < need:
            outdata[len(chunk):] = b"\x00" * (need - len(chunk))
        self.on_level(_rms(chunk))

    def push(self, data: bytes) -> None:
        with self.lock:
            self.buf += data

    def flush(self) -> None:
        with self.lock:
            self.buf.clear()

    def arm(self) -> None:
        with self.lock:
            self.first_play_t = None

    def queued_ms(self) -> float:
        with self.lock:
            return len(self.buf) / 2 / self.rate * 1000

    def audible(self, tail_s: float) -> bool:
        return self.queued_ms() > 0 or time.perf_counter() - self.last_play_t < tail_s

    def close(self) -> None:
        self.stream.stop()
        self.stream.close()


def _tone(rate: int, notes: tuple[int, ...]) -> bytes:
    length = int(rate * 0.09)
    fade = np.minimum(1.0, np.minimum(np.arange(length), length - np.arange(length)) / (rate * 0.01))
    return b"".join((np.sin(2 * np.pi * note * np.arange(length) / rate) * fade * 5000).astype(np.int16).tobytes() for note in notes)


class TaskFolder:
    """Files of a scripted session, all in one folder: script.md is the system prompt, brief.md is sent
    as a note on every start, cues.txt is watched (each new line becomes a note; a line starting with
    ! is spoken to as soon as the assistant is idle), transcript.jsonl and audio/ are written."""

    OPENING = "The person has just sat down. Greet them in one short sentence, then ask your first question."
    RESUMING = "You are picking this up again after a break. Welcome them back in one short sentence, then ask your next question."

    def __init__(self, folder: str, silence_ms: int | None = None, title: str = "", item: str | None = None):
        self.folder = Path(folder).expanduser()
        self.title = title or self.folder.name
        self.item = item
        self.silence_ms = silence_ms or 1600
        self.cues = self.folder / "cues.txt"
        self.cues.touch()
        self.cues_read = self.cues.stat().st_size
        self.started = False
        self.audio: wave.Wave_write | None = None

    def script(self) -> str:
        return (self.folder / "script.md").read_text().strip()

    def brief(self) -> str:
        brief = self.folder / "brief.md"
        return brief.read_text().strip() if brief.exists() else ""

    def recap(self) -> str:
        said = {}
        log = self.folder / "transcript.jsonl"
        for line in log.read_text().splitlines() if log.exists() else []:
            entry = json.loads(line)
            if entry.get("who") in ("you", "assistant") and entry.get("text"):
                said[entry["who"]] = entry["text"]
        if not said:
            return ""
        return "Where the last sitting stopped. Your last question: " + said.get("assistant", "(none)")[-300:] + " Their last answer: " + said.get("you", "(none)")[-500:]

    def log(self, who: str, text: str, **more) -> None:
        with open(self.folder / "transcript.jsonl", "a") as out:
            out.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "who": who, "text": text, **more}) + "\n")

    def new_cues(self) -> list[str]:
        size = self.cues.stat().st_size
        if size < self.cues_read:
            self.cues_read = 0
        if size == self.cues_read:
            return []
        with open(self.cues, "rb") as source:
            source.seek(self.cues_read)
            fresh = source.read()
        whole = fresh[: fresh.rfind(b"\n") + 1]
        self.cues_read += len(whole)
        return [line.strip() for line in whole.decode("utf-8", "replace").splitlines() if line.strip()]

    def open_audio(self) -> None:
        (self.folder / "audio").mkdir(exist_ok=True)
        self.audio = wave.open(str(self.folder / "audio" / time.strftime("%Y%m%d-%H%M%S.wav")), "wb")
        self.audio.setnchannels(1)
        self.audio.setsampwidth(2)
        self.audio.setframerate(IN_RATE)

    def close_audio(self) -> None:
        if self.audio is not None:
            self.audio.close()
            self.audio = None


class Inbox:
    """Pending tasks, one JSON file each: {"title", "about", "folder", "status"}. The folder is a
    TaskFolder; status is pending, active or done. events.jsonl records what was started and paused."""

    def __init__(self, folder: str):
        self.folder = Path(folder).expanduser()
        self.folder.mkdir(parents=True, exist_ok=True)

    def pending(self) -> list[dict]:
        items = []
        for path in sorted(self.folder.glob("*.json")):
            try:
                item = json.loads(path.read_text())
            except ValueError:
                continue
            if item.get("status", "pending") == "done" or not item.get("title"):
                continue
            if not (Path(str(item.get("folder", ""))).expanduser() / "script.md").is_file():
                continue
            items.append({**item, "id": path.stem})
        return items

    def mark(self, item: str, status: str) -> None:
        path = self.folder / f"{item}.json"
        if path.exists():
            path.write_text(json.dumps({**json.loads(path.read_text()), "status": status}, indent=2) + "\n")
        with open(self.folder / "events.jsonl", "a") as out:
            out.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "item": item, "status": status}) + "\n")


class VoiceSession:
    def __init__(self, server: str, input_device=None, output_device=None, ptt: bool = False, ptt_key: str = "scroll_lock", on_event=None, say: str | None = None, debug: bool = False, interview: TaskFolder | None = None, wake: list[str] | None = None, inbox: Inbox | None = None, half_duplex: bool = False):
        self.server = server
        self.input_device = input_device
        self.output_device = output_device
        self.ptt = ptt
        self.ptt_key = ptt_key
        self.on_event = on_event or (lambda ev: None)
        self.say = say
        self.debug = debug
        self.interview = interview
        self.task: TaskFolder | None = None
        self.wake = wake or []
        self.inbox = inbox
        self.half_duplex = half_duplex
        self.acked: set[str] = set()

        self.state = "connecting"
        self.connected = False
        self.muted = False
        self.ptt_down = threading.Event()
        self.handoff_pending = 0
        self.mic_level = 0.0
        self.out_level = 0.0
        self.net_rtt_ms: float | None = None
        self.last_timing: dict | None = None
        self.transcript: list[tuple[str, str]] = []
        self.dropped = 0
        self.voice: str | None = None
        self.speed: float | None = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._ws = None
        self._stop = asyncio.Event()
        self._mic_q: asyncio.Queue[bytes] | None = None
        self._ptt_q: asyncio.Queue[bool] | None = None
        self._playback: Playback | None = None
        self._speaking_started_t: float | None = None
        self._out_level_raw = 0.0

    # ---- public controls -------------------------------------------------
    def stop(self) -> None:
        if self._loop:
            self._loop.call_soon_threadsafe(self._stop.set)

    def set_muted(self, muted: bool) -> None:
        self.muted = muted
        self._emit({"type": "mute", "muted": muted})

    def set_ptt(self, down: bool) -> None:
        if down:
            self.ptt_down.set()
        else:
            self.ptt_down.clear()
        if self._loop and self._ptt_q is not None:
            self._loop.call_soon_threadsafe(self._ptt_q.put_nowait, down)

    def set_voice(self, voice: str | None, speed: float | None = None) -> None:
        """Ask the server to use this Kokoro voice for the rest of the session (None = server default)."""
        self.voice, self.speed = voice, speed
        if self._loop and self._ws is not None:
            self._loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._send_config()))

    async def _send_config(self) -> None:
        if self._ws is not None:
            await self._ws.send(json.dumps({"type": "config", "voice": self.voice, "speed": self.speed}))

    async def send_text(self, text: str) -> None:
        if self._ws is not None and text.strip():
            await self._ws.send(json.dumps({"type": "text", "text": text.strip()}))
            self._add("you", text.strip())
            if self.task:
                self.task.log("you", text.strip(), typed=True)

    async def send_note(self, text: str, respond: bool = False) -> None:
        if self._ws is not None and text.strip():
            await self._ws.send(json.dumps({"type": "note", "text": text.strip(), "respond": respond}))

    async def _send(self, **message) -> None:
        if self._ws is not None:
            await self._ws.send(json.dumps(message))

    async def _start_task(self, task: TaskFolder) -> None:
        self.task = task
        resuming = task.started or bool(task.recap())
        await self._send(type="script", system=task.script(), tools=False, silence_ms=task.silence_ms, history_turns=200, clear=True)
        if self.wake:
            await self._send(type="wake", words=self.wake, idle_s=IDLE_IN_TASK_S, awake=True)
        task.open_audio()
        task.log("session", "started")
        for note in (task.brief(), task.recap()):
            if note:
                await self.send_note(note)
        if not self.say:
            await self.send_note(TaskFolder.RESUMING if resuming else TaskFolder.OPENING, respond=True)
        task.started = True
        if self.inbox and task.item:
            self.inbox.mark(task.item, "active")
        self._emit({"type": "task", "title": task.title, "state": "started"})

    async def _pause_task(self, why: str) -> None:
        task, self.task = self.task, None
        if task is None:
            return
        task.close_audio()
        task.log("session", why)
        if self.inbox and task.item:
            self.inbox.mark(task.item, "pending")
        await self._send(type="script", reset=True, clear=True)
        if self.wake:
            await self._send(type="wake", words=self.wake, idle_s=IDLE_S)
        self._emit({"type": "task", "title": task.title, "state": why})

    async def _on_awake(self, with_request: bool) -> None:
        items = self.inbox.pending() if self.inbox and not self.task else []
        if not items:
            if not with_request:
                await self.send_note("The person just called you by name. Answer with a greeting of two or three words and wait.", respond=True)
            return
        await self._send(type="choose", options=[{"id": item["id"], "title": item["title"]} for item in items], turns=3)
        listing = " ".join(f"{place}. {item['title']}." + (f" ({item['about']})" if item.get("about") else "") for place, item in enumerate(items, 1))
        count = "one item" if len(items) == 1 else f"{len(items)} items"
        if with_request:
            await self.send_note(f"Their inbox has {count} waiting: {listing} After you have answered them, say so in one sentence and ask whether to work on one.")
        else:
            await self.send_note(f"The person just called you by name. Their inbox has {count} waiting: {listing} Tell them how many are waiting, name each one in a few words, and ask which one to work on. Do not start any of them yourself.", respond=True)

    async def _on_chosen(self, item_id: str) -> None:
        item = next((item for item in self.inbox.pending() if item["id"] == item_id), None) if self.inbox else None
        if item:
            await self._start_task(TaskFolder(item["folder"], None, item["title"], item["id"]))

    # ---- internals -------------------------------------------------------
    def _emit(self, ev: dict) -> None:
        try:
            self.on_event(ev)
        except Exception as e:
            if self.debug:
                print(f"[event handler] {e}", file=sys.stderr)

    def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self._emit({"type": "state", "state": state})

    def _add(self, who: str, text: str) -> None:
        self.transcript.append((who, text))
        del self.transcript[:-200]

    def _on_out_level(self, level: float) -> None:
        self._out_level_raw = level
        self.out_level = max(level, self.out_level * 0.85)

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        while not self._stop.is_set():
            try:
                await self._run_once()
            except (OSError, websockets.exceptions.WebSocketException) as e:
                self.connected = False
                self._set_state("connecting")
                self._emit({"type": "disconnected", "error": str(e)})
                if self._stop.is_set():
                    break
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=3)
                except asyncio.TimeoutError:
                    pass

    async def _run_once(self) -> None:
        loop = self._loop
        assert loop is not None
        self._mic_q = mic_q = asyncio.Queue(maxsize=200)
        self._ptt_q = ptt_q = asyncio.Queue()

        def _enqueue(data: bytes):
            if self.task and self.task.audio is not None:
                self.task.audio.writeframesraw(data)
            try:
                mic_q.put_nowait(data)
            except asyncio.QueueFull:
                self.dropped += 1

        def mic_cb(indata, frames, t, status):
            pcm = bytes(indata)
            level = _rms(pcm)
            self.mic_level = max(level, self.mic_level * 0.8)
            if self.muted or (self.ptt and not self.ptt_down.is_set()):
                return
            if self.half_duplex and self._playback is not None and self._playback.audible(HALF_DUPLEX_TAIL_S):
                pcm = bytes(len(pcm))
            loop.call_soon_threadsafe(_enqueue, pcm)

        async with websockets.connect(self.server, max_size=16 * 1024 * 1024, ping_interval=20) as ws:
            self._ws = ws
            hello = json.loads(await ws.recv())
            out_rate = hello.get("tts_sample_rate", 24000)
            uses_aec = AEC_DEVICE in (self.input_device, self.output_device)
            if uses_aec and not await aec_start():
                self._emit({"type": "error", "text": "echo-cancel nodes did not come up; check: systemctl --user status voice-ec"})
            self._playback = playback = Playback(out_rate, self.output_device, self._on_out_level)
            self.connected = True
            self._set_state("listening")
            self._emit({"type": "connected", "server": self.server, "out_rate": out_rate})

            if self.voice or self.speed:
                await self._send_config()
            self.acked.clear()
            if self.wake:
                await self._send(type="wake", words=self.wake, idle_s=IDLE_S, awake=bool(self.interview))
            if self.interview:
                await self._start_task(self.interview)
            if self.say:
                await self.send_text(self.say)
                self.say = None

            mic = sd.RawInputStream(samplerate=IN_RATE, channels=1, dtype="int16", blocksize=IN_BLOCK, device=self.input_device, callback=mic_cb, latency="low")
            mic.start()

            async def sender():
                while True:
                    await ws.send(await mic_q.get())

            async def ptt_sender():
                while True:
                    down = await ptt_q.get()
                    await ws.send(json.dumps({"type": "ptt", "state": "down" if down else "up"}))

            async def pinger():
                while True:
                    await ws.send(json.dumps({"type": "ping", "t": time.perf_counter()}))
                    await asyncio.sleep(5)

            async def cue_reader():
                await asyncio.sleep(3)
                expected = {"wake_ack"} if self.wake else set()
                expected |= {"script_ack"} if self.interview else set()
                if expected - self.acked:
                    self._emit({"type": "error", "text": "the server ignored the wake word or script: it needs the version that understands wake, script and note messages"})
                while True:
                    task = self.task
                    for cue in task.new_cues() if task else []:
                        respond = cue.startswith("!")
                        cue = cue.lstrip("! ")
                        await self.send_note(cue, respond)
                        task.log("cue", cue, spoken_now=respond)
                        self._emit({"type": "cue", "text": cue, "respond": respond})
                    await asyncio.sleep(0.5)

            async def receiver():
                async for msg in ws:
                    if isinstance(msg, bytes):
                        playback.push(msg)
                        continue
                    ev = json.loads(msg)
                    self._handle(ev, playback)

            tasks = [asyncio.create_task(c()) for c in (sender, receiver, pinger, ptt_sender, cue_reader)]
            stop_task = asyncio.create_task(self._stop.wait())
            try:
                done, _ = await asyncio.wait([*tasks, stop_task], return_when=asyncio.FIRST_COMPLETED)
                for d in done:
                    if d is not stop_task and d.exception():
                        raise d.exception()
            finally:
                for t in tasks:
                    t.cancel()
                stop_task.cancel()
                mic.stop()
                mic.close()
                playback.close()
                self._playback = None
                self._ws = None
                self.connected = False
                if self.task:
                    self.task.close_audio()
                    self.task.log("session", "disconnected")
                    if self.inbox and self.task.item:
                        self.inbox.mark(self.task.item, "pending")
                    self.task = None
                if uses_aec:
                    await aec_stop()

    def _handle(self, ev: dict, playback: Playback) -> None:
        t = ev.get("type")
        if t == "pong":
            self.net_rtt_ms = (time.perf_counter() - ev["t"]) * 1000
            return
        if t in ("script_ack", "wake_ack"):
            self.acked.add(t)
        elif t == "awake":
            playback.push(_tone(playback.rate, (660, 880)))
            asyncio.ensure_future(self._on_awake(bool(ev.get("command"))))
        elif t == "asleep":
            playback.push(_tone(playback.rate, (660, 440)))
            self._set_state("listening")
            if self.task and not self.interview:
                asyncio.ensure_future(self._pause_task("paused"))
        elif t == "chosen":
            asyncio.ensure_future(self._on_chosen(str(ev.get("id"))))
        elif t == "ignored":
            self._set_state("listening")
        elif t == "config_ack":
            self._add("voice", f"{ev.get('voice')} @ {ev.get('speed')}x")
        elif t == "user_speech_start":
            self._set_state("hearing")
        elif t == "user_speech_end":
            playback.arm()
            self._set_state("thinking")
        elif t == "transcript":
            self._add("you", ev.get("text", ""))
            if self.task and ev.get("text", "").strip():
                self.task.log("you", ev["text"].strip())
        elif t == "speaking_started":
            self._speaking_started_t = time.perf_counter()
            self._set_state("speaking")
        elif t == "interrupt":
            playback.flush()
            self._set_state("hearing")
        elif t == "speaking_ended":
            if ev.get("cancelled"):
                playback.flush()
            self._set_state("listening")
        elif t == "assistant_text":
            self._add("assistant", ev.get("text", ""))
            if self.task:
                self.task.log("assistant", ev.get("text", ""), interrupted=bool(ev.get("interrupted")))
        elif t == "handoff":
            if ev.get("accepted"):
                self.handoff_pending += 1
            self._add("handoff", ev.get("question", "") + ("" if ev.get("accepted") else "  (no API key; not sent)"))
        elif t == "background_answer":
            self.handoff_pending = max(0, self.handoff_pending - 1)
            self._add("claude", ev.get("text", ""))
        elif t == "timing":
            ev = dict(ev)
            ev["net_rtt_ms"] = round(self.net_rtt_ms, 1) if self.net_rtt_ms is not None else None
            if playback.first_play_t and self._speaking_started_t:
                ev["client_first_play_ms"] = round((playback.first_play_t - self._speaking_started_t) * 1000, 1)
            self.last_timing = ev
        self._emit(ev)


def format_timing(ev: dict) -> str:
    def f(k):
        v = ev.get(k)
        return "?" if v is None else f"{v:.0f}"
    return (f"eot={f('eot_detect_ms')}ms stt={f('stt_ms')}ms llm_ttft={f('llm_first_token_ms')}ms "
            f"tts_first={f('tts_first_audio_ms')}ms speech_end->first_audio={f('speech_end_to_first_audio_ms')}ms "
            f"net_rtt={f('net_rtt_ms')}ms client_play={f('client_first_play_ms')}ms")


def resolve_devices(input_device, output_device):
    def norm(v):
        return int(v) if isinstance(v, str) and v.isdigit() else (v or None)
    input_device, output_device = norm(input_device), norm(output_device)
    if input_device is None or output_device is None:
        names = [d["name"] for d in sd.query_devices()]
        if "voice_ec" in names:
            input_device = input_device or "voice_ec"
            output_device = output_device or "voice_ec"
    return input_device, output_device


def add_common_args(p, ptt_default_key="scroll_lock"):
    import os
    p.add_argument("--server", default=os.environ.get("VOICE_SERVER") or "ws://localhost:8765/ws")
    p.add_argument("--input-device", default=os.environ.get("VOICE_INPUT_DEVICE") or None)
    p.add_argument("--output-device", default=os.environ.get("VOICE_OUTPUT_DEVICE") or None)
    p.add_argument("--ptt", action="store_true", help="push-to-talk instead of open mic")
    p.add_argument("--ptt-key", default=os.environ.get("VOICE_PTT_KEY", ptt_default_key))
    p.add_argument("--debug", action="store_true", help="print per-turn timing")
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--say", default=None, help="on connect, make the assistant respond to this text (echo-cancel test)")
    p.add_argument("--interview", default=None, metavar="FOLDER", help="scripted session: folder holding script.md (and brief.md, cues.txt); the transcript and audio are saved there")
    p.add_argument("--silence-ms", type=int, default=None, help="with --interview: how long a pause ends your turn (default 1600)")
    p.add_argument("--wake", default=os.environ.get("VOICE_WAKE") or None, metavar="WORDS", help="stay silent until one of these comma-separated words or phrases is heard")
    p.add_argument("--half-duplex", action="store_true", default=bool(os.environ.get("VOICE_HALF_DUPLEX")), help="close the mic while the assistant is speaking: no barge-in, but it cannot hear itself through loud speakers")
    p.add_argument("--inbox", nargs="?", const=INBOX, default=os.environ.get("VOICE_INBOX") or None, metavar="FOLDER", help=f"on waking, offer the pending tasks in this folder (default {INBOX})")


def session_options(args) -> dict:
    return {
        "interview": TaskFolder(args.interview, args.silence_ms) if args.interview else None,
        "wake": [word.strip() for word in (args.wake or "").split(",") if word.strip()],
        "inbox": Inbox(args.inbox) if args.inbox else None,
        "half_duplex": args.half_duplex,
    }
