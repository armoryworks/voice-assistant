#!/usr/bin/env python3
"""End-to-end turn test without a microphone.

Synthesizes the user's utterance with Kokoro (so the audio is real speech, not a
sine wave), streams it to the orchestrator at real-time pace as 16 kHz PCM, then
records what came back and the server's timing summary.

  python3 turn_test.py "What is the capital of France?"
  python3 turn_test.py --barge-in "Tell me a long story about a lighthouse." "Stop, what time is it?"
"""
import argparse
import asyncio
import json
import os
import sys
import time

import httpx
import numpy as np
import websockets

SERVER = os.environ.get("VOICE_SERVER") or "ws://localhost:8765/ws"
KOKORO = os.environ.get("KOKORO_URL") or "http://localhost:8880"


def synth_16k(text: str, voice: str = "am_adam") -> bytes:
    r = httpx.post(f"{KOKORO}/v1/audio/speech", json={"model": "kokoro", "input": text, "voice": voice, "response_format": "pcm", "speed": 1.0}, timeout=60)
    r.raise_for_status()
    pcm24 = np.frombuffer(r.content, dtype=np.int16).astype(np.float32)
    n16 = int(len(pcm24) * 16000 / 24000)
    idx = np.linspace(0, len(pcm24) - 1, n16)
    pcm16 = np.interp(idx, np.arange(len(pcm24)), pcm24)
    return (pcm16 * 0.8).astype(np.int16).tobytes()


async def stream_audio(ws, pcm: bytes, frame_ms: int = 20) -> None:
    frame = 16000 * frame_ms // 1000 * 2
    t0 = time.perf_counter()
    for i in range(0, len(pcm), frame):
        await ws.send(pcm[i : i + frame])
        target = t0 + (i // frame + 1) * frame_ms / 1000
        await asyncio.sleep(max(0, target - time.perf_counter()))


async def send_silence(ws, ms: int) -> None:
    await stream_audio(ws, b"\x00" * (16000 * ms // 1000 * 2))


async def run(args) -> int:
    utterances = [synth_16k(u) for u in args.utterances]
    async with websockets.connect(args.server, max_size=16 * 1024 * 1024) as ws:
        hello = json.loads(await ws.recv())
        if args.voice:
            await ws.send(json.dumps({"type": "config", "voice": args.voice, "speed": args.speed}))
        events: list[dict] = []
        audio_bytes = 0
        first_audio_t: float | None = None
        interrupt_t: float | None = None
        done = asyncio.Event()

        async def receiver():
            nonlocal audio_bytes, first_audio_t, interrupt_t
            async for msg in ws:
                if isinstance(msg, bytes):
                    audio_bytes += len(msg)
                    if first_audio_t is None:
                        first_audio_t = time.perf_counter()
                    continue
                ev = json.loads(msg)
                ev["_t"] = time.perf_counter()
                events.append(ev)
                if ev["type"] == "interrupt":
                    interrupt_t = ev["_t"]
                if ev["type"] == "timing" and not args.barge_in:
                    done.set()
                if ev["type"] == "speaking_ended" and args.barge_in and interrupt_t:
                    done.set()

        rx = asyncio.create_task(receiver())
        await send_silence(ws, 300)
        first_end: float | None = None
        for i, pcm in enumerate(utterances):
            if i > 0:
                while not any(e["type"] == "speaking_started" for e in events):
                    await asyncio.sleep(0.02)
                await asyncio.sleep(args.barge_after)
                barge_start = time.perf_counter()
            await stream_audio(ws, pcm)
            if i == 0:
                first_end = time.perf_counter()
            await send_silence(ws, 400)
        try:
            await asyncio.wait_for(done.wait(), timeout=args.timeout)
        except asyncio.TimeoutError:
            print("TIMEOUT waiting for turn", file=sys.stderr)
        await send_silence(ws, 200)
        await asyncio.sleep(0.3)
        rx.cancel()

    print(f"tts sample rate {hello.get('tts_sample_rate')}  audio received {audio_bytes / 2 / hello.get('tts_sample_rate', 24000):.2f}s")
    for ev in events:
        t = ev["type"]
        if t == "transcript":
            print(f"  transcript: {ev['text']!r}")
        elif t == "assistant_text":
            print(f"  assistant:  {ev['text']!r}")
        elif t == "handoff":
            print(f"  handoff:    {ev['question']!r} accepted={ev['accepted']}")
        elif t == "background_answer":
            print(f"  background: {ev['text'][:160]!r}")
        elif t == "config_ack":
            print(f"  voice:      {ev.get('voice')} @ {ev.get('speed')}x")
        elif t == "timing":
            print("  timing:     " + "  ".join(f"{k}={v}" for k, v in ev.items() if k.endswith("_ms")))
    if first_end and first_audio_t:
        print(f"  wall-clock: last user audio byte sent -> first audio byte received = {(first_audio_t - first_end) * 1000:.0f} ms (includes the {args.vad_silence}ms silence window)")
    if args.barge_in:
        if interrupt_t:
            print(f"  barge-in:   interrupt received {(interrupt_t - barge_start) * 1000:.0f} ms after second utterance started")
        else:
            print("  barge-in:   NO interrupt received")
            return 1
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("utterances", nargs="+")
    p.add_argument("--server", default=SERVER)
    p.add_argument("--barge-in", action="store_true")
    p.add_argument("--barge-after", type=float, default=1.0, help="seconds into assistant speech to start talking")
    p.add_argument("--timeout", type=float, default=60)
    p.add_argument("--vad-silence", type=int, default=180)
    p.add_argument("--voice", default=None)
    p.add_argument("--speed", type=float, default=None)
    args = p.parse_args()
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
