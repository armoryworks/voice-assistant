#!/usr/bin/env python3
"""Voice assistant CLI: mic -> server WebSocket -> speaker, with barge-in."""
import argparse
import asyncio
import signal
import sys

import sounddevice as sd

from voice_core import VoiceSession, add_common_args, format_timing, resolve_devices, session_options


class PushToTalk:
    def __init__(self, key_name: str, on_change):
        from pynput import keyboard

        self.on_change = on_change
        self.down = False
        try:
            self.key = getattr(keyboard.Key, key_name)
        except AttributeError:
            self.key = keyboard.KeyCode.from_char(key_name)
        self.listener = keyboard.Listener(on_press=self._press, on_release=self._release)
        self.listener.start()

    def _press(self, key):
        if key == self.key and not self.down:
            self.down = True
            self.on_change(True)

    def _release(self, key):
        if key == self.key and self.down:
            self.down = False
            self.on_change(False)


async def run(args) -> None:
    def on_event(ev: dict) -> None:
        t = ev["type"]
        if t == "connected":
            print(f"connected to {ev['server']}  (out {ev['out_rate']} Hz, in={args.input_device or 'default'} out={args.output_device or 'default'}, {'push-to-talk: hold ' + args.ptt_key if args.ptt else 'open mic'})")
        elif t == "disconnected":
            print(f"connection problem: {ev['error']}; retrying in 3s", file=sys.stderr)
        elif t == "transcript":
            print(f"you: {ev['text']}")
        elif t == "assistant_text":
            print(f"assistant: {ev['text']}")
        elif t == "handoff":
            print(f"[handoff -> claude] {ev['question']}" + ("" if ev.get("accepted") else "  (no API key; not sent)"))
        elif t == "background_answer":
            print(f"[claude answered] {ev['text'][:200]}")
        elif t in ("awake", "asleep"):
            print(f"[{t}]")
        elif t == "task":
            print(f"[task] {ev.get('title')}: {ev.get('state')}")
        elif t == "cue":
            print(f"[cue] {ev['text']}")
        elif t == "error":
            print(ev["text"], file=sys.stderr)
        elif t == "interrupt" and args.debug:
            print("[barge-in] playback flushed")
        elif t == "timing" and args.debug:
            print("[timing] " + format_timing(ev))

    session = VoiceSession(args.server, args.input_device, args.output_device, args.ptt, args.ptt_key, on_event, args.say, args.debug, **session_options(args))
    if args.ptt:
        PushToTalk(args.ptt_key, session.set_ptt)
    loop = asyncio.get_running_loop()
    for s in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(s, session.stop)
    await session.run()


def main() -> None:
    p = argparse.ArgumentParser(description="Voice assistant client")
    add_common_args(p)
    args = p.parse_args()
    if args.list_devices:
        print(sd.query_devices())
        return
    args.input_device, args.output_device = resolve_devices(args.input_device, args.output_device)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
