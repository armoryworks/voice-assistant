#!/usr/bin/env python3
"""Terminal UI for the voice assistant (Textual). Same session core as the CLI.

Keys: F2 mute/unmute mic · F3 push-to-talk toggle (--ptt) · F5 clear · Ctrl+Q quit.
Type a line and press Enter to send it as text.
"""
import argparse
import asyncio
import time

import sounddevice as sd
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Header, Input, ProgressBar, RichLog, Static

from voice_core import VoiceSession, add_common_args, format_timing, resolve_devices, session_options

STATE_STYLE = {
    "connecting": ("○ connecting", "grey58"),
    "listening": ("● listening", "green"),
    "hearing": ("◉ hearing you", "bright_green"),
    "thinking": ("◌ thinking", "yellow"),
    "speaking": ("▶ speaking", "cyan"),
}


class VoiceTui(App):
    CSS = """
    Screen { layout: vertical; }
    #top { height: 3; padding: 0 1; }
    #state { width: 1fr; content-align: left middle; }
    #flags { width: auto; content-align: right middle; color: $text-muted; }
    #meters { height: 3; padding: 0 1; }
    .meter-label { width: 9; content-align: left middle; color: $text-muted; }
    ProgressBar { width: 1fr; padding: 0 1 0 0; }
    #log { height: 1fr; border: round $primary; padding: 0 1; }
    #timing { height: 1; padding: 0 1; color: $text-muted; }
    #handoff { height: 1; padding: 0 1; color: $warning; }
    Input { dock: bottom; }
    """
    BINDINGS = [
        Binding("f2", "toggle_mute", "Mute", priority=True),
        Binding("f3", "toggle_ptt", "PTT", priority=True),
        Binding("f5", "clear_log", "Clear", priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True),
    ]

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.session = VoiceSession(args.server, args.input_device, args.output_device, args.ptt, args.ptt_key, self._on_event, args.say, args.debug, **session_options(args))
        self._pending: list[dict] = []
        self._ptt_on = False
        self._session_task: asyncio.Task | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="top"):
            yield Static("", id="state")
            yield Static("", id="flags")
        with Vertical(id="meters"):
            with Horizontal():
                yield Static("mic", classes="meter-label")
                yield ProgressBar(total=100, show_eta=False, show_percentage=False, id="mic")
            with Horizontal():
                yield Static("speaker", classes="meter-label")
                yield ProgressBar(total=100, show_eta=False, show_percentage=False, id="spk")
        yield RichLog(id="log", wrap=True, markup=False, highlight=False)
        yield Static("", id="handoff")
        yield Static("", id="timing")
        yield Footer()
        yield Input(placeholder="type a message and press Enter (or just talk)")

    def on_mount(self) -> None:
        self.title = "Voice Assistant"
        self.sub_title = self.args.server
        self._session_task = asyncio.create_task(self.session.run())
        self.set_interval(1 / 20, self._tick)
        self._render_state()

    def _on_event(self, ev: dict) -> None:
        self._pending.append(ev)

    def _tick(self) -> None:
        s = self.session
        self.query_one("#mic", ProgressBar).update(progress=min(100, s.mic_level * 100))
        self.query_one("#spk", ProgressBar).update(progress=min(100, s.out_level * 100))
        s.out_level *= 0.9
        s.mic_level *= 0.9
        if not self._pending:
            return
        events, self._pending = self._pending, []
        log = self.query_one("#log", RichLog)
        for ev in events:
            t = ev["type"]
            if t == "state" or t == "mute":
                self._render_state()
            elif t == "connected":
                log.write(Text(f"connected to {ev['server']}", style="grey58"))
                self._render_state()
            elif t == "disconnected":
                log.write(Text(f"disconnected: {ev['error']} (retrying)", style="red"))
                self._render_state()
            elif t == "transcript":
                log.write(Text.assemble(("you  ", "bold green"), ev.get("text", "")))
            elif t == "assistant_text":
                log.write(Text.assemble(("bot  ", "bold cyan"), ev.get("text", "")))
            elif t == "handoff":
                log.write(Text.assemble(("→ claude  ", "bold yellow"), ev.get("question", ""), ("" if ev.get("accepted") else "  (no API key; not sent)", "red")))
                self._render_state()
            elif t == "background_answer":
                log.write(Text.assemble(("claude  ", "bold magenta"), ev.get("text", "")))
                self._render_state()
            elif t == "interrupt":
                log.write(Text("— interrupted —", style="grey58"))
            elif t in ("awake", "asleep"):
                log.write(Text(f"— {t} —", style="grey58"))
            elif t == "task":
                log.write(Text(f"— {ev.get('title')}: {ev.get('state')} —", style="bold yellow"))
            elif t == "cue":
                log.write(Text.assemble(("cue  ", "bold yellow"), ev.get("text", ""), ("  (now)" if ev.get("respond") else "", "grey58")))
            elif t == "error":
                log.write(Text(ev.get("text", ""), style="red"))
            elif t == "timing":
                self.query_one("#timing", Static).update(format_timing(ev))

    def _render_state(self) -> None:
        s = self.session
        label, color = STATE_STYLE.get(s.state, (s.state, "white"))
        self.query_one("#state", Static).update(Text(label, style=f"bold {color}"))
        flags = []
        if s.muted:
            flags.append("MUTED")
        if self.args.ptt:
            flags.append(f"PTT {'ON' if self._ptt_on else 'off'} (F3, key {self.args.ptt_key})")
        else:
            flags.append("open mic")
        if s.net_rtt_ms is not None:
            flags.append(f"rtt {s.net_rtt_ms:.0f} ms")
        self.query_one("#flags", Static).update("  ".join(flags))
        h = self.query_one("#handoff", Static)
        h.update(f"⏳ {s.handoff_pending} question(s) with Claude in the background" if s.handoff_pending else "")

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if text:
            await self.session.send_text(text)
            self.query_one("#log", RichLog).write(Text.assemble(("you  ", "bold green"), text, ("  (typed)", "grey58")))

    def action_toggle_mute(self) -> None:
        self.session.set_muted(not self.session.muted)

    def action_toggle_ptt(self) -> None:
        if not self.args.ptt:
            return
        self._ptt_on = not self._ptt_on
        self.session.set_ptt(self._ptt_on)
        self._render_state()

    def action_clear_log(self) -> None:
        self.query_one("#log", RichLog).clear()

    async def action_quit(self) -> None:
        self.session.stop()
        if self._session_task:
            try:
                await asyncio.wait_for(self._session_task, timeout=2)
            except (asyncio.TimeoutError, Exception):
                pass
        self.exit()


def main() -> None:
    p = argparse.ArgumentParser(description="Voice assistant terminal UI")
    add_common_args(p)
    args = p.parse_args()
    if args.list_devices:
        print(sd.query_devices())
        return
    args.input_device, args.output_device = resolve_devices(args.input_device, args.output_device)
    VoiceTui(args).run()


if __name__ == "__main__":
    main()
