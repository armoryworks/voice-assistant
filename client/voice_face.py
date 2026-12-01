#!/usr/bin/env python3
"""Animated face for the voice assistant (pygame). Same session core as the CLI.

Styles (--style, or press S to cycle): orb (audio-reactive glowing ring) is built in; every face
class found in the *.py files of ~/.config/voice-client/faces (or VOICE_FACES) is added to it.

Keys: M mute · Space hold = push-to-talk (--ptt) · S next style · T transcript overlay · D timings · F fullscreen · Q/Esc quit.
"""
import argparse
import asyncio
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import pygame
import sounddevice as sd

from voice_core import VoiceSession, add_common_args, format_timing, resolve_devices, session_options

EYE_BLUE = (70, 200, 255)
EYE_DIM = (90, 110, 125)
EYE_RED = (255, 90, 90)
FACES_DIR = "~/.config/voice-client/faces"


class OrbFace:
    """A glowing ring that breathes, widens when you talk, pulses when it talks, and spins while thinking."""

    name = "orb"

    def __init__(self):
        self.radius = 1.0
        self.glow = 0.6
        self.spin = 0.0
        self.color = EYE_BLUE
        self.t0 = time.time()

    def update(self, state: str, mic: float, out: float, muted: bool, dt: float, t: float) -> None:
        k = min(1.0, dt * 12)
        if state == "speaking":
            target_r, glow, col = 1.0 + 0.5 * min(1.0, out * 1.5), 0.7 + 0.8 * out, (90, 220, 255)
        elif state == "hearing":
            target_r, glow, col = 1.0 + 0.35 * min(1.0, mic), 0.9, (120, 255, 170)
        elif state == "thinking":
            target_r, glow, col = 0.85, 0.6 + 0.3 * math.sin(t * 6), (255, 210, 110)
            self.spin += dt * 4
        elif state == "connecting" or muted:
            target_r, glow, col = 0.8, 0.3, EYE_DIM
        else:
            target_r, glow, col = 1.0 + 0.04 * math.sin(t * 1.5), 0.55 + 0.15 * math.sin(t * 1.5), EYE_BLUE
        self.radius += (target_r - self.radius) * k
        self.glow += (glow - self.glow) * k
        self.color = tuple(int(a + (b - a) * k) for a, b in zip(self.color, col))
        self.spin += dt * 0.6

    def draw(self, surf: pygame.Surface, handoff: int, muted: bool) -> None:
        W, H = surf.get_size()
        surf.fill((0, 0, 0))
        s = min(W / 520, H / 640)
        cx, cy = W / 2, H * 0.47
        R = 110 * s * self.radius
        layer = pygame.Surface((W, H), pygame.SRCALPHA)
        pygame.draw.circle(layer, self.color, (cx, cy), R, max(2, int(14 * s)))
        for i in range(12):
            a = self.spin + i * math.pi / 6
            pygame.draw.circle(layer, self.color, (cx + math.cos(a) * R * 1.35, cy + math.sin(a) * R * 1.35), 4 * s)
        glow = pygame.transform.gaussian_blur(layer, max(2, int(24 * s)))
        glow.fill((255, 255, 255, int(200 * min(1.0, self.glow))), special_flags=pygame.BLEND_RGBA_MULT)
        surf.blit(glow, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
        surf.blit(glow, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
        surf.blit(layer, (0, 0))
        if handoff:
            for i in range(handoff):
                a = time.time() * 2 + i * 2.1
                pygame.draw.circle(surf, (255, 240, 120), (cx + math.cos(a) * R * 1.7, cy + math.sin(a) * R * 1.7), 6 * s)
        if muted:
            pygame.draw.circle(surf, EYE_RED, (W - 22 * s, 22 * s), 7 * s)


FACES = {"orb": OrbFace}
VOICES = {"orb": ("bf_emma", 1.0)}


def load_faces(folder: str) -> None:
    """Add the faces a folder provides. A face is any class in one of its *.py files with a name,
    update(state, mic, out, muted, dt, t) and draw(surface, handoff, muted); voice and speed on the
    class give it a TTS voice. voices.json there ({"style": ["voice id", speed]}) overrides voices."""
    folder = Path(folder).expanduser()
    for path in sorted(folder.glob("*.py")):
        spec = importlib.util.spec_from_file_location(f"voice_faces_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            print(f"face file {path.name} skipped: {e}", file=sys.stderr)
            continue
        for item in vars(module).values():
            if not (isinstance(item, type) and item.__module__ == module.__name__):
                continue
            if isinstance(getattr(item, "name", None), str) and callable(getattr(item, "update", None)) and callable(getattr(item, "draw", None)):
                FACES[item.name] = item
                if getattr(item, "voice", None):
                    VOICES[item.name] = (item.voice, float(getattr(item, "speed", 1.0)))
    voices = folder / "voices.json"
    if voices.is_file():
        try:
            VOICES.update({style: (voice, float(speed)) for style, (voice, speed) in json.loads(voices.read_text()).items()})
        except (ValueError, TypeError) as e:
            print(f"voices.json skipped: {e}", file=sys.stderr)


async def run(args) -> None:
    pygame.init()
    flags = pygame.RESIZABLE
    screen = pygame.display.set_mode((520, 640), flags)
    pygame.display.set_caption("Voice Assistant")
    font = pygame.font.SysFont("dejavusans", 16)
    small = pygame.font.SysFont("dejavusansmono", 13)
    clock = pygame.time.Clock()
    styles = list(FACES)
    style_i = styles.index(args.style)
    face = FACES[args.style]()
    session = VoiceSession(args.server, args.input_device, args.output_device, args.ptt, args.ptt_key, None, args.say, args.debug, **session_options(args))

    def apply_voice(style: str) -> None:
        if args.voice == "off":
            return
        if args.voice:
            session.set_voice(args.voice, args.speed)
        else:
            v, sp = VOICES.get(style, (None, None))
            session.set_voice(v, args.speed or sp)

    apply_voice(args.style)
    task = asyncio.create_task(session.run())
    show_text, show_timing, fullscreen = True, args.debug, False
    last = time.time()
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif ev.key == pygame.K_m:
                    session.set_muted(not session.muted)
                elif ev.key == pygame.K_s:
                    style_i = (style_i + 1) % len(styles)
                    face = FACES[styles[style_i]]()
                    apply_voice(styles[style_i])
                elif ev.key == pygame.K_t:
                    show_text = not show_text
                elif ev.key == pygame.K_d:
                    show_timing = not show_timing
                elif ev.key == pygame.K_f:
                    fullscreen = not fullscreen
                    screen = pygame.display.set_mode((0, 0) if fullscreen else (520, 640), (pygame.FULLSCREEN if fullscreen else pygame.RESIZABLE))
                elif ev.key == pygame.K_SPACE and args.ptt:
                    session.set_ptt(True)
            elif ev.type == pygame.KEYUP and ev.key == pygame.K_SPACE and args.ptt:
                session.set_ptt(False)
        now = time.time()
        dt, last = now - last, now
        face.update(session.state, session.mic_level, session.out_level, session.muted, dt, now)
        session.mic_level *= 0.9
        session.out_level *= 0.9
        face.draw(screen, session.handoff_pending, session.muted)
        W, H = screen.get_size()
        label = f"{face.name} · {session.state}" + ("  (muted)" if session.muted else "") + ("  PTT: hold space" if args.ptt else "")
        screen.blit(font.render(label, True, (120, 130, 140)), (12, 10))
        if show_text:
            y = H - 16
            for who, text in session.transcript[-4:][::-1]:
                col = {"you": (140, 230, 140), "assistant": (120, 210, 255), "claude": (220, 160, 255)}.get(who, (200, 180, 120))
                line = small.render(f"{who}: {text}"[: max(20, W // 7)], True, col)
                y -= 18
                screen.blit(line, (12, y))
        if show_timing and session.last_timing:
            screen.blit(small.render(format_timing(session.last_timing)[: max(20, W // 7)], True, (110, 110, 120)), (12, 30))
        pygame.display.flip()
        await asyncio.sleep(0)
        clock.tick(60)
    session.stop()
    try:
        await asyncio.wait_for(task, timeout=2)
    except (asyncio.TimeoutError, Exception):
        pass
    pygame.quit()


def main() -> None:
    load_faces(os.environ.get("VOICE_FACES") or FACES_DIR)
    wanted = os.environ.get("VOICE_FACE_STYLE") or "orb"
    if wanted not in FACES:
        print(f"no face called {wanted}; using orb", file=sys.stderr)
        wanted = "orb"
    p = argparse.ArgumentParser(description="Voice assistant animated face")
    add_common_args(p)
    p.add_argument("--style", choices=list(FACES), default=wanted, help="face style (S cycles at runtime)")
    p.add_argument("--voice", default=os.environ.get("VOICE_FACE_VOICE") or None, help="Kokoro voice id for every style, or 'off' for the server default. A voice that belongs to a style also selects that face unless --style is given")
    p.add_argument("--speed", type=float, default=None, help="TTS speed multiplier (default: per-style)")
    args = p.parse_args()
    if args.list_devices:
        print(sd.query_devices())
        return
    if args.voice and "--style" not in sys.argv and not os.environ.get("VOICE_FACE_STYLE"):
        for style, (voice, _) in VOICES.items():
            if voice == args.voice:
                args.style = style
    args.input_device, args.output_device = resolve_devices(args.input_device, args.output_device)
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
