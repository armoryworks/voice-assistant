# voice-assistant

Low-latency local voice assistant. A server on a machine with a GPU (called the GPU host below)
runs speech-to-text, a small local LLM and text-to-speech; a client on the
workstation captures the mic and plays the reply. The local model holds the live conversation
and hands anything heavy to Claude in the background, working the answer in when it arrives.

Everything binds to one address you choose (`BIND_ADDR` in `.env`, loopback by default). Nothing is
meant to be exposed publicly: there is no authentication.

## Layout

```
docker-compose.yml        kokoro (TTS) + orchestrator, both on the GPU
.env.example              copy to .env on the GPU host; holds the Anthropic key (never committed)
server/
  orchestrator/           FastAPI WebSocket service: Silero VAD, faster-whisper, Ollama, Kokoro, ask_claude
  mode.sh                 voice | batch | status  — flips the GPU between this stack and a larger batch model
  ollama/*.conf           systemd drop-ins mode.sh installs for each mode
client/
  voice_core.py           VoiceSession: mic -> server -> speaker, barge-in, levels, state (shared by all front ends)
  voice_client.py         plain CLI (what the systemd service runs)
  voice_tui.py            terminal UI (Textual): state, mic/speaker meters, transcript, timings, typed input
  voice_face.py           animated face (pygame); loads your own faces and voices from a folder
  install.sh              venv, PipeWire echo cancel, systemd user units, `voicectl`
  pipewire/               voice-ec.conf (echo-cancel nodes, run as their own PipeWire client while connected)
  systemd/                voice-client.service, voice-ec.service
tests/turn_test.py        mic-less end-to-end test: synthesizes an utterance, streams it, prints timings
```

## How a turn works

1. Client streams 16 kHz mono int16 PCM over the WebSocket, 20 ms per frame.
2. Silero VAD (CPU, in the orchestrator) tracks speech. When the first silent frame lands
   after speech, STT starts **speculatively** on the audio so far while the silence window
   (`VAD_SILENCE_MS`, default 220 ms) is still running. If speech resumes, the guess is dropped.
3. At end of turn the transcript goes to Ollama (`qwen3:8b`, thinking off, `ask_claude` tool
   attached). Tokens stream out and are cut into sentences; the first sentence may be cut at a
   clause boundary so audio starts sooner.
4. Each sentence streams through Kokoro as 24 kHz PCM straight to the client.
5. If the VAD hears speech while the assistant is talking (barge-in), the server cancels the
   LLM and TTS tasks and sends `{"type":"interrupt"}`; the client drops its playback buffer.
6. `ask_claude(question, context)` returns immediately; the local model says it has handed off.
   The Anthropic call runs in the background and its answer is appended to the shared transcript
   as a `[Background answer arrived]` message. Once the assistant is idle it speaks it, even if
   the topic moved on.

Wire protocol (client ⇄ server): binary frames are audio (in: 16 kHz PCM, out: 24 kHz PCM).
JSON text frames: `hello`, `transcript`, `user_speech_start`, `user_speech_end`, `speaking_started`,
`speaking_ended`, `interrupt`, `assistant_text`, `handoff`, `background_answer`, `timing`,
`config_ack`, `script_ack`, `note_ack`, `wake_ack`, `awake {command}`, `asleep {reason}`, `ignored`,
`chosen {id}`, `ping`/`pong`; client → server: `ptt {state: down|up}`, `text {text}` (typed input),
`config {voice, speed}` (per-session TTS voice), `script {system, tools, silence_ms, history_turns}`
(per-session system prompt, tool use, end-of-turn pause and history length) and `note {text, respond}`
(a `[Director note]` added to the conversation; with `respond` the assistant speaks to it once idle),
`wake {words, idle_s, awake, sleep_words}` (wake word on; no words turns it off) and
`choose {options: [{id, title}], turns}` (the next few things said are checked against the options
first; a match comes back as `chosen` instead of going to the model).

## Server setup (GPU host)

Prerequisites: NVIDIA driver, Docker CE, NVIDIA container toolkit,
Ollama as a host systemd service on `0.0.0.0:11434`, `ollama pull qwen3:8b`.

```bash
rsync -a --exclude .git --exclude .env ./ user@gpu-host:~/voice-assistant/
ssh user@gpu-host
cd ~/voice-assistant
cp .env.example .env           # then set BIND_ADDR, OLLAMA_URL and ANTHROPIC_API_KEY
./server/mode.sh voice          # Ollama -> voice config, loads qwen3:8b, docker compose up -d
./server/mode.sh status
docker compose logs -f orchestrator
```

The orchestrator downloads the Whisper model (`small.en` by default) into the `whisper-models` volume on first start
and warms STT, TTS and the LLM before it accepts connections. `GET http://gpu-host:8765/health`
returns `{"ok": true}` when ready.

### The GPU is shared: voice mode vs batch mode

The card this was built on (an RTX 2000 Ada) has 16 GB. Other work on the same box uses
`qwen2.5:14b-instruct`, which alone takes about 14.5 GB, so the two cannot be loaded together.

| | `mode.sh voice` | `mode.sh batch` |
|---|---|---|
| Ollama model kept warm | `LLM_MODEL` from `.env` (qwen3:8b) | `BATCH_MODEL` (qwen2.5:14b-instruct) |
| `OLLAMA_NUM_PARALLEL` | 2 | 4 |
| kokoro + orchestrator | running | stopped |

Switching takes about 30 s (Ollama restart plus model load). `mode.sh status` shows what is
loaded. `OLLAMA_MAX_LOADED_MODELS=1` stays set in both modes, so **a batch request arriving in
voice mode evicts the voice model** and the next spoken turn pays a 15 to 20 s reload. The durable
fix is pointing the other callers at `qwen3:8b` too, so everything shares one loaded model.

## Client setup (workstation)

```bash
cd client && ./install.sh
voicectl start          # systemd user service (open mic, echo-cancelled, no UI)
voicectl run            # plain CLI in the foreground with per-turn timings; stops the service first
voicectl tui            # terminal UI
voicectl face           # animated face window
voicectl stop | restart | status | logs
```

Only one front end should run at a time: they all open the same mic and speaker. `tui`, `face` and
`run` stop the service first; `voicectl start` brings the headless service back.

### Terminal UI (`voicectl tui`)

State line (listening / hearing you / thinking / speaking), mic and speaker level meters,
scrolling transcript (you, bot, → claude handoffs, claude answers), the last turn's timings, and
an input box: type a line and press Enter to send it as if spoken. Keys: **F2** mute, **F3**
push-to-talk toggle (with `--ptt`), **F5** clear, **Ctrl+Q** quit. Works over SSH.

### Face (`voicectl face [--style <name>]`)

A window with an animated face driven by the session state plus the mic and speaker levels measured
on the client. One style is built in, `orb`, a glowing ring:

| state | orb |
|---|---|
| listening | slow breathing |
| hearing you | ring grows green with mic level |
| thinking | amber, satellites spin |
| speaking | ring pulses with level |
| handoff pending | orbiting dot outside the ring |
| muted / disconnected | grey ring, red dot |

**Your own faces and voices.** Every `*.py` file in `~/.config/voice-client/faces` (or the folder
named by `VOICE_FACES`) is loaded at start, and each class in it that has these three things becomes
a style:

```python
import pygame

class Square:
    name = "square"            # the --style name
    voice = "am_adam"          # optional: Kokoro voice id used while this face is up
    speed = 1.0                # optional: speaking rate for that voice

    def __init__(self):
        self.size = 0.5

    def update(self, state, mic, out, muted, dt, t):
        # state: connecting | listening | hearing | thinking | speaking; mic and out are 0..1 levels
        self.size += ((0.5 + out if state == "speaking" else 0.5) - self.size) * min(1.0, dt * 12)

    def draw(self, surface, handoff, muted):
        # handoff: how many questions are with the background model
        width, height = surface.get_size()
        surface.fill((0, 0, 0))
        side = min(width, height) * self.size
        pygame.draw.rect(surface, (90, 220, 255), pygame.Rect((width - side) / 2, (height - side) / 2, side, side))
```

A `voices.json` in the same folder, `{"orb": ["af_heart", 1.0]}`, gives any style, built in or not,
a different voice. The files are ordinary Python run with your own permissions, so only put files
there that you trust. `--style` (or `VOICE_FACE_STYLE`) picks the start style and **S** cycles
through all of them. Each style's voice is sent to the server as a per-session `config` message when
the face starts and on every switch. `--voice <id>` forces one voice for every style (and, when the
id belongs to a style, selects that face too), `--voice off` keeps the server default, `--speed`
overrides the rate. The server pre-loads the voices in `TTS_WARM_VOICES` at startup so a switch to
one of those never pays Kokoro's first-use cost.

Keys: **M** mute, **Space** hold to talk (with `--ptt`), **S** next style, **T** transcript overlay,
**D** timings, **F** fullscreen, **Q**/Esc quit. pygame at 60 fps; no system packages needed.

`install.sh` creates a venv in `~/.local/share/voice-client` (uses `uv` if present, else
`python3 -m venv`; `pynput` is installed without its `evdev` build dependency and uses the X11
backend), installs `voice-ec.conf` into `~/.config/pipewire/` (kept if one is already there, so
local edits such as a pinned `target.object` survive), appends a `voice_ec` PCM to `~/.asoundrc`,
installs the `voice-client` and `voice-ec` user units and `~/.local/bin/voicectl`. Service arguments live in `~/.config/voice-client/env` (`VOICE_ARGS`).

Client flags: `--ptt` (push-to-talk, hold `--ptt-key`, default `scroll_lock`; any pynput key name
such as `f9`, `ctrl_r`, `pause`), `--debug` (print timings), `--input-device` / `--output-device`
(sounddevice index or name; `--list-devices` shows them; default is the `voice_ec` device when it
exists), `--server ws://host:8765/ws` (or `VOICE_SERVER` in `~/.config/voice-client/env`; default
`ws://localhost:8765/ws`), `--say "text"` (on connect, have the assistant answer that
text through the speakers: an echo-cancel check that needs no microphone input),
`--half-duplex` (or `VOICE_HALF_DUPLEX=1`; close the microphone while the assistant is speaking,
for loud speakers that echo cancelling cannot fully remove: it can no longer hear itself, and
it can no longer be interrupted by voice).

### Wake word (`--wake`, `VOICE_WAKE`)

`--wake sancho` (or `VOICE_WAKE=sancho` in `~/.config/voice-client/env`; several words or phrases
separated by commas) keeps the assistant silent until it hears the word. The server still
transcribes what the microphone picks up, because the match is made on Whisper's text
(`server/orchestrator/wake.py`, a loose match so "Sancho's" or "Sanchez" count), but nothing said
while asleep reaches the model, the client or any file. "Sancho, what time is it" wakes it and
answers in one go. It goes back to sleep after 45 seconds of silence (ten minutes inside a task) or
when told "go to sleep", "that's all for now" or "goodbye". A rising chime marks waking and a
falling one sleeping. Typed input always goes through.

### Inbox (`--inbox`, `VOICE_INBOX`, `voicectl inbox`)

A folder of pending tasks, by default `~/.local/share/voice-client/inbox`, one JSON file each:

```json
{"title": "Interview for the site", "about": "about forty five minutes, can stop and resume",
 "folder": "/path/to/task/folder", "status": "pending"}
```

`folder` is a scripted-session folder as described below. When the wake word is heard and tasks are
pending, the assistant says how many there are, names them and asks which to work on. The answer
("the first one", "the interview", "yes" when there is only one) is matched by the server, not the
model; a question about an item or "not now" is left to the model. The chosen task's script takes
over with a clean history, its transcript and audio are saved in its folder, and whoever is doing
the work behind it (an agent tailing `transcript.jsonl`) steers through `cues.txt`. Going to sleep
pauses the task: the file's status returns to `pending` and the next sitting resumes from
`brief.md` plus the last question and answer. Set `"status": "done"` to retire an item.
`events.jsonl` in the inbox records each start and pause.

### Scripted sessions (`voicectl interview <folder>`)

Runs the terminal UI with the assistant following a script, for example an interview. Everything
lives in one folder:

| file | who writes it | what it is |
|---|---|---|
| `script.md` | you | the system prompt for this session; `ask_claude` is off |
| `brief.md` | you (optional) | sent as a director note on every connect: what is covered, where to resume |
| `cues.txt` | anyone, while it runs | each new line becomes a director note for the next turn; a line starting with `!` is spoken to as soon as the assistant is idle |
| `transcript.jsonl` | client | one line per event: `you`, `assistant` (with `interrupted`), `cue`, `session` |
| `audio/*.wav` | client | the microphone as sent to the server, one file per connection |

`voicectl interview <folder>` starts one directly, without the inbox. The assistant speaks first.
A pause of `--silence-ms` (default 1600) ends your turn, so there is room to think; `--ptt` works too. Answers longer than 28 seconds are transcribed with timestamps so
nothing is lost at Whisper's 30 second window. A reconnect starts a new server session, so the
assistant only knows what `brief.md` and later cues tell it.

### Echo cancellation

`voice-ec.service` runs `pipewire -c voice-ec.conf`, a separate PipeWire client that creates two
virtual nodes backed by the default mic and speakers: **Voice Echo Cancel Source** and
**Voice Echo Cancel Sink**. The client starts that service once its WebSocket is up and stops it
on disconnect, so the nodes only exist during a session. That matters because the AEC links the
mic and the speakers into one PipeWire clock group: a USB mic that comes and goes (for example one
behind a KVM switch) would otherwise re-clock the speakers every time it moved, pausing whatever
else was playing. WebRTC AEC subtracts whatever was
played through the sink from what the source hears. The client opens the `voice_ec` ALSA PCM
(from `~/.asoundrc`), whose `playback_node` / `capture_node` target those two nodes, so the
assistant's own voice is removed before it reaches the VAD. `PULSE_SINK`/`PULSE_SOURCE` do not
work here: on this box ALSA's default device is PipeWire's own plugin, which ignores them.
Only audio played through the EC sink is cancelled; music from another app playing through the
speakers directly is not, so route that through "Voice Echo Cancel Sink" too (pavucontrol) or pause it.

Verified with `voicectl run --say "..."`: the assistant's four-sentence reply through the desk
speakers produced no transcript of itself.

**Headset fallback.** With a headset there is no acoustic path from speaker to mic, so AEC is
unnecessary. Either make the headset the default sink and source (the EC nodes follow the
defaults, so nothing else changes) or pick it explicitly:
`VOICE_ARGS=--server ws://gpu-host:8765/ws --input-device "<headset mic>" --output-device "<headset>"`
(names from `voicectl run --list-devices`). Leaving AEC on with a headset is harmless. If `install.sh` warns that `voice_ec_source` was not created,
check `journalctl --user -u voice-ec` and that `libspa-aec-webrtc.so` exists under
`/usr/lib/x86_64-linux-gnu/spa-0.2/aec/`.

## Testing without a microphone

```bash
cd tests && uv venv .venv && uv pip install --python .venv/bin/python httpx numpy websockets
export VOICE_SERVER=ws://gpu-host:8765/ws KOKORO_URL=http://gpu-host:8880
.venv/bin/python turn_test.py "What is the capital of France?"
.venv/bin/python turn_test.py --barge-in "Tell me a long story about a lighthouse." "Stop. What time is it?"
```

The harness synthesizes the utterance with Kokoro (a different voice), resamples to 16 kHz,
streams it at real-time pace, then prints the transcript, the reply, the server's per-stage
timing and the wall-clock from last audio byte sent to first audio byte received.

## Timing

Every turn the orchestrator logs and sends a `timing` message:

| field | meaning |
|---|---|
| `eot_detect_ms` | last speech frame → end-of-turn decision (≈ `VAD_SILENCE_MS`) |
| `stt_ms` / `stt_overlap_ms` | STT duration / how much of it overlapped the silence window |
| `llm_first_token_ms`, `llm_total_ms` | Ollama time to first token / to done |
| `tts_first_audio_ms` | first sentence sent to Kokoro → first PCM bytes back |
| `speech_end_to_first_audio_ms` | **the headline number**: you stopped talking → first audio sent |
| `eot_to_first_audio_ms` | same, minus the silence window |

`voicectl run` prints them after each turn along with the WebSocket round-trip (`net_rtt`) and
how long after `speaking_started` the first sample hit the DAC.

## Swapping models

All in `.env` on the GPU host, then `docker compose up -d` (orchestrator restarts, kokoro does not):

- **LLM**: `LLM_MODEL=llama3.1:8b` (or any Ollama model with the `tools` capability; run
  `ollama pull` first). `qwen3:4b` roughly doubles tokens per second (qwen3:8b runs about 33 tok/s
  on this GPU) at a quality cost. `LLM_NUM_CTX` sizes the KV cache; 8192 × `OLLAMA_NUM_PARALLEL=2` fits.
- **STT**: `WHISPER_MODEL=small.en` (default; about 160 ms for a 3 s utterance, so it finishes
  inside the silence window) or `large-v3-turbo` for accuracy on names and technical terms
  (about 250 ms, adds roughly 100 ms per turn). `distil-large-v3` measured no faster than turbo
  here. `WHISPER_COMPUTE=int8_float16|float16|int8`.
- **TTS voice**: `TTS_VOICE=af_heart` (default), `af_bella`, `am_adam`, `bm_george`, …
  `curl http://gpu-host:8880/v1/audio/voices` lists them. `TTS_SPEED` scales rate.
- **TTS engine**: Kokoro is talked to through the OpenAI `/v1/audio/speech` shape with
  `response_format=pcm`, so any server exposing that (e.g. a Piper wrapper) can replace it by
  changing `TTS_URL` and the `kokoro` service in `docker-compose.yml`; `tts_sample_rate` in
  `config.py` must match the engine's output rate.
- **Claude**: `CLAUDE_MODEL` (default `claude-opus-5-5`), `CLAUDE_EFFORT` (`low`…`max`),
  `CLAUDE_MAX_TOKENS`. `ask_claude` is disabled with a spoken notice if `ANTHROPIC_API_KEY` is empty.
- **End-of-turn feel**: `VAD_SILENCE_MS` trades latency against being cut off mid-pause;
  `VAD_THRESHOLD` (0–1) trades sensitivity against false starts; `BARGE_IN_MIN_SPEECH_MS` is how
  much speech it takes to interrupt the assistant.

## Stop / start

Server: `./server/mode.sh batch` (gives the GPU back) or `docker compose stop` / `up -d`.
Client: `voicectl stop` / `voicectl start`.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
