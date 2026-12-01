#!/usr/bin/env bash
# Install the client on this workstation: venv, PipeWire echo cancel, systemd user service, voicectl.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP="$HOME/.local/share/voice-client"
mkdir -p "$APP" "$HOME/.config/voice-client" "$HOME/.config/pipewire/pipewire.conf.d" "$HOME/.config/systemd/user" "$HOME/.local/bin"

cp "$HERE/voice_core.py" "$HERE/voice_client.py" "$HERE/voice_tui.py" "$HERE/voice_face.py" "$HERE/requirements.txt" "$APP/" 2>/dev/null || cp "$HERE/voice_core.py" "$HERE/voice_client.py" "$HERE/voice_tui.py" "$HERE/requirements.txt" "$APP/"
PYNPUT="pynput==1.8.1"
if command -v uv >/dev/null || [ -x "$HOME/.local/bin/uv" ]; then
  UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
  [ -d "$APP/.venv" ] || "$UV" venv -q "$APP/.venv"
  "$UV" pip install -q --python "$APP/.venv/bin/python" -r "$APP/requirements.txt"
  "$UV" pip install -q --python "$APP/.venv/bin/python" --no-deps "$PYNPUT"
elif python3 -c "import venv, ensurepip" 2>/dev/null; then
  [ -d "$APP/.venv" ] || python3 -m venv "$APP/.venv"
  "$APP/.venv/bin/pip" install -q -r "$APP/requirements.txt"
  "$APP/.venv/bin/pip" install -q --no-deps "$PYNPUT"
else
  echo "need either uv (curl -LsSf https://astral.sh/uv/install.sh | sh) or python3-venv (sudo apt install python3-venv)" >&2; exit 1
fi

if [ -f "$HOME/.config/pipewire/pipewire.conf.d/99-voice-echo-cancel.conf" ]; then
  rm "$HOME/.config/pipewire/pipewire.conf.d/99-voice-echo-cancel.conf"
  systemctl --user restart pipewire pipewire-pulse wireplumber
  sleep 2
fi
[ -f "$HOME/.config/pipewire/voice-ec.conf" ] || cp "$HERE/pipewire/voice-ec.conf" "$HOME/.config/pipewire/"
cp "$HERE/systemd/voice-ec.service" "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
systemctl --user start voice-ec; sleep 1
pactl list short sources | grep -q voice_ec_source && echo "echo-cancel source up" || echo "WARNING: voice_ec_source not found; see README headset fallback" >&2
systemctl --user stop voice-ec
grep -q "pcm.voice_ec" "$HOME/.asoundrc" 2>/dev/null || cat "$HERE/alsa-voice-ec.conf" >> "$HOME/.asoundrc"

[ -f "$HOME/.config/voice-client/env" ] || cat > "$HOME/.config/voice-client/env" <<'ENV'
# Arguments for the voice client service. Add --ptt for push-to-talk, --debug for timings.
VOICE_ARGS=--server ws://localhost:8765/ws
ENV
cp "$HERE/systemd/voice-client.service" "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
cp "$HERE/voicectl" "$HOME/.local/bin/voicectl"
echo "installed. start with: voicectl start   (foreground with timings: voicectl run)"
