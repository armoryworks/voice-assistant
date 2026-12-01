import os
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str = _env("ANTHROPIC_API_KEY", "")
    claude_model: str = _env("CLAUDE_MODEL", "claude-opus-5-5")
    claude_max_tokens: int = int(_env("CLAUDE_MAX_TOKENS", "1500"))
    claude_effort: str = _env("CLAUDE_EFFORT", "medium")

    ollama_url: str = _env("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    llm_model: str = _env("LLM_MODEL", "qwen3:8b")
    llm_num_ctx: int = int(_env("LLM_NUM_CTX", "8192"))

    whisper_model: str = _env("WHISPER_MODEL", "small.en")
    whisper_compute: str = _env("WHISPER_COMPUTE", "int8_float16")
    whisper_language: str = _env("WHISPER_LANGUAGE", "en")
    whisper_download_root: str = _env("WHISPER_DOWNLOAD_ROOT", "/app/models/whisper")

    tts_url: str = _env("TTS_URL", "http://kokoro:8880").rstrip("/")
    tts_voice: str = _env("TTS_VOICE", "af_heart")
    tts_speed: float = float(_env("TTS_SPEED", "1.05"))
    tts_warm_voices: tuple[str, ...] = tuple(v.strip() for v in _env("TTS_WARM_VOICES", "af_sky,am_puck,bf_emma").split(",") if v.strip())
    tts_sample_rate: int = 24000

    vad_model_path: str = _env("VAD_MODEL_PATH", "/app/models/silero_vad.onnx")
    vad_threshold: float = float(_env("VAD_THRESHOLD", "0.5"))
    vad_silence_ms: int = int(_env("VAD_SILENCE_MS", "180"))
    vad_min_speech_ms: int = int(_env("VAD_MIN_SPEECH_MS", "120"))
    barge_in_min_speech_ms: int = int(_env("BARGE_IN_MIN_SPEECH_MS", "200"))

    bind_host: str = _env("BIND_HOST", "0.0.0.0")
    bind_port: int = int(_env("BIND_PORT", "8765"))
    log_level: str = _env("LOG_LEVEL", "INFO")

    input_sample_rate: int = 16000
    max_history_turns: int = 40


settings = Settings()
