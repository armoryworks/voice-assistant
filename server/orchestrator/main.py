import logging

import uvicorn
from fastapi import FastAPI, WebSocket

from .config import settings
from .llm import LocalLlm
from .session import Services, Session
from .stt import SpeechToText
from .tts import TextToSpeech

logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("main")

app = FastAPI()
services: Services | None = None


@app.on_event("startup")
async def startup() -> None:
    global services
    stt = SpeechToText(settings.whisper_model, settings.whisper_compute, settings.whisper_language, settings.whisper_download_root)
    tts = TextToSpeech(settings.tts_url, settings.tts_voice, settings.tts_speed)
    await tts.warm_up(settings.tts_warm_voices)
    llm = LocalLlm(settings.ollama_url, settings.llm_model, settings.llm_num_ctx, settings.max_history_turns)
    await llm.warm_up()
    await llm.client.aclose()
    services = Services(stt=stt, tts=tts, vad_model_path=settings.vad_model_path)
    log.info("ready on %s:%s", settings.bind_host, settings.bind_port)


@app.get("/health")
async def health() -> dict:
    return {"ok": services is not None, "llm": settings.llm_model, "stt": settings.whisper_model, "tts": settings.tts_voice}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    assert services is not None
    session = Session(ws, services)
    try:
        await session.run()
    except Exception:
        log.exception("session ended with error")


if __name__ == "__main__":
    uvicorn.run("orchestrator.main:app", host=settings.bind_host, port=settings.bind_port, log_level=settings.log_level.lower(), ws_max_size=16 * 1024 * 1024)
