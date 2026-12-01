import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx

log = logging.getLogger("llm")

SYSTEM_PROMPT = """You are a voice assistant talking out loud with one person. Rules:
- Reply in short spoken sentences, one to three at most. Plain words only: no markdown, no bullet points, no code, no emoji, no lists.
- Never guess at anything that needs research, current facts, math beyond mental arithmetic, code, or long reasoning. Instead call the ask_claude tool, then tell the person in one short sentence that you have handed it off and will come back with the answer. Keep the conversation going meanwhile.
- When a message starting with [Background answer arrived] appears, work its content into the conversation naturally in spoken form, even if the topic has moved on. Start by saying what it is about.
- Spell out numbers and units as you would say them aloud.
- If the transcript looks garbled or empty, ask the person to repeat.
- Each user message starts with the current local date and time in brackets; use it if asked the time or date, and never read it aloud otherwise.
"""

ASK_CLAUDE_TOOL = {
    "type": "function",
    "function": {
        "name": "ask_claude",
        "description": "Hand a question that needs research, code, math, or careful reasoning to a much stronger model working in the background. Returns immediately; the answer arrives later as a background message.",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "The full question to answer, self-contained."},
                "context": {"type": "string", "description": "Anything from the conversation the stronger model needs to know."},
            },
            "required": ["question"],
        },
    },
}


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class LlmEvent:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    done: bool = False


class LocalLlm:
    def __init__(self, base_url: str, model: str, num_ctx: int, max_history_turns: int):
        self.base_url = base_url
        self.model = model
        self.num_ctx = num_ctx
        self.max_history_turns = max_history_turns
        self.client = httpx.AsyncClient(base_url=base_url, timeout=httpx.Timeout(60.0, connect=5.0))
        self.history: list[dict] = []
        self.system_prompt = SYSTEM_PROMPT

    def add_user(self, text: str) -> None:
        self.history.append({"role": "user", "content": text})
        self._trim()

    def add_assistant(self, text: str, tool_calls: list[dict] | None = None) -> None:
        msg: dict = {"role": "assistant", "content": text}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        self.history.append(msg)
        self._trim()

    def add_tool_result(self, name: str, content: str) -> None:
        self.history.append({"role": "tool", "tool_name": name, "content": content})

    def add_background(self, text: str) -> None:
        self.history.append({"role": "user", "content": f"[Background answer arrived] {text}"})
        self._trim()

    def add_note(self, text: str) -> None:
        self.history.append({"role": "user", "content": f"[Director note] {text}"})
        self._trim()

    def reset(self, max_history_turns: int) -> None:
        self.system_prompt = SYSTEM_PROMPT
        self.max_history_turns = max_history_turns

    def _trim(self) -> None:
        limit = self.max_history_turns * 2
        if len(self.history) > limit:
            self.history = self.history[-limit:]

    async def warm_up(self) -> None:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Say hello in three words."}],
            "tools": [ASK_CLAUDE_TOOL],
            "stream": False,
            "think": False,
            "keep_alive": "24h",
            "options": {"num_ctx": self.num_ctx, "num_predict": 12},
        }
        r = await self.client.post("/api/chat", json=body)
        r.raise_for_status()
        log.info("llm warm: %s", self.model)

    async def stream(self, tools: bool = True) -> AsyncIterator[LlmEvent]:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": self.system_prompt}, *self.history],
            "stream": True,
            "think": False,
            "keep_alive": "24h",
            "options": {"num_ctx": self.num_ctx, "temperature": 0.6, "num_predict": 200},
        }
        if tools:
            body["tools"] = [ASK_CLAUDE_TOOL]
        async with self.client.stream("POST", "/api/chat", json=body) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                msg = data.get("message", {})
                calls = [
                    ToolCall(tc["function"]["name"], tc["function"].get("arguments") or {})
                    for tc in msg.get("tool_calls", [])
                ]
                yield LlmEvent(text=msg.get("content", ""), tool_calls=calls, done=bool(data.get("done")))
                if data.get("done"):
                    return
