import asyncio
import logging

from anthropic import AsyncAnthropic

log = logging.getLogger("claude")

SYSTEM = """You are the background reasoning model behind a spoken voice assistant. A small local model
holds the live conversation and has handed you a question it could not answer well. Answer it
thoroughly but write the answer so it can be read aloud: plain prose, no markdown, no headings,
no bullet points, no code fences. If code is genuinely required, describe what it does in words
and keep any literal code to a few short lines. Aim for under 150 words unless the question truly
needs more."""


class ClaudeBackground:
    def __init__(self, api_key: str, model: str, max_tokens: int, effort: str = "medium"):
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.client = AsyncAnthropic(api_key=api_key) if api_key else None
        self.tasks: set[asyncio.Task] = set()

    @property
    def configured(self) -> bool:
        return self.client is not None

    def ask(self, question: str, context: str, history: list[dict], out: asyncio.Queue) -> bool:
        if self.client is None:
            log.warning("ask_claude called but ANTHROPIC_API_KEY is not set")
            return False
        transcript = "\n".join(
            f"{m['role']}: {m.get('content', '')}" for m in history[-12:] if m.get("role") in ("user", "assistant") and m.get("content")
        )
        task = asyncio.create_task(self._run(question, context, transcript, out))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return True

    async def _run(self, question: str, context: str, transcript: str, out: asyncio.Queue) -> None:
        assert self.client is not None
        user = f"Question: {question}"
        if context:
            user += f"\n\nContext from the local model: {context}"
        if transcript:
            user += f"\n\nRecent conversation transcript:\n{transcript}"
        log.info("claude request: %s", question[:80])
        try:
            async with self.client.beta.messages.stream(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM,
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=[{"role": "user", "content": user}],
            ) as stream:
                msg = await stream.get_final_message()
            if msg.stop_reason == "refusal":
                answer = "The background model declined to answer that question."
            else:
                answer = "".join(b.text for b in msg.content if b.type == "text").strip()
            log.info("claude answered in %d chars (stop=%s)", len(answer), msg.stop_reason)
        except Exception as e:
            log.exception("claude request failed")
            answer = f"The background request failed: {type(e).__name__}."
        await out.put(f"About the question '{question}': {answer}")

    async def close(self) -> None:
        for t in list(self.tasks):
            t.cancel()
        if self.client is not None:
            await self.client.close()
