"""Debater agent — wraps a single LLM model with a persona."""

from __future__ import annotations

import time
import logging
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from debate_arena.config import AppConfig
    from debate_arena.models import Argument

logger = logging.getLogger(__name__)

DEBATER_SYSTEM_PROMPT = """\
You are a debater in a structured intellectual debate. Your persona is:

{persona}

RULES:
- Stay in character. Your persona shapes HOW you argue, not WHAT you argue.
- Be concise but substantive (aim for 150-300 words).
- Directly engage with other debaters' arguments when responding.
- Cite reasoning, thought experiments, or evidence — not authority.
- You may change your position if genuinely persuaded, but explain why.
- Do NOT repeat points already made. Build on or challenge them.
"""

FIRST_ROUND_PROMPT = """\
DEBATE TOPIC: {topic}
{context}
This is Round 1. Present your opening argument on this topic.
Be bold and take a clear position.
"""

SUBSEQUENT_ROUND_PROMPT = """\
DEBATE TOPIC: {topic}

PREVIOUS ARGUMENTS THIS ROUND:
{previous_arguments}

JUDGE'S FEEDBACK FROM LAST ROUND:
{judge_feedback}

This is Round {round}. Respond to the other debaters' arguments.
You may refine your position, counter their points, or concede where they're right.
"""


class Debater:
    """Single debater backed by an Ollama model."""

    def __init__(self, model_name: str, persona: str, config: AppConfig):
        self.model_name = model_name
        self.persona = persona
        self.config = config
        self._client = httpx.AsyncClient(
            base_url=config.ollama.base_url,
            timeout=httpx.Timeout(config.ollama.timeout, connect=10.0),
        )

    async def generate_argument(
        self,
        topic: str,
        round_num: int,
        previous_arguments: list[Argument] | None = None,
        judge_feedback: str = "",
        context: str = "",
    ) -> Argument:
        from debate_arena.models import Argument

        system = DEBATER_SYSTEM_PROMPT.format(persona=self.persona)

        if round_num == 1:
            user_msg = FIRST_ROUND_PROMPT.format(
                topic=topic,
                context=f"\nAdditional context: {context}" if context else "",
            )
        else:
            prev_text = "\n\n".join(
                f"[{a.debater} — {a.persona}]:\n{a.content}"
                for a in (previous_arguments or [])
            )
            user_msg = SUBSEQUENT_ROUND_PROMPT.format(
                topic=topic,
                previous_arguments=prev_text or "(none yet)",
                judge_feedback=judge_feedback or "(no feedback yet)",
                round=round_num,
            )

        t0 = time.perf_counter_ns()

        resp = await self._client.post(
            "/api/chat",
            json={
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_msg},
                ],
                "stream": False,
                "options": {
                    "temperature": self.config.debate.temperature,
                    "num_predict": self.config.debate.max_tokens_per_turn,
                },
            },
        )
        resp.raise_for_status()
        data = resp.json()

        elapsed_ms = (time.perf_counter_ns() - t0) // 1_000_000
        content = data.get("message", {}).get("content", "")
        token_count = data.get("eval_count", len(content.split()))

        logger.info(
            "Debater %s generated %d tokens in %dms",
            self.model_name, token_count, elapsed_ms,
        )

        return Argument(
            round=round_num,
            debater=self.model_name,
            persona=self.persona,
            content=content,
            token_count=token_count,
            generation_time_ms=elapsed_ms,
        )

    async def close(self):
        await self._client.aclose()
