"""Judge agent — uses the largest model to evaluate arguments."""

from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from debate_arena.config import AppConfig
    from debate_arena.models import Argument, JudgmentScore

logger = logging.getLogger(__name__)

JUDGE_SYSTEM_PROMPT = """\
You are the impartial judge of an intellectual debate between multiple AI models.
Your job:
1. Evaluate each debater's argument on these criteria (score 0-10 each):
   - coherence: logical consistency and clarity
   - novelty: originality of the argument
   - persuasiveness: how compelling the reasoning is
   - evidence_quality: strength of supporting reasoning / thought experiments
   - overall: holistic assessment
2. Provide brief reasoning for each score.
3. Write a summary of the round — highlight the strongest points, biggest gaps,
   and what debaters should address next round.

RESPOND IN THIS EXACT JSON FORMAT (no markdown fences, no preamble):
{
  "judgments": [
    {
      "debater": "<model_name>",
      "coherence": <float>,
      "novelty": <float>,
      "persuasiveness": <float>,
      "evidence_quality": <float>,
      "overall": <float>,
      "reasoning": "<brief text>"
    }
  ],
  "round_summary": "<text summarizing the round and guidance for next round>"
}
"""

JUDGE_USER_PROMPT = """\
DEBATE TOPIC: {topic}
ROUND: {round}

ARGUMENTS:
{arguments}

Evaluate each debater and provide your judgment.
"""


class Judge:
    def __init__(self, config: AppConfig):
        self.config = config
        self.model_name = config.models.judge
        self._client = httpx.AsyncClient(
            base_url=config.ollama.base_url,
            timeout=httpx.Timeout(config.ollama.timeout, connect=10.0),
        )

    async def evaluate_round(
        self,
        topic: str,
        round_num: int,
        arguments: list[Argument],
    ) -> tuple[list[JudgmentScore], str]:
        from debate_arena.models import JudgmentScore

        args_text = "\n\n".join(
            f"[{a.debater} — {a.persona}]:\n{a.content}"
            for a in arguments
        )

        user_msg = JUDGE_USER_PROMPT.format(
            topic=topic, round=round_num, arguments=args_text,
        )

        t0 = time.perf_counter_ns()
        resp = await self._client.post(
            "/api/chat",
            json={
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                "stream": False,
                "options": {
                    "temperature": self.config.debate.judge_temperature,
                    "num_predict": 2048,
                },
            },
        )
        resp.raise_for_status()
        data = resp.json()
        elapsed = (time.perf_counter_ns() - t0) // 1_000_000

        raw = data.get("message", {}).get("content", "")
        logger.info("Judge evaluated in %dms", elapsed)

        # Parse JSON — handle markdown fences and thinking tags
        cleaned = raw
        # Remove <think>...</think> blocks (deepseek-r1 does this)
        import re
        cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL)
        # Remove markdown fences
        cleaned = cleaned.strip()
        if cleaned.startswith("```"):
            cleaned = "\n".join(cleaned.split("\n")[1:])
        if cleaned.endswith("```"):
            cleaned = "\n".join(cleaned.split("\n")[:-1])
        cleaned = cleaned.strip()

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            # Try to find JSON object in the text
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                parsed = json.loads(match.group())
            else:
                logger.error("Judge returned unparseable response: %s", raw[:500])
                return self._fallback_judgments(arguments), "Judge failed to provide structured feedback."

        judgments = []
        for j in parsed.get("judgments", []):
            judgments.append(JudgmentScore(
                debater=j.get("debater", "unknown"),
                coherence=float(j.get("coherence", 5)),
                novelty=float(j.get("novelty", 5)),
                persuasiveness=float(j.get("persuasiveness", 5)),
                evidence_quality=float(j.get("evidence_quality", 5)),
                overall=float(j.get("overall", 5)),
                reasoning=j.get("reasoning", ""),
            ))

        summary = parsed.get("round_summary", "No summary provided.")
        return judgments, summary

    def _fallback_judgments(self, arguments: list[Argument]) -> list[JudgmentScore]:
        from debate_arena.models import JudgmentScore
        return [
            JudgmentScore(
                debater=a.debater, coherence=5, novelty=5,
                persuasiveness=5, evidence_quality=5, overall=5,
                reasoning="Judge could not parse evaluation.",
            )
            for a in arguments
        ]

    async def generate_final_summary(
        self, topic: str, all_rounds: list, final_consensus_state: str,
    ) -> str:
        prompt = f"""DEBATE TOPIC: {topic}
TOTAL ROUNDS: {len(all_rounds)}
FINAL CONSENSUS STATE: {final_consensus_state}

Provide a final summary of this debate in 2-3 paragraphs:
- Who argued most effectively and why?
- Did the debaters converge on a shared position or remain divided?
- What were the key insights that emerged?

Respond with plain text only."""

        resp = await self._client.post(
            "/api/chat",
            json={
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": 1024},
            },
        )
        resp.raise_for_status()
        raw = resp.json().get("message", {}).get("content", "")
        # Strip thinking tags
        import re
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        return raw

    async def close(self):
        await self._client.aclose()
