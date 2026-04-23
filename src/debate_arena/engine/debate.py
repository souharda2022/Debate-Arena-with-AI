"""Debate orchestrator — runs the full multi-round debate loop."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncGenerator, Callable, Awaitable

from debate_arena.config import AppConfig
from debate_arena.engine.debater import Debater
from debate_arena.engine.judge import Judge
from debate_arena.models import (
    Argument, ConsensusState, DebateRequest, DebateResult, DebateStatus,
    RoundResult, WSEvent,
)
from debate_arena.topology.tracker import TopologyTracker

logger = logging.getLogger(__name__)

# Type for the event callback
EventCallback = Callable[[WSEvent], Awaitable[None]]


class DebateOrchestrator:
    """Runs a full debate session."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.judge = Judge(config)
        self.tracker = TopologyTracker(config)
        self.debaters: list[Debater] = []

    def _init_debaters(self, debater_names: list[str] | None = None):
        available = {d.name: d.persona for d in self.config.models.debaters}
        if debater_names:
            selected = {n: available[n] for n in debater_names if n in available}
        else:
            selected = available

        self.debaters = [
            Debater(name, persona, self.config)
            for name, persona in selected.items()
        ]
        logger.info("Initialized %d debaters: %s", len(self.debaters),
                     [d.model_name for d in self.debaters])

    async def run(
        self,
        request: DebateRequest,
        on_event: EventCallback | None = None,
    ) -> DebateResult:
        self._init_debaters(request.debater_names)
        max_rounds = request.max_rounds or self.config.debate.max_rounds

        result = DebateResult(topic=request.topic, status=DebateStatus.RUNNING)
        result.started_at = __import__("datetime").datetime.utcnow()

        async def emit(event: str, data: dict):
            if on_event:
                await on_event(WSEvent(event=event, data=data))
        import asyncio as _aio
        await _aio.sleep(1)  # let WebSocket clients settle   
        await emit("debate_started", {"topic": request.topic, "rounds": max_rounds,
                                       "debaters": [d.model_name for d in self.debaters]})

        judge_feedback = ""

        try:
            for round_num in range(1, max_rounds + 1):
                t0 = time.perf_counter_ns()
                await emit("round_started", {"round": round_num})

                # ── Generate arguments (with controlled concurrency) ──
                semaphore = asyncio.Semaphore(self.config.debate.concurrent_debaters)
                previous_args = result.rounds[-1].arguments if result.rounds else []

                async def gen_arg(debater: Debater) -> Argument:
                    async with semaphore:
                        await emit("debater_thinking", {
                            "round": round_num, "debater": debater.model_name,
                        })
                        arg = await debater.generate_argument(
                            topic=request.topic,
                            round_num=round_num,
                            previous_arguments=previous_args,
                            judge_feedback=judge_feedback,
                            context=request.context or "",
                        )
                        await emit("argument_generated", {
                            "round": round_num,
                            "debater": debater.model_name,
                            "persona": debater.persona,
                            "content": arg.content,
                            "tokens": arg.token_count,
                            "time_ms": arg.generation_time_ms,
                        })
                        return arg

                arguments = await asyncio.gather(
                    *[gen_arg(d) for d in self.debaters]
                )
                arguments = list(arguments)

                # ── Topology analysis ──
                await emit("topology_computing", {"round": round_num})
                topology = await self.tracker.process_round(round_num, arguments)
                await emit("topology_update", {
                    "round": round_num,
                    "consensus_state": topology.consensus_state.value,
                    "consensus_score": topology.consensus_score,
                    "avg_distance": topology.avg_pairwise_distance,
                    "drift": topology.drift_from_previous,
                    "clusters": [c.model_dump() for c in topology.clusters],
                    "all_points": self.tracker.get_all_reduced_coords(),
                })

                # ── Judge evaluation ──
                await emit("judge_evaluating", {"round": round_num})
                judgments, judge_summary = await self.judge.evaluate_round(
                    request.topic, round_num, arguments,
                )
                judge_feedback = judge_summary

                await emit("judgments", {
                    "round": round_num,
                    "scores": [j.model_dump() for j in judgments],
                    "summary": judge_summary,
                })

                round_ms = (time.perf_counter_ns() - t0) // 1_000_000
                round_result = RoundResult(
                    round=round_num,
                    arguments=arguments,
                    topology=topology,
                    judgments=judgments,
                    judge_summary=judge_summary,
                    round_time_ms=round_ms,
                )
                result.rounds.append(round_result)

                await emit("round_completed", {
                    "round": round_num, "time_ms": round_ms,
                    "consensus_state": topology.consensus_state.value,
                })

                # ── Early termination on consensus ──
                if topology.consensus_state == ConsensusState.CONSENSUS:
                    logger.info("Consensus reached at round %d!", round_num)
                    break

            # ── Final summary ──
            result.final_consensus = (
                result.rounds[-1].topology.consensus_state if result.rounds else None
            )
            result.final_consensus_score = (
                result.rounds[-1].topology.consensus_score if result.rounds else None
            )

            # Determine winner by avg overall score
            if result.rounds:
                scores: dict[str, list[float]] = {}
                for rnd in result.rounds:
                    for j in rnd.judgments:
                        scores.setdefault(j.debater, []).append(j.overall)
                avg_scores = {k: sum(v) / len(v) for k, v in scores.items()}
                result.winner = max(avg_scores, key=avg_scores.get) if avg_scores else None

            result.final_summary = await self.judge.generate_final_summary(
                request.topic, result.rounds,
                result.final_consensus.value if result.final_consensus else "unknown",
            )
            result.status = DebateStatus.COMPLETED
            result.completed_at = __import__("datetime").datetime.utcnow()

            await emit("debate_completed", {
                "id": result.id,
                "winner": result.winner,
                "consensus": result.final_consensus.value if result.final_consensus else None,
                "consensus_score": result.final_consensus_score,
                "summary": result.final_summary,
            })

        except Exception as e:
            logger.exception("Debate failed: %s", e)
            result.status = DebateStatus.FAILED
            await emit("debate_error", {"error": str(e)})
            raise

        finally:
            await self._cleanup()

        return result

    async def _cleanup(self):
        for d in self.debaters:
            await d.close()
        await self.judge.close()
        await self.tracker.close()
