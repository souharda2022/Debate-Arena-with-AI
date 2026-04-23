#!/usr/bin/env python3
"""CLI runner for quick debates without the web UI."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import typer
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from debate_arena.config import load_config
from debate_arena.engine.debate import DebateOrchestrator
from debate_arena.models import DebateRequest, WSEvent
from debate_arena.storage.db import DebateStore

console = Console()
app = typer.Typer()

STATUS_EMOJI = {
    "diverging": "🔀",
    "clustering": "🫧",
    "converging": "🎯",
    "consensus": "🤝",
    "deadlock": "🔒",
}


async def _run(topic: str, rounds: int, context: str):
    cfg = load_config()
    store = DebateStore(cfg.storage.db_path)
    await store.init()

    async def on_event(event: WSEvent):
        e = event.event
        d = event.data
        if e == "debate_started":
            console.print(Panel(
                f"[bold]Topic:[/] {d['topic']}\n"
                f"[bold]Rounds:[/] {d['rounds']}\n"
                f"[bold]Debaters:[/] {', '.join(d['debaters'])}",
                title="⚔️  Debate Arena",
                border_style="bright_cyan",
            ))
        elif e == "round_started":
            console.rule(f"[bold cyan]Round {d['round']}[/]")
        elif e == "debater_thinking":
            console.print(f"  💭 {d['debater']} is thinking...", style="dim")
        elif e == "argument_generated":
            console.print(Panel(
                d["content"][:500] + ("..." if len(d["content"]) > 500 else ""),
                title=f"[bold]{d['debater']}[/] — {d['persona']}",
                subtitle=f"{d['tokens']} tokens · {d['time_ms']}ms",
                border_style="green",
            ))
        elif e == "topology_update":
            emoji = STATUS_EMOJI.get(d["consensus_state"], "❓")
            console.print(
                f"  📊 Topology: {emoji} {d['consensus_state'].upper()} "
                f"(score: {d['consensus_score']:.3f}, "
                f"avg_dist: {d['avg_distance']:.3f})",
                style="bright_yellow",
            )
        elif e == "judgments":
            table = Table(title="Judge's Scores", show_lines=True)
            table.add_column("Debater", style="bold")
            table.add_column("Coherence", justify="center")
            table.add_column("Novelty", justify="center")
            table.add_column("Persuasion", justify="center")
            table.add_column("Evidence", justify="center")
            table.add_column("Overall", justify="center", style="bold yellow")
            for s in d["scores"]:
                table.add_row(
                    s["debater"],
                    f"{s['coherence']:.1f}",
                    f"{s['novelty']:.1f}",
                    f"{s['persuasiveness']:.1f}",
                    f"{s['evidence_quality']:.1f}",
                    f"{s['overall']:.1f}",
                )
            console.print(table)
            console.print(f"  📝 {d['summary'][:300]}", style="italic dim")
        elif e == "debate_completed":
            console.print()
            consensus = d.get("consensus", "unknown")
            emoji = STATUS_EMOJI.get(consensus, "❓")
            console.print(Panel(
                f"[bold]Winner:[/] {d.get('winner', 'N/A')}\n"
                f"[bold]Consensus:[/] {emoji} {consensus} "
                f"(score: {d.get('consensus_score', 0):.3f})\n\n"
                f"{d.get('summary', '')}",
                title="🏆 Debate Complete",
                border_style="bright_green",
            ))

    orchestrator = DebateOrchestrator(cfg)
    request = DebateRequest(
        topic=topic, max_rounds=rounds,
        context=context if context else None,
    )
    result = await orchestrator.run(request, on_event=on_event)
    await store.save(result)
    console.print(f"\n[dim]Debate saved with ID: {result.id}[/]")


@app.command()
def debate(
    topic: str = typer.Argument(..., help="The debate topic"),
    rounds: int = typer.Option(5, "--rounds", "-r", help="Max debate rounds"),
    context: str = typer.Option("", "--context", "-c", help="Additional context"),
):
    """Run a multi-model debate from the command line."""
    asyncio.run(_run(topic, rounds, context))


if __name__ == "__main__":
    app()
