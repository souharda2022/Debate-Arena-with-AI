"""Lightweight SQLite storage for debate history."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import aiosqlite

from debate_arena.models import DebateResult

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS debates (
    id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    winner TEXT,
    final_consensus TEXT,
    final_consensus_score REAL,
    final_summary TEXT,
    data JSON NOT NULL
);
"""


class DebateStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    async def init(self):
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(SCHEMA)

    async def save(self, result: DebateResult):
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """INSERT OR REPLACE INTO debates
                   (id, topic, status, started_at, completed_at, winner,
                    final_consensus, final_consensus_score, final_summary, data)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    result.id, result.topic, result.status.value,
                    result.started_at.isoformat() if result.started_at else None,
                    result.completed_at.isoformat() if result.completed_at else None,
                    result.winner,
                    result.final_consensus.value if result.final_consensus else None,
                    result.final_consensus_score,
                    result.final_summary,
                    result.model_dump_json(),
                ),
            )
            await db.commit()

    async def get(self, debate_id: str) -> DebateResult | None:
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT data FROM debates WHERE id = ?", (debate_id,),
            )
            row = await cursor.fetchone()
            if row:
                return DebateResult.model_validate_json(row[0])
            return None

    async def list_all(self, limit: int = 50) -> list[dict]:
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """SELECT id, topic, status, started_at, winner,
                          final_consensus, final_consensus_score
                   FROM debates ORDER BY started_at DESC LIMIT ?""",
                (limit,),
            )
            rows = await cursor.fetchall()
            return [
                {"id": r[0], "topic": r[1], "status": r[2], "started_at": r[3],
                 "winner": r[4], "consensus": r[5], "consensus_score": r[6]}
                for r in rows
            ]
