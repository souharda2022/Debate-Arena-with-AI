"""Domain models for the Debate Arena."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ── Enums ─────────────────────────────────────────────────────────────

class DebateStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ConsensusState(str, Enum):
    DIVERGING = "diverging"
    CLUSTERING = "clustering"
    CONVERGING = "converging"
    CONSENSUS = "consensus"
    DEADLOCK = "deadlock"


# ── Core Models ───────────────────────────────────────────────────────

class DebaterConfig(BaseModel):
    name: str
    persona: str


class Argument(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    round: int
    debater: str
    persona: str
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    token_count: int = 0
    generation_time_ms: int = 0


class Embedding(BaseModel):
    argument_id: str
    model: str
    vector: list[float]
    reduced_3d: Optional[list[float]] = None  # UMAP-reduced


class ClusterInfo(BaseModel):
    cluster_id: int
    members: list[str]  # argument IDs
    centroid_3d: list[float]
    debaters_in_cluster: list[str]


class TopologySnapshot(BaseModel):
    round: int
    embeddings: list[Embedding]
    clusters: list[ClusterInfo]
    consensus_state: ConsensusState
    consensus_score: float  # 0.0 (total divergence) → 1.0 (full consensus)
    avg_pairwise_distance: float
    drift_from_previous: Optional[float] = None


class JudgmentScore(BaseModel):
    debater: str
    coherence: float       # 0-10
    novelty: float         # 0-10
    persuasiveness: float  # 0-10
    evidence_quality: float  # 0-10
    overall: float         # 0-10
    reasoning: str


class RoundResult(BaseModel):
    round: int
    arguments: list[Argument]
    topology: TopologySnapshot
    judgments: list[JudgmentScore]
    judge_summary: str
    round_time_ms: int


class DebateRequest(BaseModel):
    topic: str
    context: Optional[str] = None
    max_rounds: Optional[int] = None
    debater_names: Optional[list[str]] = None  # subset of configured debaters


class DebateResult(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    topic: str
    status: DebateStatus = DebateStatus.PENDING
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    rounds: list[RoundResult] = []
    final_consensus: Optional[ConsensusState] = None
    final_consensus_score: Optional[float] = None
    winner: Optional[str] = None
    final_summary: Optional[str] = None


# ── WebSocket Events ──────────────────────────────────────────────────

class WSEvent(BaseModel):
    event: str
    data: dict
