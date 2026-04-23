"""Configuration loader."""

from __future__ import annotations

import os
from pathlib import Path
from functools import lru_cache

import yaml
from pydantic import BaseModel


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8420
    log_level: str = "info"


class OllamaConfig(BaseModel):
    base_url: str = "http://localhost:11434"
    timeout: int = 300


class DebateConfig(BaseModel):
    max_rounds: int = 5
    max_tokens_per_turn: int = 1024
    temperature: float = 0.8
    judge_temperature: float = 0.3
    concurrent_debaters: int = 4


class TopologyConfig(BaseModel):
    embedding_model: str = "nomic-embed-text"
    secondary_embedding_model: str = "mxbai-embed-large"
    umap_n_neighbors: int = 5
    umap_min_dist: float = 0.1
    umap_n_components: int = 3
    consensus_threshold: float = 0.15
    cluster_min_size: int = 2


class StorageConfig(BaseModel):
    db_path: str = "data/debates.db"


class DebaterEntry(BaseModel):
    name: str
    persona: str


class ModelsConfig(BaseModel):
    judge: str = "deepseek-r1:32b"
    debaters: list[DebaterEntry] = []


class AppConfig(BaseModel):
    server: ServerConfig = ServerConfig()
    ollama: OllamaConfig = OllamaConfig()
    debate: DebateConfig = DebateConfig()
    topology: TopologyConfig = TopologyConfig()
    storage: StorageConfig = StorageConfig()
    models: ModelsConfig = ModelsConfig()


@lru_cache()
def load_config(config_path: str | None = None) -> AppConfig:
    if config_path is None:
        config_path = os.environ.get(
            "DEBATE_ARENA_CONFIG",
            str(Path(__file__).parent.parent.parent / "config" / "default.yaml"),
        )
    path = Path(config_path)
    if path.exists():
        with open(path) as f:
            raw = yaml.safe_load(f)
        return AppConfig(**raw)
    return AppConfig()
