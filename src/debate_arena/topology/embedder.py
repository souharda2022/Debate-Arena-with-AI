"""Embedding via Ollama embedding models."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import httpx
import numpy as np

if TYPE_CHECKING:
    from debate_arena.config import AppConfig

logger = logging.getLogger(__name__)


class Embedder:
    def __init__(self, config: AppConfig):
        self.config = config
        self._client = httpx.AsyncClient(
            base_url=config.ollama.base_url,
            timeout=httpx.Timeout(60, connect=10.0),
        )

    async def embed(self, text: str, model: str | None = None) -> np.ndarray:
        model = model or self.config.topology.embedding_model
        resp = await self._client.post(
            "/api/embed",
            json={"model": model, "input": text},
        )
        resp.raise_for_status()
        data = resp.json()
        embeddings = data.get("embeddings", [])
        if not embeddings:
            raise ValueError(f"No embeddings returned for model {model}")
        return np.array(embeddings[0], dtype=np.float32)

    async def embed_batch(
        self, texts: list[str], model: str | None = None,
    ) -> np.ndarray:
        model = model or self.config.topology.embedding_model
        resp = await self._client.post(
            "/api/embed",
            json={"model": model, "input": texts},
        )
        resp.raise_for_status()
        data = resp.json()
        embeddings = data.get("embeddings", [])
        return np.array(embeddings, dtype=np.float32)

    async def close(self):
        await self._client.aclose()
