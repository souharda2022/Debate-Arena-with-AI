"""Opinion-space topology tracking with UMAP + HDBSCAN."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from sklearn.metrics.pairwise import cosine_distances

if TYPE_CHECKING:
    from debate_arena.config import AppConfig
    from debate_arena.models import Argument

from debate_arena.models import (
    ClusterInfo, ConsensusState, Embedding, TopologySnapshot,
)
from debate_arena.topology.embedder import Embedder

logger = logging.getLogger(__name__)


class TopologyTracker:
    """Tracks the opinion space across debate rounds."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.embedder = Embedder(config)
        self._all_vectors: list[np.ndarray] = []
        self._all_argument_ids: list[str] = []
        self._all_debaters: list[str] = []
        self._previous_avg_distance: float | None = None

    async def process_round(
        self, round_num: int, arguments: list[Argument],
    ) -> TopologySnapshot:
        # 1. Embed all arguments
        texts = [a.content for a in arguments]
        vectors = await self.embedder.embed_batch(texts)

        embeddings: list[Embedding] = []
        for i, arg in enumerate(arguments):
            self._all_vectors.append(vectors[i])
            self._all_argument_ids.append(arg.id)
            self._all_debaters.append(arg.debater)
            embeddings.append(Embedding(
                argument_id=arg.id,
                model=self.config.topology.embedding_model,
                vector=vectors[i].tolist(),
            ))

        # 2. Reduce to 3D with UMAP (need enough points)
        all_vecs = np.array(self._all_vectors)
        reduced_3d = self._reduce_umap(all_vecs)

        # Update embeddings with 3D coordinates (only current round's)
        start_idx = len(self._all_vectors) - len(arguments)
        for i, emb in enumerate(embeddings):
            emb.reduced_3d = reduced_3d[start_idx + i].tolist()

        # 3. Cluster current round's arguments
        current_vecs = vectors
        clusters = self._cluster(current_vecs, arguments)

        # 4. Compute consensus metrics
        dist_matrix = cosine_distances(current_vecs)
        np.fill_diagonal(dist_matrix, 0)
        avg_dist = float(dist_matrix.sum() / max(1, dist_matrix.size - len(current_vecs)))

        # Consensus score: inverse of average distance, normalized
        consensus_score = max(0.0, 1.0 - avg_dist)

        # Drift from previous round
        drift = None
        if self._previous_avg_distance is not None:
            drift = avg_dist - self._previous_avg_distance

        # Determine consensus state
        threshold = self.config.topology.consensus_threshold
        if avg_dist < threshold:
            state = ConsensusState.CONSENSUS
        elif consensus_score > 0.8:
            state = ConsensusState.CONVERGING
        elif drift is not None and drift < -0.02:
            state = ConsensusState.CLUSTERING
        elif drift is not None and drift > 0.02:
            state = ConsensusState.DIVERGING
        else:
            state = ConsensusState.DEADLOCK if round_num > 2 else ConsensusState.DIVERGING

        self._previous_avg_distance = avg_dist

        return TopologySnapshot(
            round=round_num,
            embeddings=embeddings,
            clusters=clusters,
            consensus_state=state,
            consensus_score=round(consensus_score, 4),
            avg_pairwise_distance=round(avg_dist, 4),
            drift_from_previous=round(drift, 4) if drift is not None else None,
        )

    def _reduce_umap(self, vectors: np.ndarray) -> np.ndarray:
        """Reduce to 3D. Falls back to PCA if too few samples for UMAP."""
        n = len(vectors)
        if n < 4:
            # Too few for UMAP; use simple PCA
            from sklearn.decomposition import PCA
            n_comp = min(3, n, vectors.shape[1])
            pca = PCA(n_components=n_comp)
            reduced = pca.fit_transform(vectors)
            if reduced.shape[1] < 3:
                pad = np.zeros((n, 3 - reduced.shape[1]))
                reduced = np.hstack([reduced, pad])
            return reduced

        try:
            import umap
            reducer = umap.UMAP(
                n_neighbors=min(self.config.topology.umap_n_neighbors, n - 1),
                min_dist=self.config.topology.umap_min_dist,
                n_components=3,
                metric="cosine",
                random_state=42,
            )
            return reducer.fit_transform(vectors)
        except Exception as e:
            logger.warning("UMAP failed (%s), falling back to PCA", e)
            from sklearn.decomposition import PCA
            return PCA(n_components=3).fit_transform(vectors)

    def _cluster(
        self, vectors: np.ndarray, arguments: list[Argument],
    ) -> list[ClusterInfo]:
        n = len(vectors)
        if n < 3:
            return [ClusterInfo(
                cluster_id=0,
                members=[a.id for a in arguments],
                centroid_3d=[0.0, 0.0, 0.0],
                debaters_in_cluster=[a.debater for a in arguments],
            )]

        try:
            import hdbscan
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=self.config.topology.cluster_min_size,
                metric="euclidean",
            )
            # Cluster on the full embedding, not reduced
            labels = clusterer.fit_predict(vectors)
        except Exception:
            # Fallback: k-means with k=2
            from sklearn.cluster import KMeans
            k = min(2, n)
            labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(vectors)

        # Build cluster info using 3D-reduced coords for centroids
        all_vecs_3d = self._reduce_umap(vectors)
        clusters = []
        for cid in set(labels):
            if cid == -1:
                cid_label = -1  # noise
            else:
                cid_label = int(cid)
            mask = labels == cid
            members = [arguments[i].id for i in range(n) if mask[i]]
            debaters = [arguments[i].debater for i in range(n) if mask[i]]
            centroid = all_vecs_3d[mask].mean(axis=0).tolist()
            clusters.append(ClusterInfo(
                cluster_id=cid_label,
                members=members,
                centroid_3d=centroid,
                debaters_in_cluster=debaters,
            ))

        return clusters

    def get_all_reduced_coords(self) -> list[dict]:
        """Return all historical embeddings as 3D coords for visualization."""
        if not self._all_vectors:
            return []
        all_vecs = np.array(self._all_vectors)
        reduced = self._reduce_umap(all_vecs)
        return [
            {
                "argument_id": self._all_argument_ids[i],
                "debater": self._all_debaters[i],
                "x": float(reduced[i][0]),
                "y": float(reduced[i][1]),
                "z": float(reduced[i][2]),
            }
            for i in range(len(self._all_vectors))
        ]

    async def close(self):
        await self.embedder.close()
