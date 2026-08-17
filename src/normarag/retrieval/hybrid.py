"""Retriever híbrido: prefetch denso + sparse con fusión RRF en Qdrant.

Pipeline de consulta: embeddings de la consulta (denso + sparse) -> Query API
de Qdrant con dos ``prefetch`` (uno por rama, ambos con los filtros de payload)
-> fusión RRF en el servidor -> reranking cross-encoder top-50 -> top-8.

TODO(jairo): multi-query expansion (3 reformulaciones) y HyDE como flags de
configuración, cada uno con su fila en la tabla de ablations del README.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from normarag.config import Settings
from normarag.retrieval.filters import RetrievalFilters, build_qdrant_filter
from normarag.retrieval.rerank import CrossEncoderReranker

logger = logging.getLogger("normarag.retrieval.hybrid")


@dataclass(slots=True)
class RetrievedChunk:
    """Resultado de recuperación: id del punto, score y payload completo."""

    id: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)


class HybridRetriever:
    """Búsqueda híbrida sobre Qdrant con reranking opcional.

    El cliente Qdrant y el backend de embeddings se crean de forma perezosa en
    la primera búsqueda para que importar el módulo (y arrancar la API) no
    exija tener los servicios levantados.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any = None,
        embedder: Any = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self._settings = settings
        self._client = client
        self._embedder = embedder
        self._reranker = reranker or CrossEncoderReranker(settings)

    def _ensure_ready(self) -> None:
        if self._client is None:
            from normarag.indexing.collection import get_client

            self._client = get_client(self._settings)
        if self._embedder is None:
            from normarag.indexing.embedder import build_embedder

            self._embedder = build_embedder(self._settings)

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: RetrievalFilters | None = None,
    ) -> tuple[list[RetrievedChunk], bool]:
        """Ejecuta la búsqueda híbrida.

        Returns:
            Tupla (chunks ordenados, ¿se aplicó el reranker?).
        """
        from qdrant_client import models

        self._ensure_ready()
        top_k = top_k or self._settings.top_k
        prefetch_limit = self._settings.prefetch_limit
        qdrant_filter = build_qdrant_filter(filters)

        dense, sparse = self._embedder.embed_query(query)
        prefetch = [
            models.Prefetch(
                query=dense, using="dense", limit=prefetch_limit, filter=qdrant_filter
            ),
            models.Prefetch(
                query=models.SparseVector(indices=sparse.indices, values=sparse.values),
                using="sparse",
                limit=prefetch_limit,
                filter=qdrant_filter,
            ),
        ]
        response = self._client.query_points(
            collection_name=self._settings.qdrant_collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            # El límite de la fusión es menor que el de cada rama: así la fusión
            # elige de verdad entre los candidatos de ambas, en vez de devolver
            # tantos como ya cabían en una sola.
            limit=max(top_k, self._settings.fusion_limit),
            with_payload=True,
        )
        candidates = [
            RetrievedChunk(id=str(p.id), score=float(p.score), payload=dict(p.payload or {}))
            for p in response.points
        ]
        logger.debug("Consulta '%s': %d candidatos tras RRF", query[:60], len(candidates))
        return self._reranker.rerank(query, candidates, top_k)
