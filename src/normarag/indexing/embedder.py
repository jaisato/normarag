"""Interfaz de embeddings con dos backends intercambiables (imports lazy).

* :class:`FastEmbedBackend` (grupo ``embed-cpu``): denso
  ``intfloat/multilingual-e5-large`` + sparse ``Qdrant/bm25`` vía FastEmbed
  (ONNX, ejecuta bien en CPU: ideal en fase de consulta).
* :class:`BgeM3Backend` (grupo ``embed-gpu``): BGE-M3 vía FlagEmbedding,
  denso + ``lexical_weights`` como vector sparse (ideal en ingesta por lotes
  con GPU).

Ambos producen vectores compatibles con la colección Qdrant (dense 1024d
cosine + sparse). El core importa este módulo sin necesitar ninguna de las dos
librerías: los imports pesados viven dentro de los métodos.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from normarag.config import Settings


@dataclass(slots=True)
class SparseVectorData:
    """Vector disperso serializable (índices de término + pesos)."""

    indices: list[int]
    values: list[float]


@dataclass(slots=True)
class EmbeddedBatch:
    """Lote de embeddings alineados por posición con los textos de entrada."""

    dense: list[list[float]]
    sparse: list[SparseVectorData]


class Embedder(ABC):
    """Contrato común de los backends de embeddings (denso + sparse)."""

    @abstractmethod
    def embed_passages(self, texts: Sequence[str]) -> EmbeddedBatch:
        """Genera embeddings de pasajes (lado índice)."""

    @abstractmethod
    def embed_query(self, text: str) -> tuple[list[float], SparseVectorData]:
        """Genera el embedding de una consulta (lado búsqueda)."""


class FastEmbedBackend(Embedder):
    """Backend CPU/ONNX: e5 (denso, con prefijos) + BM25 (sparse) vía FastEmbed."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._dense_model: Any = None
        self._sparse_model: Any = None

    def _ensure_models(self) -> None:
        if self._dense_model is not None:
            return
        # Import lazy: fastembed solo es necesario si se usa este backend.
        from fastembed import SparseTextEmbedding, TextEmbedding

        self._dense_model = TextEmbedding(model_name=self._settings.dense_model)
        try:
            self._sparse_model = SparseTextEmbedding(
                model_name=self._settings.sparse_model,
                language=self._settings.sparse_language,
            )
        except TypeError:
            # Modelos sparse que no aceptan "language" (p. ej. SPLADE).
            self._sparse_model = SparseTextEmbedding(model_name=self._settings.sparse_model)

    def embed_passages(self, texts: Sequence[str]) -> EmbeddedBatch:
        self._ensure_models()
        prefixed = [f"{self._settings.dense_passage_prefix}{t}" for t in texts]
        dense = [vec.tolist() for vec in self._dense_model.embed(prefixed)]
        sparse = [
            SparseVectorData(indices=emb.indices.tolist(), values=emb.values.tolist())
            for emb in self._sparse_model.embed(list(texts))
        ]
        return EmbeddedBatch(dense=dense, sparse=sparse)

    def embed_query(self, text: str) -> tuple[list[float], SparseVectorData]:
        self._ensure_models()
        dense = next(
            iter(self._dense_model.embed([f"{self._settings.dense_query_prefix}{text}"]))
        ).tolist()
        sparse_emb = next(iter(self._sparse_model.query_embed(text)))
        return dense, SparseVectorData(
            indices=sparse_emb.indices.tolist(), values=sparse_emb.values.tolist()
        )


class BgeM3Backend(Embedder):
    """Backend GPU: BGE-M3 (FlagEmbedding) con denso + pesos léxicos (sparse)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model: Any = None

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        # Import lazy: FlagEmbedding (torch) solo si se usa este backend.
        from FlagEmbedding import BGEM3FlagModel

        model_name = self._settings.dense_model
        if "e5" in model_name:
            # El backend BGE-M3 ignora el modelo e5 configurado para fastembed.
            model_name = "BAAI/bge-m3"
        self._model = BGEM3FlagModel(model_name, use_fp16=True)

    @staticmethod
    def _lexical_to_sparse(weights: dict[str, float]) -> SparseVectorData:
        indices = [int(token_id) for token_id in weights]
        values = [float(weights[token_id]) for token_id in weights]
        return SparseVectorData(indices=indices, values=values)

    def _encode(self, texts: Sequence[str]) -> EmbeddedBatch:
        self._ensure_model()
        output = self._model.encode(
            list(texts),
            batch_size=self._settings.embed_batch_size,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        dense = [vec.tolist() for vec in output["dense_vecs"]]
        sparse = [self._lexical_to_sparse(w) for w in output["lexical_weights"]]
        return EmbeddedBatch(dense=dense, sparse=sparse)

    def embed_passages(self, texts: Sequence[str]) -> EmbeddedBatch:
        return self._encode(texts)

    def embed_query(self, text: str) -> tuple[list[float], SparseVectorData]:
        batch = self._encode([text])
        return batch.dense[0], batch.sparse[0]


def build_embedder(settings: Settings) -> Embedder:
    """Fábrica de backends según ``settings.embedding_backend``."""
    if settings.embedding_backend == "bge_m3":
        return BgeM3Backend(settings)
    return FastEmbedBackend(settings)
