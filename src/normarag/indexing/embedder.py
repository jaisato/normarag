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

import threading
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

    def warmup(self) -> None:  # noqa: B027 - no-op a propósito, no abstracto
        """Carga los modelos ahora, en vez de en la primera petición.

        Lo usa el arranque de la API (``NORMARAG_PRELOAD_MODELS``) para que la
        primera consulta no pague la carga y ``/ready`` no dé verde antes de
        tiempo. Por defecto no hace nada: un backend sin estado perezoso no
        necesita calentarse.
        """


class FastEmbedBackend(Embedder):
    """Backend CPU/ONNX: e5 (denso, con prefijos) + BM25 (sparse) vía FastEmbed."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._dense_model: Any = None
        self._sparse_model: Any = None
        # El backend vive dentro del retriever singleton, compartido por los
        # hilos del threadpool de la API. La carga perezosa sin cerrojo tenía
        # dos fallos en frío con peticiones simultáneas: dos hilos cargaban
        # e5-large a la vez (el doble de memoria en un contenedor de 6 GB), y
        # como el modelo denso se asignaba antes que el disperso, un segundo
        # hilo veía el denso listo, se saltaba la carga y fallaba con el
        # disperso aún a None (500 en la petición).
        self._lock = threading.Lock()
        self._loaded = False

    def _ensure_models(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:  # doble comprobación bajo cerrojo
                return
            # Import lazy: fastembed solo es necesario si se usa este backend.
            from fastembed import SparseTextEmbedding, TextEmbedding

            dense = TextEmbedding(model_name=self._settings.dense_model)
            try:
                sparse = SparseTextEmbedding(
                    model_name=self._settings.sparse_model,
                    language=self._settings.sparse_language,
                )
            except TypeError:
                # Modelos sparse que no aceptan "language" (p. ej. SPLADE).
                sparse = SparseTextEmbedding(model_name=self._settings.sparse_model)
            # Se publican los dos a la vez y la bandera al final: ningún hilo
            # puede ver un backend a medio cargar.
            self._dense_model, self._sparse_model = dense, sparse
            self._loaded = True

    def warmup(self) -> None:
        self._ensure_models()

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
        # Mismo cerrojo que en FastEmbedBackend: un solo modelo por proceso.
        self._lock = threading.Lock()

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            # Import lazy: FlagEmbedding (torch) solo si se usa este backend.
            from FlagEmbedding import BGEM3FlagModel

            model_name = self._settings.dense_model
            if "e5" in model_name:
                # El backend BGE-M3 ignora el modelo e5 configurado para fastembed.
                model_name = "BAAI/bge-m3"
            self._model = BGEM3FlagModel(model_name, use_fp16=True)

    def warmup(self) -> None:
        self._ensure_model()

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
