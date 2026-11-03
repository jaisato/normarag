"""Upsert por lotes de chunks en Qdrant con payload completo."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence

from qdrant_client import models

from normarag.config import Settings
from normarag.indexing.collection import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    ensure_collection,
    get_client,
)
from normarag.indexing.embedder import Embedder, build_embedder
from normarag.processing.chunker import Chunk
from normarag.processing.dedup import content_hash

logger = logging.getLogger("normarag.indexing.upsert")


def point_id_for_chunk(chunk_id: str) -> str:
    """Deriva un UUID determinista (v5) del id lógico del chunk."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"normarag:{chunk_id}"))


def _date_as_int(iso_date: str) -> int:
    """"2026-07-31" -> 20260731 (0 si desconocida) para filtros por rango."""
    digits = iso_date.replace("-", "")
    return int(digits) if digits.isdigit() and len(digits) == 8 else 0


def build_payload(
    chunk: Chunk,
    *,
    fuente: str,
    tipo_norma: str,
    rango: str,
    titulo_norma: str,
    fecha_publicacion: str,
    url_oficial: str,
    doc_sha256: str = "",
    fecha_consolidacion: str = "",
) -> dict[str, object]:
    """Payload del punto: lo mínimo para filtrar, citar y mostrar.

    ``texto`` es el cuerpo **limpio** (sin la cabecera contextual): es lo que se
    devuelve al cliente, lo que puntúa el reranker y lo que va al prompt. La
    cabecera solo viaja en el texto que se convierte en vectores.

    ``doc_sha256`` sella la versión del documento a la que pertenece el punto.
    Es lo que permite barrer los chunks huérfanos de versiones anteriores.
    """
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "parent_id": chunk.parent_id,
        # Posición del fragmento dentro del documento: 0, 1, 2… sin huecos (la
        # deduplicación renumera los supervivientes). Es lo que permite
        # recomponer un artículo partido en varios chunks en el orden correcto
        # (parent-document expansion) sin depender de parsear el chunk_id, y el
        # campo por el que pagina GET /documents/{doc_id}.
        "orden": chunk.order,
        "articulo": chunk.article_label,
        "rubrica": chunk.article_heading,
        "heading_path": list(chunk.heading_path),
        "fuente": fuente,
        "tipo_norma": tipo_norma,
        "rango": rango,
        "titulo_norma": titulo_norma,
        "fecha_publicacion": _date_as_int(fecha_publicacion),
        "fecha_publicacion_iso": fecha_publicacion,
        "url_oficial": url_oficial,
        "texto": chunk.text,
        "sha256": content_hash(chunk.text),
        "doc_sha256": doc_sha256,
        # Vacía si el texto procede del diario tal cual; con fecha si viene de
        # la API de legislación consolidada (texto vigente con reformas).
        "consolidado": bool(fecha_consolidacion),
        "fecha_consolidacion": fecha_consolidacion,
    }


class QdrantIndexer:
    """Indexador de chunks: embeddings + upsert por lotes (colección asegurada)."""

    def __init__(self, settings: Settings, embedder: Embedder | None = None) -> None:
        self._settings = settings
        self._embedder = embedder or build_embedder(settings)
        self._client = get_client(settings)
        self._collection_ready = False

    def _ensure_ready(self) -> None:
        if not self._collection_ready:
            ensure_collection(self._client, self._settings)
            self._collection_ready = True

    def index_chunks(
        self,
        chunks: Sequence[Chunk],
        *,
        fuente: str,
        tipo_norma: str,
        rango: str,
        titulo_norma: str,
        fecha_publicacion: str,
        url_oficial: str,
        doc_sha256: str = "",
        fecha_consolidacion: str = "",
    ) -> int:
        """Indexa los chunks en lotes de ``embed_batch_size``. Devuelve el total.

        Se embebe ``chunk.embedding_text`` (cuerpo **con** cabecera contextual) en
        ambas ramas: la cabecera es lo que ancla la rama léxica a la identidad de
        la norma. En el payload, en cambio, se guarda el cuerpo limpio.
        """
        self._ensure_ready()
        batch_size = self._settings.embed_batch_size
        total = 0
        for start in range(0, len(chunks), batch_size):
            batch = list(chunks[start : start + batch_size])
            embedded = self._embedder.embed_passages([c.embedding_text for c in batch])
            points = [
                models.PointStruct(
                    id=point_id_for_chunk(chunk.chunk_id),
                    vector={
                        DENSE_VECTOR_NAME: embedded.dense[i],
                        SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=embedded.sparse[i].indices,
                            values=embedded.sparse[i].values,
                        ),
                    },
                    payload=build_payload(
                        chunk,
                        fuente=fuente,
                        tipo_norma=tipo_norma,
                        rango=rango,
                        titulo_norma=titulo_norma,
                        fecha_publicacion=fecha_publicacion,
                        url_oficial=url_oficial,
                        doc_sha256=doc_sha256,
                        fecha_consolidacion=fecha_consolidacion,
                    ),
                )
                for i, chunk in enumerate(batch)
            ]
            self._client.upsert(
                collection_name=self._settings.qdrant_collection, points=points, wait=True
            )
            total += len(points)
        logger.info("Upsert de %d puntos en '%s'", total, self._settings.qdrant_collection)
        return total

    def purge_stale_points(self, doc_id: str, doc_sha256: str) -> None:
        """Borra los puntos de ``doc_id`` que no pertenecen a la versión vigente.

        Los ids de punto son UUID v5 deterministas del ``chunk_id``, así que al
        re-indexar una norma consolidada se sobrescriben los chunks cuyo id
        sobrevive — pero los que **desaparecen** (un artículo derogado, un
        artículo que se acorta y pasa de tres chunks a uno) se quedaban en la
        colección indefinidamente, recuperables con su texto antiguo.

        Debe llamarse **después** del upsert: al revés se abriría una ventana en
        la que el documento no está en el índice.
        """
        if not doc_sha256:
            return
        self._ensure_ready()
        self._client.delete(
            collection_name=self._settings.qdrant_collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id", match=models.MatchValue(value=doc_id)
                        )
                    ],
                    must_not=[
                        models.FieldCondition(
                            key="doc_sha256", match=models.MatchValue(value=doc_sha256)
                        )
                    ],
                )
            ),
            wait=True,
        )
