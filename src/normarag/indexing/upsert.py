"""Upsert por lotes de chunks en Qdrant con payload completo y barrido de restos."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from typing import Any

from qdrant_client import models

from normarag import privacy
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

#: Ids por petición en el barrido de ``purge_stale_points``: por página al
#: recorrer los puntos de un documento (sin payload ni vectores) y por borrado.
LOTE_BARRIDO = 1000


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

    ``doc_sha256`` sella la versión del documento a la que pertenece el punto
    (la misma huella que guarda el registro). El barrido de restos no depende de
    él: va por ids (:meth:`QdrantIndexer.purge_stale_points`).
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
    """Indexador de chunks: embeddings + upsert por lotes (colección asegurada).

    Indexar un documento son dos pasos: :meth:`index_chunks` escribe sus
    fragmentos y :meth:`purge_stale_points` borra después el resto de sus
    puntos. Entre uno y otro, el indexador recuerda qué ids escribió cada
    documento: una instancia por pasada de ingesta, sin compartir entre hilos.
    """

    def __init__(self, settings: Settings, embedder: Embedder | None = None) -> None:
        self._settings = settings
        self._embedder = embedder or build_embedder(settings)
        self._client = get_client(settings)
        self._collection_ready = False
        #: Por documento, el sello y los ids de punto de su último
        #: ``index_chunks`` completo, hasta que ``purge_stale_points`` los
        #: consume. ``None`` mientras se escriben sus lotes o si alguno falló:
        #: entonces el barrido no borra nada.
        self._escritos: dict[str, tuple[str, frozenset[str]] | None] = {}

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

        ``chunks`` lleva **todos** los fragmentos de cada documento que toca: lo
        que no esté entre ellos es lo que barre después
        :meth:`purge_stale_points`. Solo cuando se han escrito todos los lotes
        queda anotado lo escrito; un fallo a medias deja el documento sin barrer.
        """
        ids = [point_id_for_chunk(chunk.chunk_id) for chunk in chunks]
        por_documento: dict[str, set[str]] = {}
        for chunk, point_id in zip(chunks, ids, strict=True):
            por_documento.setdefault(chunk.doc_id, set()).add(point_id)
        for doc_id in por_documento:
            self._escritos[doc_id] = None
        self._ensure_ready()
        batch_size = self._settings.embed_batch_size
        total = 0
        for start in range(0, len(chunks), batch_size):
            batch = list(chunks[start : start + batch_size])
            embedded = self._embedder.embed_passages([c.embedding_text for c in batch])
            points = [
                models.PointStruct(
                    id=ids[start + i],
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
        for doc_id, escritos in por_documento.items():
            self._escritos[doc_id] = (doc_sha256, frozenset(escritos))
        logger.info("Upsert de %d puntos en '%s'", total, self._settings.qdrant_collection)
        return total

    def purge_stale_points(self, doc_id: str, doc_sha256: str) -> int:
        """Borra los puntos de ``doc_id`` que no escribió su último upsert. Devuelve cuántos.

        Los ids de punto son UUID v5 deterministas del ``chunk_id``, así que al
        re-indexar se sobrescriben los chunks cuyo id sobrevive — pero los que
        **desaparecen** (un artículo derogado, uno que se acorta y pasa de tres
        chunks a uno, o el mismo texto troceado de otra manera: otros
        ``NORMARAG_CHUNK_*``, otro parser o chunker) se quedaban en la colección,
        recuperables con su texto antiguo. El barrido por sello de antes
        (``doc_sha256`` distinto del vigente) no alcanzaba a los de otro troceado
        del mismo texto (``--force`` sin cambios en el documento): llevan el
        sello vigente.

        Se conservan exactamente los ids que escribió el último
        :meth:`index_chunks` completo de ``doc_id`` con este ``doc_sha256`` y se
        borra el resto: se recorren los ids del documento (sin payload ni
        vectores) y se borran por id, en lotes de ``LOTE_BARRIDO``, sin un filtro
        ``has_id`` gigante. Cubre también el caso del sello: tras el upsert,
        ningún punto de otra versión está entre los escritos. Sin upsert del
        documento en esta pasada (la ingesta local, cuando ya no aporta
        fragmentos) se borran todos sus puntos; si el upsert no terminó (o fue de
        otro sello), ninguno.

        Debe llamarse **después** del upsert: al revés se abriría una ventana en
        la que el documento no está en el índice. Así conviven un momento
        fragmentos nuevos y viejos, pero el documento nunca falta.

        Concurrencia: dos ingestas del mismo documento a la vez (el CLI síncrono
        o la ingesta en proceso de la API mientras el worker ingiere ese
        documento, o varios workers con el mismo job; con un solo worker, RQ
        ejecuta los jobs de uno en uno y el planificador solo encola) son
        inocuas si escriben los mismos ids: ninguna borra lo de la otra. Si
        escriben conjuntos distintos (otra versión, otro troceado), el barrido de
        cada una borra lo que la otra escribió y vio en su recorrido: si los dos
        upserts terminan antes de los dos barridos, el documento queda solo con
        los fragmentos comunes (o sin ninguno) y marcado ``processed``. Lo
        arregla otra ingesta del documento con ``--force``. Con el barrido por
        sello pasaba lo mismo entre dos versiones.
        """
        if doc_id in self._escritos:
            escrito = self._escritos.pop(doc_id)
            if escrito is None or escrito[0] != doc_sha256:
                logger.warning(
                    "%s: el último upsert no terminó o era de otra versión; no se barre nada",
                    privacy.safe_id(doc_id),
                )
                return 0
            conservar = escrito[1]
        else:
            conservar = frozenset()
        self._ensure_ready()
        sobrantes: list[models.ExtendedPointId] = [
            point_id for point_id in self._ids_del_documento(doc_id) if point_id not in conservar
        ]
        for inicio in range(0, len(sobrantes), LOTE_BARRIDO):
            self._client.delete(
                collection_name=self._settings.qdrant_collection,
                points_selector=models.PointIdsList(
                    points=sobrantes[inicio : inicio + LOTE_BARRIDO]
                ),
                wait=True,
            )
        if sobrantes:
            logger.info(
                "%s: %d puntos que ya no forman parte del documento, borrados",
                privacy.safe_id(doc_id),
                len(sobrantes),
            )
        return len(sobrantes)

    def _ids_del_documento(self, doc_id: str) -> list[str]:
        """Ids de todos los puntos de ``doc_id``, por páginas, sin payload ni vectores."""
        filtro = models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
        )
        ids: list[str] = []
        siguiente: Any = None
        while True:
            lote, siguiente = self._client.scroll(
                collection_name=self._settings.qdrant_collection,
                scroll_filter=filtro,
                limit=LOTE_BARRIDO,
                offset=siguiente,
                with_payload=False,
                with_vectors=False,
            )
            ids.extend(str(punto.id) for punto in lote)
            if siguiente is None or not lote:
                return ids
