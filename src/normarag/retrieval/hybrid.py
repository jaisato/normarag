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

from normarag import privacy
from normarag.config import Settings
from normarag.observability import observe_span
from normarag.retrieval.filters import RetrievalFilters, build_qdrant_filter
from normarag.retrieval.rerank import CrossEncoderReranker

logger = logging.getLogger("normarag.retrieval.hybrid")


@dataclass(slots=True)
class RetrievedChunk:
    """Resultado de recuperación: id del punto, score y payload completo."""

    id: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)


#: Fragmentos de un documento que ``get_document_page`` inspecciona como mucho
#: por petición. El ``scroll`` de Qdrant devuelve los puntos sin ordenar (ordenar
#: por ``orden`` en el servidor exigiría un índice de payload numérico que la
#: colección no tiene y una paginación por valor, no por ``offset``), así que
#: cada página obliga a leer las claves de orden de todo el documento: el tope
#: acota lo que puede costar una petición a un endpoint público (30/min por
#: IP). Por encima del tope la página se sirve con ``truncated=True`` y los
#: fragmentos que quedaron sin leer no son alcanzables con ``offset``.
MAX_FRAGMENTOS_DOCUMENTO = 5000
#: Puntos por llamada al ``scroll`` de claves.
_LOTE_SCROLL = 256


@dataclass(slots=True)
class DocumentPage:
    """Página de fragmentos de un documento (``GET /documents/{doc_id}``).

    ``cabecera`` es el payload de un fragmento del documento (el primero de la
    página o, si la página está vacía, el primero del documento): de ahí salen
    título, URL oficial y fecha. Solo es ``None`` si ningún punto lleva ese
    ``doc_id``, que es lo que distingue una página fuera de rango de un
    documento que no está indexado.
    """

    chunks: list[RetrievedChunk] = field(default_factory=list)
    truncated: bool = False
    cabecera: dict[str, Any] | None = None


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

    def _ensure_client(self) -> None:
        if self._client is None:
            from normarag.indexing.collection import get_client

            self._client = get_client(self._settings)

    def _ensure_ready(self) -> None:
        self._ensure_client()
        if self._embedder is None:
            from normarag.indexing.embedder import build_embedder

            self._embedder = build_embedder(self._settings)

    def warmup(self) -> None:
        """Construye el cliente y carga embeddings y reranker de antemano.

        Lo llama el arranque de la API con ``NORMARAG_PRELOAD_MODELS=true``: la
        primera consulta deja de pagar la carga de los modelos (decenas de
        segundos en CPU) y el proceso no acepta tráfico hasta tenerlos.
        """
        self._ensure_ready()
        warm = getattr(self._embedder, "warmup", None)
        if callable(warm):
            warm()
        self._reranker.warmup()

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: RetrievalFilters | None = None,
        expand_parents: bool = False,
    ) -> tuple[list[RetrievedChunk], bool]:
        """Ejecuta la búsqueda híbrida.

        Args:
            expand_parents: sustituye cada fragmento por su artículo completo
                (parent-document expansion). Lo usa ``/ask``, donde lo que
                importa es la calidad de la respuesta; ``/search`` lo deja en
                False porque devuelve lo que hay indexado, con sus scores.

        Returns:
            Tupla (chunks ordenados, ¿se aplicó el reranker?).
        """
        self._ensure_ready()
        top_k = top_k or self._settings.top_k
        qdrant_filter = build_qdrant_filter(filters)

        # Cada etapa es un span hijo de la recuperación de la API y una serie del
        # histograma normarag_span_seconds: así se ve dónde está el cuello
        # (embeddings + Qdrant, el cross-encoder o la consulta de hermanos).
        # Ninguna lleva texto: la consulta ya va, como longitud y huella, en el
        # span de la API.
        variantes_activas = self._settings.multi_query_variants > 0
        descomponer = self._settings.query_decomposition_enabled and variantes_activas
        reformular = self._settings.multi_query_enabled and variantes_activas
        with observe_span(
            "candidates", decomposition=descomponer, multi_query=reformular and not descomponer
        ) as span:
            if descomponer:
                candidates = self._search_multi_query(
                    query, qdrant_filter, top_k, mode="decompose"
                )
            elif reformular:
                candidates = self._search_multi_query(query, qdrant_filter, top_k)
            else:
                candidates = self._search_single(query, qdrant_filter, top_k)
            span.set(candidates=len(candidates))

        logger.debug("%d candidatos tras la fusión RRF", len(candidates))

        # Con el tope de diversidad, el reranker devuelve un pool mayor para que
        # la selección final tenga de dónde elegir artículos distintos.
        max_per_parent = self._settings.max_fragments_per_parent
        pool = top_k if max_per_parent <= 0 else min(len(candidates), top_k * 4)
        with observe_span("rerank", candidates=len(candidates)) as span:
            chunks, reranked = self._reranker.rerank(query, candidates, max(top_k, pool))
            span.set(reranked=reranked, results=len(chunks))
        if max_per_parent > 0:
            from normarag.retrieval.diversity import diversify_by_parent

            chunks = diversify_by_parent(chunks, top_k, max_per_parent)
        else:
            chunks = chunks[:top_k]

        if expand_parents and self._settings.parent_expansion_enabled:
            from normarag.retrieval.expansion import expand_to_parents

            with observe_span("parent_expansion", fragments=len(chunks)) as span:
                chunks = expand_to_parents(chunks, self._client, self._settings)
                span.set(
                    results=len(chunks),
                    expanded=sum(1 for c in chunks if c.payload.get("expandido")),
                )
        return chunks, reranked

    def _search_single(self, query: str, qdrant_filter: Any, top_k: int) -> list[RetrievedChunk]:
        """Una consulta: prefetch por rama y fusión RRF en Qdrant.

        Las ramas se pueden desactivar por configuración. No es un capricho: es
        lo que hace reproducibles las filas "denso solo" y "disperso solo" de la
        tabla de ablations, que antes había que montar a mano.

        Nota: la fusión RRF de Qdrant no admite pesos por rama. Ponderar de
        verdad exigiría fusionar en cliente y perder la fusión en servidor, así
        que aquí las ramas se activan o se desactivan, sin medias tintas.
        """
        from qdrant_client import models

        prefetch_limit = self._settings.prefetch_limit
        dense, sparse = self._embedder.embed_query(query)
        prefetch = []
        if self._settings.dense_enabled:
            prefetch.append(
                models.Prefetch(
                    query=dense, using="dense", limit=prefetch_limit, filter=qdrant_filter
                )
            )
        if self._settings.sparse_enabled:
            prefetch.append(
                models.Prefetch(
                    query=models.SparseVector(indices=sparse.indices, values=sparse.values),
                    using="sparse",
                    limit=prefetch_limit,
                    filter=qdrant_filter,
                )
            )
        if not prefetch:
            raise ValueError(
                "Ninguna rama de búsqueda activa: habilita NORMARAG_DENSE_ENABLED "
                "o NORMARAG_SPARSE_ENABLED"
            )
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
        return [
            RetrievedChunk(id=str(p.id), score=float(p.score), payload=dict(p.payload or {}))
            for p in response.points
        ]

    def _search_multi_query(
        self, query: str, qdrant_filter: Any, top_k: int, *, mode: str = "reformulate"
    ) -> list[RetrievedChunk]:
        """Busca con varias formulaciones y fusiona los rankings por RRF.

        Cada formulación se resuelve con la misma búsqueda híbrida de siempre, y
        los rankings resultantes se fusionan por rango: los scores de consultas
        distintas no son comparables entre sí.
        """
        from normarag.retrieval.expansion_query import fuse_variant_rankings, generate_variants

        variantes = generate_variants(query, self._settings, mode=mode)
        if len(variantes) <= 1:
            return self._search_single(query, qdrant_filter, top_k)

        por_id: dict[str, RetrievedChunk] = {}
        rankings: list[list[str]] = []
        for variante in variantes:
            try:
                resultados = self._search_single(variante, qdrant_filter, top_k)
            except Exception as exc:  # noqa: BLE001 - una formulación no invalida las demás
                # El error de Qdrant o del embebedor puede repetir la consulta
                # (o la formulación, que sale de ella): la traza va saneada.
                privacy.log_exception(
                    logger,
                    "Fallo al buscar la formulación alternativa",
                    exc,
                    level=logging.WARNING,
                    secrets=[query, variante],
                )
                continue
            rankings.append([c.id for c in resultados])
            for chunk in resultados:
                por_id.setdefault(chunk.id, chunk)

        if not rankings:
            return self._search_single(query, qdrant_filter, top_k)

        fusionados = fuse_variant_rankings(rankings)
        logger.debug(
            "Multi-query: %d formulaciones -> %d candidatos únicos",
            len(rankings),
            len(fusionados),
        )
        return [por_id[i] for i in fusionados if i in por_id]

    def get_document_page(self, doc_id: str, *, limit: int = 100, offset: int = 0) -> DocumentPage:
        """Página de fragmentos de un ``doc_id`` ordenados por ``orden``.

        Dos pasadas: el ``scroll`` paginado trae solo las claves de orden
        (``orden``, ``parent_id``) de los puntos del documento, hasta
        ``MAX_FRAGMENTOS_DOCUMENTO``, y, una vez ordenadas y recortadas a la
        página, ``retrieve`` trae el payload completo solo de esa página. Antes
        cada página de una norma larga (miles de fragmentos) descargaba y
        ordenaba el texto de todos ellos, sin tope. Si el documento supera el
        tope, la página sale de los primeros ``MAX_FRAGMENTOS_DOCUMENTO`` puntos
        leídos y ``truncated`` lo señala.

        No necesita embeddings: solo el cliente Qdrant (antes ``_ensure_ready``
        cargaba también el modelo de embeddings para una consulta por id).
        """
        self._ensure_client()
        from qdrant_client import models

        scroll_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchValue(value=doc_id),
                )
            ]
        )
        claves: list[tuple[int, str, str]] = []
        next_offset = None
        truncated = False
        while True:
            restantes = MAX_FRAGMENTOS_DOCUMENTO - len(claves)
            if restantes <= 0:
                # Quedan puntos por leer (si no, el bucle habría terminado en la
                # vuelta anterior) y ya se ha llegado al tope: listado incompleto.
                truncated = True
                break
            lote, next_offset = self._client.scroll(
                collection_name=self._settings.qdrant_collection,
                scroll_filter=scroll_filter,
                limit=min(_LOTE_SCROLL, restantes),
                offset=next_offset,
                with_payload=models.PayloadSelectorInclude(include=["orden", "parent_id"]),
                with_vectors=False,
            )
            for punto in lote:
                payload = punto.payload or {}
                claves.append(
                    (_orden(payload.get("orden")), str(payload.get("parent_id", "")), str(punto.id))
                )
            if next_offset is None or not lote:
                break
        if not claves:
            return DocumentPage()
        claves.sort()
        start = max(0, offset)
        pagina = [punto_id for _, _, punto_id in claves[start : start + max(1, limit)]]
        # Con la página vacía (``offset`` más allá del final) la cabecera sale del
        # primer fragmento del documento: así el que llama distingue ese caso de
        # un documento que no está indexado.
        ids = pagina or [claves[0][2]]
        puntos = self._client.retrieve(
            collection_name=self._settings.qdrant_collection,
            ids=ids,
            with_payload=True,
            with_vectors=False,
        )
        por_id = {str(p.id): dict(p.payload or {}) for p in puntos}
        chunks = [
            RetrievedChunk(id=punto_id, score=1.0, payload=por_id[punto_id])
            for punto_id in pagina
            if punto_id in por_id
        ]
        cabecera = chunks[0].payload if chunks else por_id.get(ids[0])
        return DocumentPage(chunks=chunks, truncated=truncated, cabecera=cabecera)

    def get_document_chunks(
        self, doc_id: str, *, limit: int = 100, offset: int = 0
    ) -> list[RetrievedChunk]:
        """Fragmentos de la página de ``get_document_page``, sin los metadatos de paginación."""
        return self.get_document_page(doc_id, limit=limit, offset=offset).chunks


def _orden(valor: Any) -> int:
    """``orden`` del payload como entero; uno ausente o corrupto va al final.

    ``int()`` directo convertía un payload con ``orden`` no numérico (o nulo)
    en un 500 de ``GET /documents/{doc_id}``.
    """
    if isinstance(valor, bool):
        return _ORDEN_DESCONOCIDO
    try:
        return int(valor)
    except (TypeError, ValueError, OverflowError):
        return _ORDEN_DESCONOCIDO


_ORDEN_DESCONOCIDO = 2**62
