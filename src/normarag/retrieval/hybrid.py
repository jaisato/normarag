"""Retriever híbrido: prefetch denso + sparse con fusión RRF en Qdrant.

Pipeline de consulta: embeddings de la consulta (denso + sparse) -> Query API
de Qdrant con dos ``prefetch`` (uno por rama, ambos con los filtros de payload)
-> fusión RRF en el servidor -> reranking cross-encoder top-50 -> top-8.

TODO(jairo): multi-query expansion (3 reformulaciones) y HyDE como flags de
configuración, cada uno con su fila en la tabla de ablations del README.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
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


#: Tope de seguridad de los dos caminos que leen claves de orden de muchos
#: fragmentos de una vez: la cola de fragmentos sin ``orden`` numérico (ausente,
#: nulo o texto, que van al final del documento) y el barrido de respaldo para
#: un ``orden`` anómalo (ver ``HybridRetriever.get_document_page``). Una página
#: normal no lo toca: lee solo sus propios fragmentos, esté donde esté.
MAX_FRAGMENTOS_DOCUMENTO = 5000
#: Puntos por llamada al ``scroll`` de claves (cola y barrido).
_LOTE_SCROLL = 256
#: Conteos como mucho para situar un borde de página entre los huecos de
#: ``orden`` (galope y bisección: unos 40 para un hueco de un millón de
#: valores). Si no basta, el orden se trata como anómalo.
_MAX_CONTEOS_BORDE = 64


@dataclass(slots=True)
class DocumentPage:
    """Página de fragmentos de un documento (``GET /documents/{doc_id}``).

    ``total`` es el número de fragmentos indexados del documento (``count``
    exacto) y ``cabecera`` el payload de uno de ellos (el primero de la página
    o, si la página está vacía, el primero del documento): de ahí salen título,
    URL oficial y fecha. Solo es ``None`` si ningún punto lleva ese ``doc_id``,
    que es lo que distingue una página fuera de rango de un documento que no
    está indexado. ``truncated`` solo se activa en el barrido de respaldo,
    cuando el documento supera ``MAX_FRAGMENTOS_DOCUMENTO``.
    """

    chunks: list[RetrievedChunk] = field(default_factory=list)
    truncated: bool = False
    cabecera: dict[str, Any] | None = None
    total: int = 0


class _OrdenAnomalo(Exception):
    """El ``orden`` del documento no permite paginar por rangos de valores."""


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
        """Página de fragmentos de un ``doc_id`` en el orden del documento.

        Las posiciones son las de la ordenación por (``orden``, ``parent_id``,
        id), con los fragmentos de ``orden`` ausente o no numérico al final.
        Se resuelven con filtros sobre ``orden`` en Qdrant, sin leer el
        documento entero, así que cualquier página cuesta lo mismo:

        1. ``count`` exacto del documento: ``total`` (0: no está indexado).
        2. Las claves de la cola sin ``orden`` numérico (normalmente vacía).
        3. Los bordes de la página en valores de ``orden``: la posición ``p`` es
           el valor ``v`` con ``count(0 <= orden < v) == p``. La ingesta numera
           los fragmentos 0, 1, 2… sin huecos (renumera tras deduplicar), así
           que ``v == p`` y basta un conteo. Lo indexado antes conserva los
           huecos que dejaba la deduplicación, y cuesta unos pocos conteos más
           (``_valor_en_posicion``), hasta que se reingiere o se renumera en
           sitio sin reembeber nada (``python -m normarag.ingestion.run
           --renumber-order --apply``, :mod:`normarag.indexing.maintenance`).
        4. Un ``scroll`` de ``desde <= orden < hasta`` con el payload completo:
           solo los fragmentos de la página.

        Vale para colecciones ya desplegadas sin reindexar: Qdrant filtra por
        ``orden`` sin índice de payload (dentro de los puntos del ``doc_id``, que
        sí lo tiene) y usa el índice entero que ``ensure_collection`` crea ahora.

        Si el ``orden`` no encaja (repetidos de una versión anterior sin barrer
        justo en el borde de la página, negativos, números escritos como texto,
        una cola mayor que ``MAX_FRAGMENTOS_DOCUMENTO``), la página sale del
        barrido de claves de antes, acotado a ese tope; ``truncated`` avisa si
        quedó documento sin leer. No necesita embeddings: solo el cliente Qdrant.
        """
        self._ensure_client()
        limit = max(1, limit)
        offset = max(0, offset)
        documento = _condicion_documento(doc_id)
        total = self._contar([documento])
        if total == 0:
            return DocumentPage()
        try:
            return self._pagina_por_rangos(documento, total, limit, offset)
        except _OrdenAnomalo as motivo:
            logger.warning(
                "Orden anómalo en %s (%s): la página sale del barrido acotado",
                privacy.safe_id(doc_id),
                motivo,
            )
            return self._pagina_por_barrido(documento, total, limit, offset)

    def get_document_chunks(
        self, doc_id: str, *, limit: int = 100, offset: int = 0
    ) -> list[RetrievedChunk]:
        """Fragmentos de la página de ``get_document_page``, sin los metadatos de paginación."""
        return self.get_document_page(doc_id, limit=limit, offset=offset).chunks

    def _pagina_por_rangos(
        self, documento: Any, total: int, limit: int, offset: int
    ) -> DocumentPage:
        """La página con rangos de ``orden``: bloque numérico y, detrás, la cola."""
        cola = self._cola_sin_orden(documento)
        bloque = total - len(cola)
        fin = offset + limit
        chunks: list[RetrievedChunk] = []
        if offset < bloque:
            chunks = self._tramo_del_bloque(documento, offset, min(fin, bloque))
        if fin > bloque:
            chunks += self._recuperar(
                [clave[2] for clave in cola[max(0, offset - bloque) : fin - bloque]]
            )
        cabecera: dict[str, Any] | None
        if chunks:
            cabecera = chunks[0].payload
        elif bloque > 0:
            cabecera = self._tramo_del_bloque(documento, 0, 1)[0].payload
        else:
            primero = self._recuperar([clave[2] for clave in cola[:1]])
            cabecera = primero[0].payload if primero else None
        return DocumentPage(chunks=chunks, cabecera=cabecera, total=total)

    def _cola_sin_orden(self, documento: Any) -> list[tuple[int, str, str]]:
        """Claves ordenadas de los fragmentos sin ``orden`` numérico ``>= 0``.

        Son los que van al final del documento (``orden`` ausente, nulo, texto o
        booleano). Un negativo o un número escrito como texto se ordenaría antes
        que ellos, entre los numéricos: eso, o una cola mayor que el tope, es un
        orden anómalo.
        """
        from qdrant_client import models

        claves = self._claves(
            models.Filter(must=[documento], must_not=[_rango_orden(0)]),
            tope=MAX_FRAGMENTOS_DOCUMENTO + 1,
        )
        if len(claves) > MAX_FRAGMENTOS_DOCUMENTO:
            raise _OrdenAnomalo("demasiados fragmentos sin orden numérico")
        if any(clave[0] != _ORDEN_DESCONOCIDO for clave in claves):
            raise _OrdenAnomalo("orden negativo o numérico escrito como texto")
        claves.sort()
        return claves

    def _tramo_del_bloque(self, documento: Any, inicio: int, fin: int) -> list[RetrievedChunk]:
        """Fragmentos de ``orden`` numérico en las posiciones ``[inicio, fin)``, en orden.

        Lo normal (sin huecos dentro de la página) es un único ``scroll`` de la
        ventana ``[desde, desde + cuantos)``. Si trae otro número de fragmentos
        (huecos, o repetidos que no caben), se sitúa también el borde final y se
        pide de nuevo la página: como mucho el doble de la página, nunca el
        documento.
        """
        cuantos = fin - inicio
        desde = self._valor_en_posicion(documento, inicio, inicio)
        puntos = self._puntos_entre(documento, desde, desde + cuantos, cuantos)
        if len(puntos) != cuantos:
            hasta = self._valor_en_posicion(documento, fin, desde + cuantos, piso=desde)
            puntos = self._puntos_entre(documento, desde, hasta, cuantos)
            if len(puntos) != cuantos:
                raise _OrdenAnomalo("la página no tiene los fragmentos que dan los conteos")
        chunks = [
            RetrievedChunk(id=str(p.id), score=1.0, payload=dict(p.payload or {})) for p in puntos
        ]
        chunks.sort(key=_clave_chunk)
        return chunks

    def _valor_en_posicion(
        self, documento: Any, posicion: int, desde: int, *, piso: int = 0
    ) -> int:
        """Un valor ``v`` de ``orden`` con ``F(v) == posicion``: un borde de página.

        ``F(v)`` es el número de fragmentos con ``0 <= orden < v``. Con
        ``F(desde) == inicio`` y ``F(hasta) == fin``, el rango ``desde <= orden <
        hasta`` selecciona justo las posiciones ``[inicio, fin)``. Se prueba
        primero ``desde`` (sin huecos ni repetidos, ``F(p) == p``: un conteo). Si
        se queda corto (huecos), galope con saltos que doblan hasta pasarse; si
        se pasa (repetidos antes de ``desde``), el borde está entre ``piso``
        (con ``F(piso) < posicion``) y ``desde``. Después, bisección. Si ningún
        valor da justo ``posicion`` (un grupo de repetidos a caballo del borde),
        el orden es anómalo.
        """
        conteos = 0

        def bajo(valor: int) -> int:
            nonlocal conteos
            if valor <= 0:
                return 0
            conteos += 1
            if conteos > _MAX_CONTEOS_BORDE:
                raise _OrdenAnomalo("demasiados conteos para situar la página")
            return self._contar([documento, _rango_orden(0, valor)])

        en_desde = bajo(desde)
        if en_desde == posicion:
            return desde
        if en_desde > posicion:
            corto, largo, en_largo = piso, desde, en_desde
        else:
            corto, salto = desde, posicion - en_desde
            while True:
                largo = corto + salto
                en_largo = bajo(largo)
                if en_largo >= posicion:
                    break
                corto, salto = largo, salto * 2
        # Bisección con F(corto) < posicion <= F(largo).
        while en_largo > posicion and largo - corto > 1:
            medio = (corto + largo) // 2
            en_medio = bajo(medio)
            if en_medio >= posicion:
                largo, en_largo = medio, en_medio
            else:
                corto = medio
        if en_largo != posicion:
            raise _OrdenAnomalo("valores de orden repetidos en el borde de la página")
        return largo

    def _puntos_entre(self, documento: Any, desde: int, hasta: int, cuantos: int) -> list[Any]:
        """Hasta ``cuantos + 1`` puntos con ``desde <= orden < hasta`` y su payload completo.

        El ``+ 1`` delata una ventana con más fragmentos de los que se esperan.
        """
        from qdrant_client import models

        puntos, _ = self._client.scroll(
            collection_name=self._settings.qdrant_collection,
            scroll_filter=models.Filter(must=[documento, _rango_orden(desde, hasta)]),
            limit=cuantos + 1,
            with_payload=True,
            with_vectors=False,
        )
        return list(puntos)

    def _pagina_por_barrido(
        self, documento: Any, total: int, limit: int, offset: int
    ) -> DocumentPage:
        """Respaldo para un ``orden`` anómalo: ordena en memoria las claves del documento.

        Lee las claves (``orden``, ``parent_id``) de hasta
        ``MAX_FRAGMENTOS_DOCUMENTO`` puntos, las ordena, recorta la página y trae
        con ``retrieve`` el payload solo de ella. Por encima del tope, la página
        sale de los puntos leídos y ``truncated`` lo señala.
        """
        from qdrant_client import models

        claves = self._claves(models.Filter(must=[documento]), tope=MAX_FRAGMENTOS_DOCUMENTO)
        claves.sort()
        chunks = self._recuperar([clave[2] for clave in claves[offset : offset + limit]])
        cabecera: dict[str, Any] | None
        if chunks:
            cabecera = chunks[0].payload
        else:
            primero = self._recuperar([clave[2] for clave in claves[:1]])
            cabecera = primero[0].payload if primero else None
        return DocumentPage(
            chunks=chunks, truncated=total > len(claves), cabecera=cabecera, total=total
        )

    def _claves(self, filtro: Any, *, tope: int) -> list[tuple[int, str, str]]:
        """Claves de orden de hasta ``tope`` puntos de ``filtro``, sin ordenar."""
        from qdrant_client import models

        claves: list[tuple[int, str, str]] = []
        siguiente = None
        while len(claves) < tope:
            lote, siguiente = self._client.scroll(
                collection_name=self._settings.qdrant_collection,
                scroll_filter=filtro,
                limit=min(_LOTE_SCROLL, tope - len(claves)),
                offset=siguiente,
                with_payload=models.PayloadSelectorInclude(include=["orden", "parent_id"]),
                with_vectors=False,
            )
            claves.extend(clave_de_orden(punto.payload or {}, punto.id) for punto in lote)
            if siguiente is None or not lote:
                break
        return claves

    def _recuperar(self, ids: list[str]) -> list[RetrievedChunk]:
        """Payload completo de ``ids``, en ese orden (``retrieve`` no lo garantiza)."""
        if not ids:
            return []
        puntos = self._client.retrieve(
            collection_name=self._settings.qdrant_collection,
            ids=ids,
            with_payload=True,
            with_vectors=False,
        )
        por_id = {str(p.id): dict(p.payload or {}) for p in puntos}
        return [
            RetrievedChunk(id=punto_id, score=1.0, payload=por_id[punto_id])
            for punto_id in ids
            if punto_id in por_id
        ]

    def _contar(self, must: list[Any]) -> int:
        """``count`` exacto de los puntos que cumplen todas las condiciones de ``must``."""
        from qdrant_client import models

        resultado = self._client.count(
            collection_name=self._settings.qdrant_collection,
            count_filter=models.Filter(must=must),
            exact=True,
        )
        return int(resultado.count)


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


def clave_de_orden(payload: Mapping[str, Any], punto_id: Any) -> tuple[int, str, str]:
    """Clave de la ordenación del documento: (``orden``, ``parent_id``, id).

    Un ``orden`` ausente o no numérico va al final (:func:`_orden`). Define las
    posiciones de :meth:`HybridRetriever.get_document_page`, y la renumeración
    en sitio (:mod:`normarag.indexing.maintenance`) numera con ella para no
    mover ningún fragmento.
    """
    return (_orden(payload.get("orden")), str(payload.get("parent_id", "")), str(punto_id))


def _clave_chunk(chunk: RetrievedChunk) -> tuple[int, str, str]:
    """Clave de la ordenación del documento de un fragmento ya leído."""
    return clave_de_orden(chunk.payload, chunk.id)


def _condicion_documento(doc_id: str) -> Any:
    """Condición de Qdrant: los puntos de ``doc_id``."""
    from qdrant_client import models

    return models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))


def _rango_orden(desde: int, hasta: int | None = None) -> Any:
    """Condición de Qdrant ``desde <= orden < hasta`` (sin ``hasta``, ``orden >= desde``).

    Un rango solo casa con valores numéricos: ni texto, ni booleanos, ni nulos.
    """
    from qdrant_client import models

    return models.FieldCondition(key="orden", range=models.Range(gte=desde, lt=hasta))
