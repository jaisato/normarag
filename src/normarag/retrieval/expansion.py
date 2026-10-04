"""Parent-document expansion: del fragmento recuperado al artículo completo.

El chunking parte los artículos largos, así que la recuperación puede devolver
el apartado 3 de un artículo cuando la respuesta necesita también el 1 y el 2.
Los fragmentos pequeños son mejores para *recuperar* (la señal está concentrada)
y peores para *responder* (falta contexto). Esta es la resolución habitual de esa
tensión: se recupera con el hijo y se entrega el padre.

Cómo se obtiene el padre: los hermanos ya están en Qdrant y comparten
``parent_id``, así que basta **una** consulta ``scroll`` con ``MatchAny`` sobre
todos los ``parent_id`` del top-k. Se descartó guardar el texto del artículo
completo en el payload de cada chunk: multiplicaría el almacenamiento por el
número de fragmentos por artículo para evitar una sola consulta.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from normarag import privacy
from normarag.config import Settings
from normarag.retrieval.hybrid import RetrievedChunk

logger = logging.getLogger("normarag.retrieval.expansion")


def _fetch_siblings(
    client: Any, collection: str, parent_ids: list[str], limit: int
) -> dict[str, list[dict[str, Any]]]:
    """Trae todos los fragmentos de los artículos indicados, en una sola consulta."""
    from qdrant_client import models

    puntos, _ = client.scroll(
        collection_name=collection,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="parent_id", match=models.MatchAny(any=parent_ids)
                )
            ]
        ),
        limit=limit,
        with_payload=True,
    )
    por_padre: dict[str, list[dict[str, Any]]] = {}
    for punto in puntos:
        payload = dict(punto.payload or {})
        parent_id = str(payload.get("parent_id", ""))
        if parent_id:
            por_padre.setdefault(parent_id, []).append(payload)
    return por_padre


def _merge_siblings(payloads: list[dict[str, Any]]) -> str:
    """Recompone el texto del artículo a partir de sus fragmentos, en orden."""
    ordenados = sorted(payloads, key=lambda p: int(p.get("orden", 0)))
    vistos: set[str] = set()
    partes: list[str] = []
    for payload in ordenados:
        texto = str(payload.get("texto", "")).strip()
        # Un mismo fragmento puede aparecer repetido si el índice trae residuos:
        # deduplicar evita entregar el mismo párrafo dos veces al LLM.
        if texto and texto not in vistos:
            vistos.add(texto)
            partes.append(texto)
    return "\n".join(partes)


def expand_to_parents(
    chunks: Sequence[RetrievedChunk], client: Any, settings: Settings
) -> list[RetrievedChunk]:
    """Sustituye cada fragmento por su artículo completo cuando merece la pena.

    Reglas:

    * Se colapsan los fragmentos que comparten ``parent_id``: si el top-k trae
      tres trozos del mismo artículo, el resultado es **un** bloque, no tres. Eso
      libera presupuesto de contexto en vez de gastarlo en repetir la cabecera.
    * Se conserva el mejor score y el payload del mejor fragmento, de modo que
      los metadatos de cita (``doc_id``, ``articulo``, ``url_oficial``) siguen
      siendo los correctos.
    * Un artículo que excede ``parent_expansion_max_chars`` no se expande: se deja
      el fragmento original, que es lo que había recuperado el ranking.
    * Cualquier fallo de la consulta degrada a los chunks originales: la
      expansión es una mejora, nunca un motivo para no responder.
    """
    if not chunks:
        return list(chunks)

    # Orden de aparición: es el del ranking y hay que preservarlo.
    orden_padres: list[str] = []
    for chunk in chunks:
        parent_id = str(chunk.payload.get("parent_id", ""))
        if parent_id and parent_id not in orden_padres:
            orden_padres.append(parent_id)
    if not orden_padres:
        return list(chunks)

    try:
        por_padre = _fetch_siblings(
            client,
            settings.qdrant_collection,
            orden_padres,
            settings.parent_expansion_scroll_limit,
        )
    except Exception as exc:  # noqa: BLE001 - la expansión nunca impide responder
        # El error de Qdrant puede repetir el filtro: los ids de los artículos,
        # que en un documento local llevan el nombre del fichero.
        privacy.log_exception(
            logger,
            "No se pudieron recuperar los artículos padre; se usan los fragmentos",
            exc,
            level=logging.WARNING,
            secrets=[*orden_padres, *{padre.split("#", 1)[0] for padre in orden_padres}],
        )
        return list(chunks)

    # Mejor fragmento de cada artículo: los chunks vienen ya ordenados por score.
    mejor: dict[str, RetrievedChunk] = {}
    for chunk in chunks:
        parent_id = str(chunk.payload.get("parent_id", ""))
        if parent_id and parent_id not in mejor:
            mejor[parent_id] = chunk

    expandidos: list[RetrievedChunk] = []
    for parent_id in orden_padres:
        base = mejor[parent_id]
        hermanos = por_padre.get(parent_id, [])
        if len(hermanos) <= 1:
            # Artículo de un solo fragmento: ya está completo.
            expandidos.append(base)
            continue
        texto = _merge_siblings(hermanos)
        if not texto or len(texto) > settings.parent_expansion_max_chars:
            expandidos.append(base)
            continue
        payload = dict(base.payload)
        payload["texto"] = texto
        payload["expandido"] = True
        payload["n_fragmentos"] = len(hermanos)
        expandidos.append(
            RetrievedChunk(id=base.id, score=base.score, payload=payload)
        )

    # Los chunks sin parent_id (no deberían existir, pero el índice puede traer
    # residuos de versiones antiguas del payload) se conservan al final.
    huerfanos = [c for c in chunks if not str(c.payload.get("parent_id", ""))]
    logger.debug(
        "Expansión a padres: %d fragmentos -> %d artículos", len(chunks), len(expandidos)
    )
    return expandidos + huerfanos
