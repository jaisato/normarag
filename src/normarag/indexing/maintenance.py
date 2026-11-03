"""Mantenimiento en sitio de una colección ya indexada, sin reingerir ni reembeber.

:func:`renumber_order` deja el ``orden`` de cada documento en 0, 1, 2… sin
huecos. La ingesta numera así desde que la deduplicación renumera los
fragmentos que sobreviven; lo indexado antes conserva el hueco que dejaba cada
descarte. ``GET /documents/{doc_id}`` pagina igual de bien con huecos, pero
necesita unos pocos conteos más por página para situar sus bordes, y un
``orden`` anómalo (repetidos, negativos, números escritos como texto, sin
``orden``) la manda al barrido acotado. Reingerir con ``--force`` también lo
arregla, pero vuelve a descargar, trocear y embeber cada documento; esto solo
reescribe la clave ``orden`` de los puntos que la tienen mal.

CLI: ``python -m normarag.ingestion.run --renumber-order [--doc-id ID]... [--apply]``
(en seco salvo con ``--apply``).

No conviene lanzarla mientras se ingiere el mismo documento: la ingesta escribe
su propio ``orden`` y el de la renumeración sale de lo leído antes, así que el
documento podría quedar con una mezcla de los dos. Si coinciden, se arregla
reingiriendo ese documento con ``--force``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from qdrant_client import models

from normarag import privacy
from normarag.retrieval.hybrid import clave_de_orden

logger = logging.getLogger("normarag.indexing.maintenance")

#: Puntos por página al recorrer la colección o un documento: solo un par de
#: claves del payload, sin vectores.
LOTE_LECTURA = 1000
#: Operaciones ``set_payload`` por petición ``batch_update_points``.
LOTE_ESCRITURA = 500


@dataclass(slots=True)
class RenumberReport:
    """Resumen de una renumeración de ``orden``, en seco o aplicada.

    En seco (``dry_run``), ``*_changed`` y ``changes`` cuentan lo que cambiaría.
    """

    dry_run: bool
    documents: int = 0
    points: int = 0
    documents_changed: int = 0
    points_changed: int = 0
    #: Por documento, cuántos de sus puntos cambian de ``orden``.
    changes: dict[str, int] = field(default_factory=dict)
    #: Documentos pedidos (``--doc-id``) sin ningún punto en la colección.
    missing_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        """El informe tal como lo imprime el CLI (ids completos)."""
        return {
            "dry_run": self.dry_run,
            "documents": self.documents,
            "points": self.points,
            "documents_changed": self.documents_changed,
            "points_changed": self.points_changed,
            "changes": dict(self.changes),
            "missing_ids": list(self.missing_ids),
        }

    def for_log(self) -> dict[str, object]:
        """El informe tal como puede salir en un log: los ids locales, sin nombre."""
        informe = self.as_dict()
        informe["changes"] = {privacy.safe_id(d): n for d, n in self.changes.items()}
        informe["missing_ids"] = [privacy.safe_id(d) for d in self.missing_ids]
        return informe


def renumber_order(
    client: Any,
    collection: str,
    *,
    doc_ids: Iterable[str] | None = None,
    apply: bool = False,
) -> RenumberReport:
    """Renumera ``orden`` a 0..n-1 en cada documento, sin cambiar el orden de nada.

    Por documento: lee de sus puntos solo ``orden`` y ``parent_id`` (sin
    vectores), los ordena como los pagina la API (:func:`clave_de_orden`:
    ``orden``, ``parent_id`` e id, con los ``orden`` ausentes o no numéricos al
    final) y da a cada uno su posición. Solo se escribe la clave ``orden``
    (``set_payload``, el resto del payload y los vectores no se tocan), solo en
    los puntos cuyo valor cambia y siempre como entero, el tipo de su índice.
    Lo que ya está bien no se reescribe: una segunda pasada no cambia nada.

    Las escrituras van de la primera posición a la última, en lotes de
    ``LOTE_ESCRITURA``. En el caso normal (solo huecos, cada valor nuevo menor
    o igual que el que tenía), cada estado intermedio conserva el orden del
    documento: la API puede seguir paginándolo mientras tanto.

    Args:
        doc_ids: documentos a renumerar; ``None``, todos los de la colección.
        apply: escribe los cambios. Sin él, solo los cuenta (en seco).
    """
    informe = RenumberReport(dry_run=not apply)
    if doc_ids is None:
        documentos = _documentos(client, collection)
    else:
        documentos = list(dict.fromkeys(d.strip() for d in doc_ids if d.strip()))
    for doc_id in documentos:
        puntos = _claves_del_documento(client, collection, doc_id)
        if not puntos:
            informe.missing_ids.append(doc_id)
            continue
        cambios = _cambios(puntos)
        informe.documents += 1
        informe.points += len(puntos)
        if not cambios:
            continue
        informe.documents_changed += 1
        informe.points_changed += len(cambios)
        informe.changes[doc_id] = len(cambios)
        if apply:
            _escribir(client, collection, cambios)
        logger.info(
            "%s: %d de %d fragmentos %s de orden",
            privacy.safe_id(doc_id),
            len(cambios),
            len(puntos),
            "cambian" if apply else "cambiarían (en seco)",
        )
    logger.info(
        "Renumeración de orden %s: %s",
        "aplicada" if apply else "en seco",
        informe.for_log(),
    )
    return informe


def _documentos(client: Any, collection: str) -> list[str]:
    """Los ``doc_id`` de la colección, ordenados (una pasada leyendo solo esa clave)."""
    vistos: set[str] = set()
    siguiente: Any = None
    while True:
        lote, siguiente = client.scroll(
            collection_name=collection,
            limit=LOTE_LECTURA,
            offset=siguiente,
            with_payload=models.PayloadSelectorInclude(include=["doc_id"]),
            with_vectors=False,
        )
        for punto in lote:
            doc_id = (punto.payload or {}).get("doc_id")
            if isinstance(doc_id, str) and doc_id:
                vistos.add(doc_id)
        if siguiente is None or not lote:
            return sorted(vistos)


#: (clave de orden, id del punto, ``orden`` que tiene ahora).
_Punto = tuple[tuple[int, str, str], Any, Any]


def _claves_del_documento(client: Any, collection: str, doc_id: str) -> list[_Punto]:
    """Clave de orden, id y ``orden`` actual de cada punto de ``doc_id``."""
    filtro = models.Filter(
        must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
    )
    puntos: list[_Punto] = []
    siguiente: Any = None
    while True:
        lote, siguiente = client.scroll(
            collection_name=collection,
            scroll_filter=filtro,
            limit=LOTE_LECTURA,
            offset=siguiente,
            with_payload=models.PayloadSelectorInclude(include=["orden", "parent_id"]),
            with_vectors=False,
        )
        for punto in lote:
            payload = punto.payload or {}
            puntos.append((clave_de_orden(payload, punto.id), punto.id, payload.get("orden")))
        if siguiente is None or not lote:
            return puntos


def _cambios(puntos: list[_Punto]) -> list[tuple[Any, int]]:
    """(id, ``orden`` nuevo) de los puntos cuyo valor cambia, por posición creciente.

    Cambia todo lo que no sea ya el entero de su posición: un hueco, un
    repetido, un decimal, un booleano, un texto, un nulo o la clave ausente.
    """
    ordenados = sorted(puntos, key=lambda punto: punto[0])
    return [
        (punto_id, posicion)
        for posicion, (_, punto_id, actual) in enumerate(ordenados)
        if type(actual) is not int or actual != posicion
    ]


def _escribir(client: Any, collection: str, cambios: list[tuple[Any, int]]) -> None:
    """``set_payload`` de ``orden`` punto a punto, en lotes y en el orden recibido."""
    for inicio in range(0, len(cambios), LOTE_ESCRITURA):
        client.batch_update_points(
            collection_name=collection,
            update_operations=[
                models.SetPayloadOperation(
                    set_payload=models.SetPayload(payload={"orden": nuevo}, points=[punto_id])
                )
                for punto_id, nuevo in cambios[inicio : inicio + LOTE_ESCRITURA]
            ],
            wait=True,
        )
