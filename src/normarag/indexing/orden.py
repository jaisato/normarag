"""Orden de los fragmentos de un documento: una sola clave para todos los caminos.

El payload de cada punto lleva ``orden`` (la posición del fragmento en su
documento, que la ingesta numera 0, 1, 2… y ``--renumber-order`` repara en
sitio) y ``parent_id`` (su artículo). La clave (``orden``, ``parent_id``, id del
punto) ordena el documento entero en ``GET /documents/{doc_id}``
(``HybridRetriever.get_document_page``), recompone un artículo con sus
fragmentos en ``/ask`` (``retrieval.expansion``) y numera la renumeración en
sitio (``indexing.maintenance.renumber_order``). Los tres la toman de aquí para
que no puedan discrepar: un ``orden`` ausente o no numérico va al final y
nunca levanta una excepción (``int()`` directo convertía un payload corrupto
en un 500 de la API).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: ``orden`` con el que se ordena un fragmento sin uno numérico: detrás de
#: cualquier posición real.
ORDEN_DESCONOCIDO = 2**62

#: (``orden``, ``parent_id``, id del punto).
ClaveDeOrden = tuple[int, str, str]


def _orden(valor: Any) -> int:
    """``orden`` del payload como entero; uno ausente o corrupto, :data:`ORDEN_DESCONOCIDO`.

    Un booleano no es una posición (``int(True)`` sería 1).
    """
    if isinstance(valor, bool):
        return ORDEN_DESCONOCIDO
    try:
        return int(valor)
    except (TypeError, ValueError, OverflowError):
        return ORDEN_DESCONOCIDO


def clave_de_orden(payload: Mapping[str, Any], punto_id: Any) -> ClaveDeOrden:
    """Clave de la ordenación del documento: (``orden``, ``parent_id``, id).

    Un ``orden`` ausente o no numérico va al final (:func:`_orden`). Define las
    posiciones de ``GET /documents/{doc_id}``, el orden en que ``/ask``
    recompone un artículo y la numeración de ``--renumber-order``, que numera
    con ella para no mover ningún fragmento.
    """
    return (_orden(payload.get("orden")), str(payload.get("parent_id", "")), str(punto_id))
