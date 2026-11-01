"""Filtros de payload para la búsqueda en Qdrant."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # Evita importar qdrant en módulos que solo usan el dataclass.
    from qdrant_client import models


@dataclass(slots=True)
class RetrievalFilters:
    """Filtros soportados en /search y /ask (todos opcionales, se combinan en AND)."""

    fuente: str | None = None  #: "boe" | "arxiv" | "local"
    tipo_norma: str | None = None  #: "legislacion" | "articulo_cientifico" | "documento"
    rango: str | None = None  #: "Ley", "Real Decreto"...
    doc_id: str | None = None  #: Identificador exacto (p. ej. "BOE-A-2015-10565")
    fecha_desde: str | None = None  #: ISO AAAA-MM-DD (inclusive)
    fecha_hasta: str | None = None  #: ISO AAAA-MM-DD (inclusive)


def _date_to_int(iso_date: str) -> int:
    digits = iso_date.replace("-", "")
    if not (digits.isdigit() and len(digits) == 8):
        raise ValueError(f"Fecha inválida (esperado AAAA-MM-DD): {iso_date!r}")
    return int(digits)


def build_qdrant_filter(filters: RetrievalFilters | None) -> models.Filter | None:
    """Traduce :class:`RetrievalFilters` a un ``models.Filter`` de Qdrant."""
    if filters is None:
        return None
    from qdrant_client import models

    must: list[models.Condition] = []
    for key, value in (
        ("fuente", filters.fuente),
        ("tipo_norma", filters.tipo_norma),
        ("rango", filters.rango),
        ("doc_id", filters.doc_id),
    ):
        if value:
            must.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
    if filters.fecha_desde or filters.fecha_hasta:
        # Las fechas desconocidas se indexan como 0. Un filtro que solo acota por
        # arriba ("hasta 2020") las incluía todas, porque 0 <= cualquier cota.
        # El límite inferior por defecto las excluye.
        must.append(
            models.FieldCondition(
                key="fecha_publicacion",
                range=models.Range(
                    gte=_date_to_int(filters.fecha_desde) if filters.fecha_desde else 1,
                    lte=_date_to_int(filters.fecha_hasta) if filters.fecha_hasta else None,
                ),
            )
        )
    return models.Filter(must=must) if must else None
