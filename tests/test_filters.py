"""Tests de la traducción de filtros de la API a filtros de Qdrant."""

from __future__ import annotations

import pytest
from qdrant_client import models

from normarag.retrieval.filters import RetrievalFilters, build_qdrant_filter


def _conditions(filters: RetrievalFilters) -> list[models.FieldCondition]:
    built = build_qdrant_filter(filters)
    assert built is not None
    return list(built.must or [])


def test_sin_filtros_no_hay_filtro() -> None:
    assert build_qdrant_filter(None) is None
    assert build_qdrant_filter(RetrievalFilters()) is None


def test_campos_keyword_se_combinan_en_and() -> None:
    conditions = _conditions(
        RetrievalFilters(
            fuente="boe", tipo_norma="legislacion", rango="Ley", doc_id="BOE-A-2015-10565"
        )
    )
    assert [c.key for c in conditions] == ["fuente", "tipo_norma", "rango", "doc_id"]
    assert all(isinstance(c.match, models.MatchValue) for c in conditions)


def test_rango_de_fechas_se_traduce_a_enteros() -> None:
    """Las fechas se indexan como AAAAMMDD para poder filtrar por rango."""
    conditions = _conditions(
        RetrievalFilters(fecha_desde="2015-01-01", fecha_hasta="2020-12-31")
    )
    assert conditions[0].key == "fecha_publicacion"
    assert conditions[0].range.gte == 20150101
    assert conditions[0].range.lte == 20201231


def test_solo_fecha_hasta_excluye_las_fechas_desconocidas() -> None:
    """Regresión: las fechas desconocidas se indexan como 0.

    Un filtro que solo acota por arriba ("hasta 2020") las incluía todas, porque
    0 <= cualquier cota superior. El límite inferior por defecto las descarta.
    """
    conditions = _conditions(RetrievalFilters(fecha_hasta="2020-12-31"))
    assert conditions[0].range.gte == 1
    assert conditions[0].range.lte == 20201231


def test_solo_fecha_desde() -> None:
    conditions = _conditions(RetrievalFilters(fecha_desde="2015-01-01"))
    assert conditions[0].range.gte == 20150101
    assert conditions[0].range.lte is None


def test_fecha_malformada_es_error_de_valor() -> None:
    """La validación real vive en el esquema de la API (422); aquí es la red de seguridad."""
    with pytest.raises(ValueError, match="Fecha inválida"):
        build_qdrant_filter(RetrievalFilters(fecha_desde="ayer"))
