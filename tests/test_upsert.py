"""Tests del payload y de los ids de punto (lógica pura, sin Qdrant)."""

from __future__ import annotations

from normarag.indexing.upsert import _date_as_int, build_payload, point_id_for_chunk
from normarag.processing.chunker import Chunk


def _chunk(**kwargs) -> Chunk:
    base = {
        "chunk_id": "BOE-A-2015-10565#art-21#c0",
        "doc_id": "BOE-A-2015-10565",
        "parent_id": "BOE-A-2015-10565#art-21",
        "article_label": "Artículo 21",
        "article_heading": "Obligación de resolver",
        "heading_path": ("TÍTULO II",),
        "text": "El plazo máximo será de tres meses.",
        "order": 0,
    }
    base.update(kwargs)
    return Chunk(**base)  # type: ignore[arg-type]


def _payload(chunk: Chunk, **kwargs) -> dict:
    base = {
        "fuente": "boe",
        "tipo_norma": "legislacion",
        "rango": "Ley",
        "titulo_norma": "Ley 39/2015",
        "fecha_publicacion": "2015-10-02",
        "url_oficial": "https://www.boe.es/diario_boe/txt.php?id=BOE-A-2015-10565",
    }
    base.update(kwargs)
    return build_payload(chunk, **base)  # type: ignore[arg-type]


def test_point_id_es_determinista() -> None:
    """El id es un UUID v5 del chunk_id: reindexar sobrescribe, no duplica."""
    assert point_id_for_chunk("a#b#c0") == point_id_for_chunk("a#b#c0")
    assert point_id_for_chunk("a#b#c0") != point_id_for_chunk("a#b#c1")


def test_fecha_como_entero_para_filtrar_por_rango() -> None:
    assert _date_as_int("2015-10-02") == 20151002
    assert _date_as_int("") == 0
    assert _date_as_int("fecha rara") == 0


def test_el_payload_guarda_el_cuerpo_limpio() -> None:
    """Regresión: el payload almacenaba el texto con la cabecera contextual.

    Ese campo lo consumen el cliente, el cross-encoder y el prompt: con cabecera,
    la identidad de la norma se duplicaba en cada bloque del contexto.
    """
    chunk = _chunk(indexed_text="Norma: Ley 39/2015 (...).\n\nEl plazo máximo será de tres meses.")
    payload = _payload(chunk)
    assert payload["texto"] == "El plazo máximo será de tres meses."
    assert not str(payload["texto"]).startswith("Norma:")
    # Pero lo que se vectoriza sí lleva la cabecera.
    assert chunk.embedding_text.startswith("Norma:")


def test_el_payload_sella_la_version_del_documento() -> None:
    """El sello es lo que permite barrer los chunks de versiones anteriores."""
    payload = _payload(_chunk(), doc_sha256="abc123")
    assert payload["doc_sha256"] == "abc123"


def test_campos_citables_y_filtrables() -> None:
    payload = _payload(_chunk())
    assert payload["doc_id"] == "BOE-A-2015-10565"
    assert payload["parent_id"] == "BOE-A-2015-10565#art-21"
    assert payload["articulo"] == "Artículo 21"
    assert payload["rubrica"] == "Obligación de resolver"
    assert payload["fuente"] == "boe"
    assert payload["fecha_publicacion"] == 20151002
    assert payload["fecha_publicacion_iso"] == "2015-10-02"
    assert payload["url_oficial"].endswith("id=BOE-A-2015-10565")


def test_sin_sello_el_payload_sigue_siendo_valido() -> None:
    """``doc_sha256`` es opcional: los puntos antiguos no lo llevan."""
    assert _payload(_chunk())["doc_sha256"] == ""
