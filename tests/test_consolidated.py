"""Tests del parser de legislación consolidada (fixture recortado de la API real)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest
from lxml import etree

from normarag.processing.consolidated import parse_consolidated_document, select_version

FIXTURE = Path(__file__).parent / "fixtures" / "boe_consolidado.xml"


@pytest.fixture(scope="session")
def consolidado_bytes() -> bytes:
    return FIXTURE.read_bytes()


def test_metadatos(consolidado_bytes: bytes) -> None:
    doc = parse_consolidated_document(consolidado_bytes, as_of=dt.date(2026, 8, 20))
    assert doc.doc_id == "BOE-A-2015-10565"
    assert doc.rango == "Ley"
    assert doc.titulo.startswith("Ley 39/2015")
    assert doc.fecha_publicacion == "2015-10-02"
    # La fecha de consolidación es lo que permite afirmar vigencia con fecha.
    assert doc.fecha_consolidacion == "2026-07-15"
    assert doc.url_oficial.endswith("act.php?id=BOE-A-2015-10565")


def test_estructura_y_jerarquia(consolidado_bytes: bytes) -> None:
    """Los bloques 'encabezado' alimentan la jerarquía del walker ordinario."""
    doc = parse_consolidated_document(consolidado_bytes, as_of=dt.date(2026, 8, 20))
    labels = [a.label for a in doc.articles]
    assert "Artículo 1" in labels
    assert "Artículo 6" in labels
    assert "Disposición final séptima" in labels
    art1 = next(a for a in doc.articles if a.label == "Artículo 1")
    assert art1.heading_path == ("TÍTULO PRELIMINAR — Disposiciones generales",)
    art6 = next(a for a in doc.articles if a.label == "Artículo 6")
    assert art6.heading_path[0].startswith("TÍTULO I")


def test_la_firma_no_contamina_el_ultimo_precepto(consolidado_bytes: bytes) -> None:
    """El bloque final de firma ("Mando a todos los españoles...") se descarta.

    Sin el filtro, esos párrafos se agregarían al cuerpo del último precepto,
    igual que hacían los anexos en el parser del diario antes de arreglarlo. La
    fórmula promulgatoria inicial ("FELIPE VI...") sí queda en el preámbulo:
    es el mismo comportamiento que el parser del diario.
    """
    doc = parse_consolidated_document(consolidado_bytes, as_of=dt.date(2026, 8, 20))
    ultimo = doc.articles[-1]
    assert "Mando a todos los españoles" not in ultimo.text
    assert all("Mando a todos los españoles" not in a.text for a in doc.articles)


def test_seleccion_de_version_por_fecha() -> None:
    """La versión aplicable es la última cuya vigencia no supera la fecha.

    La disposición final séptima del fixture tiene 6 versiones (la entrada en
    vigor de la LPAC se reformó cinco veces): es el caso real que esta función
    tiene que resolver bien.
    """
    root = etree.fromstring(FIXTURE.read_bytes())
    bloque = next(b for b in root.iter("bloque") if b.get("id") == "dfseptima")

    # Fecha intermedia: la última versión vigente a esa fecha.
    v = select_version(bloque, dt.date(2021, 1, 1))
    assert v is not None and v.get("fecha_vigencia") == "20200923"
    # Hoy: la última.
    v = select_version(bloque, dt.date(2026, 8, 20))
    assert v is not None and v.get("fecha_vigencia") == "20210711"
    # Todas futuras (norma publicada que aún no entró en vigor): la primera.
    v = select_version(bloque, dt.date(2015, 1, 1))
    assert v is not None and v.get("fecha_vigencia") == "20161002"


def test_el_texto_vigente_cambia_con_la_fecha(consolidado_bytes: bytes) -> None:
    """Parsear a fechas distintas devuelve redacciones distintas del precepto."""
    antiguo = parse_consolidated_document(consolidado_bytes, as_of=dt.date(2016, 1, 1))
    vigente = parse_consolidated_document(consolidado_bytes, as_of=dt.date(2026, 8, 20))
    df = "Disposición final séptima"
    t_antiguo = next(a for a in antiguo.articles if a.label == df).text
    t_vigente = next(a for a in vigente.articles if a.label == df).text
    assert t_antiguo != t_vigente


def test_xml_sin_data_lanza_error() -> None:
    with pytest.raises(ValueError, match="data"):
        parse_consolidated_document(b"<response><status/></response>")


def test_xml_sin_identificador_lanza_error() -> None:
    xml = b"<response><data><metadatos><titulo>X</titulo></metadatos></data></response>"
    with pytest.raises(ValueError, match="identificador"):
        parse_consolidated_document(xml)


def test_payload_marca_la_consolidacion() -> None:
    """El payload distingue texto consolidado de texto del diario."""
    from normarag.indexing.upsert import build_payload
    from normarag.processing.chunker import Chunk

    chunk = Chunk(
        chunk_id="BOE-A-2015-10565#art-6#c0",
        doc_id="BOE-A-2015-10565",
        parent_id="BOE-A-2015-10565#art-6",
        article_label="Artículo 6",
        article_heading="Registros electrónicos",
        heading_path=(),
        text="Texto vigente.",
        order=0,
    )
    con = build_payload(
        chunk, fuente="boe", tipo_norma="legislacion", rango="Ley",
        titulo_norma="Ley 39/2015", fecha_publicacion="2015-10-02",
        url_oficial="u", doc_sha256="abc", fecha_consolidacion="2026-07-15",
    )
    assert con["consolidado"] is True
    assert con["fecha_consolidacion"] == "2026-07-15"
    sin = build_payload(
        chunk, fuente="boe", tipo_norma="legislacion", rango="Ley",
        titulo_norma="Ley 39/2015", fecha_publicacion="2015-10-02",
        url_oficial="u", doc_sha256="abc",
    )
    assert sin["consolidado"] is False


def test_el_bloque_de_contexto_indica_la_consolidacion() -> None:
    """El LLM solo puede afirmar vigencia si el bloque se lo dice (regla 7)."""
    from normarag.generation.context import format_chunk_block
    from normarag.retrieval.hybrid import RetrievedChunk

    chunk = RetrievedChunk(
        id="p1", score=0.9,
        payload={
            "doc_id": "BOE-A-2015-10565", "articulo": "Artículo 6",
            "titulo_norma": "Ley 39/2015", "url_oficial": "u",
            "texto": "cuerpo", "fecha_consolidacion": "2026-07-15",
        },
    )
    assert "(texto consolidado a 2026-07-15)" in format_chunk_block(chunk)
