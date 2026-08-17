"""Tests del parser XML del BOE con fixture realista."""

from __future__ import annotations

import pytest

from normarag.processing.parser import ParsedDocument, article_slug, parse_boe_document


def test_metadatos_basicos(parsed_doc: ParsedDocument) -> None:
    assert parsed_doc.doc_id == "BOE-A-2026-12345"
    assert parsed_doc.rango == "Ley"
    assert parsed_doc.departamento == "Jefatura del Estado"
    assert parsed_doc.fecha_publicacion == "2026-07-30"
    assert parsed_doc.url_oficial.endswith("id=BOE-A-2026-12345")
    assert parsed_doc.materias == ("Inteligencia artificial", "Administración electrónica")


def test_estructura_articulos(parsed_doc: ParsedDocument) -> None:
    labels = [a.label for a in parsed_doc.articles]
    assert labels == [
        "Artículo 1",
        "Artículo 2",
        "Artículo 3",
        "Disposición final primera",
    ]
    art1 = parsed_doc.articles[0]
    assert art1.heading == "Objeto"
    assert art1.heading_path == ("TÍTULO I — Disposiciones generales",)
    assert "marco jurídico" in art1.text


def test_jerarquia_titulo_capitulo(parsed_doc: ParsedDocument) -> None:
    art3 = parsed_doc.articles[2]
    assert art3.heading_path == (
        "TÍTULO II — Obligaciones y garantías",
        "CAPÍTULO I — Registro de sistemas",
    )
    # Los dos apartados del artículo 3 quedan en su cuerpo.
    assert "Registro estatal" in art3.text
    assert "evaluaciones de impacto" in art3.text


def test_disposicion_final_y_preambulo(parsed_doc: ParsedDocument) -> None:
    disp = parsed_doc.articles[-1]
    assert disp.label == "Disposición final primera"
    assert disp.heading == "Entrada en vigor"
    assert "veinte días" in disp.text
    # El preámbulo no debe mezclarse con los artículos.
    assert "FELIPE VI" in parsed_doc.preamble
    assert all("FELIPE VI" not in a.text for a in parsed_doc.articles)


def test_article_slug_determinista() -> None:
    assert article_slug("Artículo 14") == "art-14"
    assert article_slug("Artículo 14 bis") == "art-14-bis"
    assert article_slug("Disposición final primera") == "disposicion-final-primera"
    assert article_slug("Artículo único") == "art-unico"


def test_xml_invalido_lanza_error() -> None:
    with pytest.raises(ValueError, match="metadatos"):
        parse_boe_document(b"<documento><texto/></documento>")
