"""Tests del parser de texto plano (capa de texto de un PDF u OCR) a ParsedDocument."""

from __future__ import annotations

import pytest

from normarag.processing.chunker import chunk_document
from normarag.processing.contextual import enrich_chunks
from normarag.processing.plaintext import _page_units, classify_line, parse_plain_text


@pytest.mark.parametrize(
    ("linea", "clase"),
    [
        ("TÍTULO I", "titulo_num"),
        ("TITULO PRELIMINAR", "titulo_num"),
        ("TÍTULO III. De las Cortes Generales", "titulo_num"),
        ("CAPÍTULO II", "capitulo_num"),
        ("CAPÍTULO ÚNICO. Disposiciones comunes", "capitulo_num"),
        ("Sección 1.ª Normas generales", "seccion_num"),
        ("SECCIÓN 2", "seccion_num"),
        ("ANEXO", "anexo"),
        ("ANEXO II. Modelo de solicitud", "anexo"),
        ("Artículo 14. Objeto", "articulo"),
        ("Artículo 14", "articulo"),
        ("Artículo único. Aprobación del reglamento.", "articulo"),
        ("Artículo 14 bis. Régimen especial", "articulo"),
        ("Artículo primero. Objeto.", "articulo"),
        ("ARTÍCULO 3.", "articulo"),
        ("Disposición final primera. Entrada en vigor.", "disposicion"),
        ("Disposición transitoria única. Procedimientos en curso.", "disposicion"),
        # Referencias en el cuerpo: no abren una unidad nueva.
        ("Artículo 5 de la Constitución.", "parrafo"),
        ("El Título I de la Constitución regula los derechos.", "parrafo"),
        ("Según el artículo 14, todos son iguales.", "parrafo"),
        ("Título de la obra: Manual.", "parrafo"),
        ("El anexo se publicará más adelante.", "parrafo"),
        ("Anexos y modelos", "parrafo"),
        ("Una línea cualquiera de cuerpo.", "parrafo"),
    ],
)
def test_classify_line_distingue_encabezados_de_cuerpo(linea: str, clase: str) -> None:
    assert classify_line(linea)[0] == clase


def test_classify_line_normaliza_el_guion_tras_el_numero_de_articulo() -> None:
    """"Artículo 14.- Objeto" (ordenanzas, escaneos) -> lo que entiende ARTICLE_RE."""
    assert classify_line("Artículo 14.- Objeto") == ("articulo", "Artículo 14. Objeto")
    assert classify_line("Artículo 2.– Ámbito") == ("articulo", "Artículo 2. Ámbito")
    assert classify_line("ARTÍCULO 7.— Plazos") == ("articulo", "Artículo 7. Plazos")


def test_page_units_refluye_los_bloques_en_parrafos() -> None:
    """Tesseract separa bloques con líneas en blanco; cada línea visual no es un párrafo."""
    pagina = "Primera línea del párrafo\nsegunda línea del mismo\n\nOtro párrafo\n   \nTercero"
    assert _page_units(pagina) == [
        ("parrafo", "Primera línea del párrafo segunda línea del mismo"),
        ("parrafo", "Otro párrafo"),
        ("parrafo", "Tercero"),
    ]


def test_page_units_asocia_la_rubrica_corta_al_titulo_o_capitulo() -> None:
    pagina = (
        "TÍTULO I\nDisposiciones generales\nEl cuerpo sigue aquí.\n\n"
        "CAPÍTULO II\n"
        + "Esta línea es demasiado larga para ser una rúbrica porque supera con mucho el "
        "límite de palabras que tiene una rúbrica de capítulo.\n"
        "Artículo 1. Objeto\nCuerpo del artículo."
    )
    assert _page_units(pagina) == [
        ("titulo_num", "TÍTULO I"),
        ("titulo_tit", "Disposiciones generales"),
        ("parrafo", "El cuerpo sigue aquí."),
        ("capitulo_num", "CAPÍTULO II"),
        (
            "parrafo",
            "Esta línea es demasiado larga para ser una rúbrica porque supera con mucho el "
            "límite de palabras que tiene una rúbrica de capítulo.",
        ),
        ("articulo", "Artículo 1. Objeto"),
        ("parrafo", "Cuerpo del artículo."),
    ]


def test_parse_plain_text_estructura_por_articulos_a_traves_de_las_paginas() -> None:
    paginas = [
        "ORDENANZA MUNICIPAL DE RUIDOS\nExposición de motivos del texto.\n\n"
        "TÍTULO I\nDisposiciones generales\n\n"
        "Artículo 1.- Objeto\nLa presente ordenanza regula\nla contaminación acústica.",
        "CAPÍTULO II\nLímites\n\nArtículo 2. Niveles máximos\nPrimer párrafo del artículo 2.",
        "Continúa el artículo 2 en la página siguiente.\n\n"
        "Disposición final única. Entrada en vigor.\nEntrará en vigor al día siguiente.",
    ]
    doc = parse_plain_text(paginas, doc_id="local:ordenanza-ruidos-0123abcd", titulo="Ordenanza")

    assert doc.doc_id == "local:ordenanza-ruidos-0123abcd"
    assert doc.titulo == "Ordenanza"
    assert doc.preamble == "ORDENANZA MUNICIPAL DE RUIDOS Exposición de motivos del texto."
    assert [(a.label, a.heading, a.heading_path) for a in doc.articles] == [
        ("Artículo 1", "Objeto", ("TÍTULO I — Disposiciones generales",)),
        (
            "Artículo 2",
            "Niveles máximos",
            ("TÍTULO I — Disposiciones generales", "CAPÍTULO II — Límites"),
        ),
        (
            "Disposición final única",
            "Entrada en vigor",
            ("TÍTULO I — Disposiciones generales", "CAPÍTULO II — Límites"),
        ),
    ]
    assert doc.articles[0].text == "La presente ordenanza regula la contaminación acústica."
    assert doc.articles[1].text == (
        "Primer párrafo del artículo 2.\nContinúa el artículo 2 en la página siguiente."
    )


def test_parse_plain_text_sin_articulado_usa_una_unidad_por_pagina() -> None:
    """Un contrato o un informe no tienen artículos: la página es la referencia citable."""
    paginas = ["Primera página.\nSigue.", "   \n", "Tercera página."]
    doc = parse_plain_text(paginas, doc_id="local:contrato-abcdef01", titulo="Contrato")

    assert doc.preamble == ""
    assert [(a.label, a.heading, a.heading_path, a.text) for a in doc.articles] == [
        ("Página 1", "", (), "Primera página. Sigue."),
        ("Página 3", "", (), "Tercera página."),
    ]


def test_parse_plain_text_vacio_no_produce_unidades() -> None:
    doc = parse_plain_text(["", "\n\n"], doc_id="local:vacio-00000000", titulo="Vacío")
    assert doc.articles == [] and doc.preamble == ""


def test_parse_plain_text_encaja_con_el_chunker_y_la_cabecera_contextual() -> None:
    paginas = ["TÍTULO I\nGeneral\n\nArtículo 2.- Ámbito\nSe aplica a todas las administraciones."]
    doc = parse_plain_text(paginas, doc_id="local:convenio-12345678", titulo="Convenio")
    chunks = enrich_chunks(chunk_document(doc), doc)

    assert [c.chunk_id for c in chunks] == ["local:convenio-12345678#art-2#c0"]
    assert chunks[0].text == "Se aplica a todas las administraciones."
    assert chunks[0].indexed_text.startswith(
        "Norma: Convenio (local:convenio-12345678). TÍTULO I — General. Artículo 2 — Ámbito."
    )

    por_paginas = parse_plain_text(["Texto sin articulado."], doc_id="local:nota-0", titulo="Nota")
    assert [c.chunk_id for c in chunk_document(por_paginas)] == ["local:nota-0#pagina-1#c0"]
