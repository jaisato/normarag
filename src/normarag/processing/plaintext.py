"""Parser de texto plano (capa de texto de un PDF u OCR) a :class:`ParsedDocument`.

El XML del BOE trae la estructura en la clase de cada ``<p>``; un escaneo
solo trae líneas. Este módulo clasifica cada línea con los mismos patrones
del parser del BOE (``ARTICLE_RE``, ``DISPOSITION_RE``) más los encabezados
de título, capítulo, sección y anexo, y alimenta con esas clases el mismo
walker, de modo que un documento escaneado produce la misma jerarquía
{norma -> títulos/capítulos -> artículos} y pasa por el mismo chunking
estructural que uno del diario.

Si el texto no contiene ningún artículo (un contrato, un informe, un oficio),
cada página es una unidad propia ("Página N"): es la referencia citable de un
documento sin articulado.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from normarag.processing.parser import (
    ARTICLE_RE,
    DISPOSITION_RE,
    ParsedArticle,
    ParsedDocument,
    _TextoWalker,
)

#: Encabezados de la jerarquía. En mayúsculas, como los imprime el BOE: una
#: referencia en el cuerpo ("Título I de la Constitución...") no debe abrir
#: un título nuevo.
_TITULO_RE = re.compile(r"^T[ÍI]TULO\s+(?:PRELIMINAR|[IVXLC]+|\d+)(?=[\s.:–—-]|$)")
_CAPITULO_RE = re.compile(r"^CAP[ÍI]TULO\s+(?:PRELIMINAR|[ÚU]NICO|[IVXLC]+|\d+)(?=[\s.:–—-]|$)")
_SECCION_RE = re.compile(r"^SECCI[ÓO]N\s+(?:[IVXLC]+|\d+)(?=[\s.:ªº–—-]|$)", re.IGNORECASE)
_ANEXO_RE = re.compile(r"^ANEXO(?:\s+(?:[IVXLC]+|\d+|[A-Z]))?(?=[\s.:–—-]|$)")
#: Guardia previa a ``ARTICLE_RE``. Ese patrón da por artículo cualquier línea
#: que empiece por "Artículo" y tenga un punto a menos de 60 caracteres, porque
#: en el XML la clase del párrafo ya garantiza que es un encabezado. En texto
#: plano, "Artículo 5 de la Constitución." es cuerpo: aquí se exige que tras
#: "Artículo" venga solo el número (con bis/ter...), "único" o un ordinal, y
#: después puntuación o el fin de la línea.
_ARTICLE_HEADING_RE = re.compile(
    r"^Art[íi]culo\s+(?:\d+[ºª]?(?:\s?(?:bis|ter|qu[áa]ter|quinquies|sexies|septies|octies"
    r"|nonies|decies))?|[úu]nico|[a-záéíóúñ]+)\s*(?:[.:\-–—]|$)",
    re.IGNORECASE,
)
#: "Artículo 14.- Objeto" (guion tras el punto, frecuente en texto escaneado y en
#: ordenanzas) -> "Artículo 14. Objeto", que es lo que entiende ``ARTICLE_RE``.
_DASH_AFTER_DOT_RE = re.compile(r"^(Art[íi]culo\s+[^.]{1,60}?)\.\s*[\-–—]\s*", re.IGNORECASE)
_ARTICLE_WORD_RE = re.compile(r"^ART[ÍI]CULO\b")
#: Una rúbrica en la línea siguiente a "TÍTULO I" o "CAPÍTULO II" es corta; un
#: párrafo de cuerpo, no.
_RUBRIC_MAX_CHARS = 100
_RUBRIC_MAX_WORDS = 12

PAGE_LABEL = "Página"


def classify_line(line: str) -> tuple[str, str]:
    """Clase (en el vocabulario del walker del BOE) y texto normalizado de una línea."""
    if _TITULO_RE.match(line):
        return "titulo_num", line
    if _CAPITULO_RE.match(line):
        return "capitulo_num", line
    if _SECCION_RE.match(line):
        return "seccion_num", line
    if _ANEXO_RE.match(line):
        return "anexo", line
    candidate = _ARTICLE_WORD_RE.sub("Artículo", line)
    if _ARTICLE_HEADING_RE.match(candidate):
        candidate = _DASH_AFTER_DOT_RE.sub(r"\1. ", candidate)
        if ARTICLE_RE.match(candidate):
            return "articulo", candidate
    if DISPOSITION_RE.match(line):
        return "disposicion", line
    return "parrafo", line


def _looks_like_rubric(line: str) -> bool:
    return len(line) <= _RUBRIC_MAX_CHARS and len(line.split()) <= _RUBRIC_MAX_WORDS


def _page_units(page: str) -> list[tuple[str, str]]:
    """Líneas de una página clasificadas y refluidas: ``[(clase, texto), ...]``.

    Los bloques (separados por líneas en blanco, como los emite Tesseract) se
    refluyen en un párrafo: si no, cada línea visual del escaneo era un
    "párrafo" para el chunker. Los encabezados van siempre sueltos, y la línea
    corta que sigue a un "TÍTULO I" o "CAPÍTULO II" es su rúbrica.
    """
    units: list[tuple[str, str]] = []
    paragraph: list[str] = []
    expecting_rubric: str | None = None

    def flush() -> None:
        if paragraph:
            units.append(("parrafo", " ".join(paragraph)))
            paragraph.clear()

    for raw_line in page.split("\n"):
        line = raw_line.strip()
        if not line:
            flush()
            continue
        cls, text = classify_line(line)
        if cls == "parrafo" and expecting_rubric and _looks_like_rubric(line):
            flush()
            units.append((f"{expecting_rubric}_tit", text))
            expecting_rubric = None
            continue
        expecting_rubric = None
        if cls == "parrafo":
            paragraph.append(text)
            continue
        flush()
        units.append((cls, text))
        if cls.endswith("_num"):
            expecting_rubric = cls.removesuffix("_num")
    flush()
    return units


def parse_plain_text(
    pages: Sequence[str],
    *,
    doc_id: str,
    titulo: str,
    rango: str = "",
    fecha_publicacion: str = "",
    url_oficial: str = "",
) -> ParsedDocument:
    """Estructura el texto de un documento local página a página.

    Args:
        pages: texto de cada página, ya limpio
            (:func:`~normarag.processing.ocr.clean_extracted_text`).
        doc_id: identificador del documento (``local:...``).
        titulo: título que verán la cabecera contextual y el payload.

    Returns:
        Documento con artículos si el texto tiene articulado; si no, una unidad
        por página no vacía ("Página 1", "Página 2"...).
    """
    units_per_page = [_page_units(page) for page in pages]
    walker = _TextoWalker()
    for units in units_per_page:
        for cls, text in units:
            walker.feed(cls, text)
    walker.finish()

    if walker.articles:
        preamble = "\n".join(walker.preamble_parts).strip()
        articles = walker.articles
    else:
        preamble = ""
        articles = [
            ParsedArticle(
                label=f"{PAGE_LABEL} {number}",
                heading="",
                heading_path=(),
                text="\n".join(text for _, text in units),
            )
            for number, units in enumerate(units_per_page, start=1)
            if units
        ]
    return ParsedDocument(
        doc_id=doc_id,
        titulo=titulo,
        rango=rango,
        departamento="",
        fecha_publicacion=fecha_publicacion,
        url_oficial=url_oficial,
        preamble=preamble,
        articles=articles,
    )
