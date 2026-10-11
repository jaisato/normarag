"""Fixtures compartidas de la suite (sin red, sin GPU, sin binarios)."""

from __future__ import annotations

import io
import json
import logging
import os
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest

from normarag.processing.parser import ParsedDocument, parse_boe_document

FIXTURES_DIR = Path(__file__).parent / "fixtures"

#: Constructor de PDF para los tests de la ingesta local.
PdfBuilder = Callable[[Sequence[Sequence[str]]], bytes]


def _pdf_string(text: str) -> bytes:
    """Cadena literal PDF en WinAnsiEncoding (cp1252), con los escapes obligatorios."""
    raw = text.encode("cp1252")
    return b"(" + raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)") + b")"


def build_pdf(
    pages: Sequence[Sequence[str]], *, media_box: tuple[int, int] = (595, 842)
) -> bytes:
    """PDF 1.4 mínimo y válido (xref correcta) con una página por elemento.

    Cada página es una secuencia de líneas de texto en Helvetica; una secuencia
    vacía produce una página **sin capa de texto**, que es como se ve un escaneo
    para pypdfium2. ``media_box`` es el tamaño de página en puntos (A4 por
    defecto). Se escribe a mano para no añadir una dependencia de escritura de
    PDF solo para la suite.
    """
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font = add(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    )
    # Cada página son dos objetos (contenido + página); el nodo /Pages va detrás.
    pages_id = len(objects) + 1 + 2 * len(pages)
    page_ids: list[int] = []
    for lines in pages:
        stream = b""
        if lines:
            ops = [b"BT /F1 12 Tf 72 760 Td 14 TL"]
            ops.extend(_pdf_string(line) + b" Tj T*" for line in lines)
            ops.append(b"ET")
            stream = b"\n".join(ops)
        content = add(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
        page_ids.append(
            add(
                b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %d %d] "
                b"/Resources << /Font << /F1 %d 0 R >> >> /Contents %d 0 R >>"
                % (pages_id, media_box[0], media_box[1], font, content)
            )
        )
    kids = b" ".join(b"%d 0 R" % page_id for page_id in page_ids)
    assert add(b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(page_ids))) == pages_id
    catalog = add(b"<< /Type /Catalog /Pages %d 0 R >>" % pages_id)

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n%s\nendobj\n" % (number, body))
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    out.writelines(b"%010d 00000 n \n" % offset for offset in offsets)
    out.write(
        b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n"
        % (len(objects) + 1, catalog, xref)
    )
    return out.getvalue()


@pytest.fixture(scope="session")
def pdf_builder() -> PdfBuilder:
    """Constructor de PDF mínimos: ``pdf_builder([["línea 1", "línea 2"], []])``."""
    return build_pdf


@pytest.fixture(autouse=True)
def entorno_aislado(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Aísla cada test del entorno y del estado global del proceso.

    Tres fugas que la suite arrastraba:

    * Las variables ``NORMARAG_*`` del desarrollador (y su ``.env``) se colaban
      en cualquier ``Settings()`` construido sin ``_env_file=None``, así que un
      test podía pasar en una máquina y fallar en otra.
    * ``get_settings`` está cacheada con ``lru_cache``: el primer test que la
      invocaba fijaba la configuración para todos los demás.
    * ``api/deps`` guarda el retriever y el generador en variables de módulo, que
      sobrevivían de un test al siguiente.

    La política de privacidad de la telemetría (captura de contenido y clave de
    las huellas) y el proveedor de trazas también son de proceso: un test que
    los activa no puede dejarlos activos para el siguiente. Lo mismo lo que
    instala ``observability.configure_logging`` (la API, el worker y el CLI la
    llaman): los ganchos de excepciones, los avisos de Python al log y el filtro
    de los handlers del raíz (los de pytest duran toda la sesión).
    """
    from normarag import observability, privacy
    from normarag.api import ratelimit
    from normarag.api.deps import reset_singletons
    from normarag.config import get_settings

    for name in list(os.environ):
        if name.startswith("NORMARAG_"):
            monkeypatch.delenv(name, raising=False)

    hooks = (sys.excepthook, threading.excepthook)
    get_settings.cache_clear()
    reset_singletons()
    ratelimit.reset()
    privacy.set_capture_content(False)
    privacy.set_hash_key(None)
    observability.use_tracer_provider(None)
    yield
    get_settings.cache_clear()
    reset_singletons()
    ratelimit.reset()
    privacy.set_capture_content(False)
    privacy.set_hash_key(None)
    observability.use_tracer_provider(None)
    sys.excepthook, threading.excepthook = hooks
    logging.captureWarnings(False)
    propio = observability.ThirdPartyLogFilter
    for handler in logging.getLogger().handlers:
        for added in [f for f in handler.filters if isinstance(f, propio)]:
            handler.removeFilter(added)


@pytest.fixture(scope="session")
def boe_xml_bytes() -> bytes:
    """XML realista de un documento del BOE (ley con títulos y capítulos)."""
    return (FIXTURES_DIR / "boe_documento.xml").read_bytes()


@pytest.fixture(scope="session")
def boe_summary() -> dict:
    """Sumario diario JSON con las dos variantes (dict único y lista)."""
    return json.loads((FIXTURES_DIR / "boe_sumario.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def parsed_doc(boe_xml_bytes: bytes) -> ParsedDocument:
    """Documento BOE parseado una sola vez por sesión."""
    return parse_boe_document(boe_xml_bytes)
