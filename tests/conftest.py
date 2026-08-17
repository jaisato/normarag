"""Fixtures compartidas de la suite (sin red, sin GPU, sin binarios)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from normarag.processing.parser import ParsedDocument, parse_boe_document

FIXTURES_DIR = Path(__file__).parent / "fixtures"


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
    """
    from normarag.api import ratelimit
    from normarag.api.deps import reset_singletons
    from normarag.config import get_settings

    for name in list(os.environ):
        if name.startswith("NORMARAG_"):
            monkeypatch.delenv(name, raising=False)

    get_settings.cache_clear()
    reset_singletons()
    ratelimit.reset()
    yield
    get_settings.cache_clear()
    reset_singletons()
    ratelimit.reset()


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
