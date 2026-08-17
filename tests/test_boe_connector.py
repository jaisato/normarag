"""Tests del conector BOE con respx (sin tocar la red real)."""

from __future__ import annotations

import datetime as dt

import httpx
import pytest
import respx

from normarag.config import Settings
from normarag.ingestion.boe import BoeClient, iter_summary_items

SUMMARY_URL = "https://www.boe.es/datosabiertos/api/boe/sumario/20260730"


@pytest.fixture()
def settings() -> Settings:
    return Settings(_env_file=None)


@respx.mock
async def test_fetch_summary_ok(settings: Settings, boe_summary: dict) -> None:
    route = respx.get(SUMMARY_URL).mock(return_value=httpx.Response(200, json=boe_summary))
    client = BoeClient(settings)
    try:
        summary = await client.fetch_summary(dt.date(2026, 7, 30))
    finally:
        await client.aclose()
    assert route.called
    accept = route.calls.last.request.headers["accept"]
    assert "application/json" in accept
    assert summary is not None
    assert summary["data"]["sumario"]["metadatos"]["fecha_publicacion"] == "20260730"


@respx.mock
async def test_fetch_summary_dia_sin_boletin(settings: Settings) -> None:
    respx.get(SUMMARY_URL).mock(return_value=httpx.Response(404, json={"status": {"code": 404}}))
    client = BoeClient(settings)
    try:
        assert await client.fetch_summary(dt.date(2026, 7, 30)) is None
    finally:
        await client.aclose()


@respx.mock
async def test_fetch_document_xml_con_reintento(settings: Settings) -> None:
    """El primer 500 se reintenta (tenacity) y el segundo intento responde."""
    route = respx.get("https://www.boe.es/diario_boe/xml.php").mock(
        side_effect=[
            httpx.Response(500),
            httpx.Response(200, content=b"<documento><metadatos/></documento>"),
        ]
    )
    client = BoeClient(settings)
    try:
        content = await client.fetch_document_xml("BOE-A-2026-12345")
    finally:
        await client.aclose()
    assert route.call_count == 2
    assert content.startswith(b"<documento>")
    assert route.calls.last.request.url.params["id"] == "BOE-A-2026-12345"


def test_iter_summary_items_filtra_secciones(boe_summary: dict) -> None:
    items = list(iter_summary_items(boe_summary, sections={"1"}))
    ids = [i.identificador for i in items]
    # La sección 2A (nombramientos) queda fuera; entran epígrafe-dict e item-lista.
    assert ids == ["BOE-A-2026-12345", "BOE-A-2026-12346"]
    first = items[0]
    assert first.seccion == "1"
    assert first.departamento == "JEFATURA DEL ESTADO"
    assert first.url_xml.endswith("id=BOE-A-2026-12345")
    assert first.url_pdf.endswith(".pdf")  # extraída del dict {"texto": ...}


def test_iter_summary_items_sin_filtro(boe_summary: dict) -> None:
    items = list(iter_summary_items(boe_summary, sections=None))
    assert len(items) == 3  # incluye la sección 2A con departamento e item como dict
    assert items[-1].identificador == "BOE-A-2026-12399"
    assert items[-1].url_pdf == ""  # ítem sin url_pdf
