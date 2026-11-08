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


@respx.mock
@pytest.mark.parametrize("consolidado", [False, True])
async def test_documento_por_encima_del_tope_no_se_lee_entero(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, consolidado: bool
) -> None:
    """Regresión: el tope se comprobaba después de tener el cuerpo entero en memoria."""
    from normarag.ingestion import boe

    monkeypatch.setattr(boe, "MAX_DOCUMENT_BYTES", 1000)
    leidos: list[int] = []

    async def cuerpo():
        for _ in range(100):
            leidos.append(1)
            yield b"x" * 100

    url = (
        "https://www.boe.es/datosabiertos/api/legislacion-consolidada/id/BOE-A-2015-10565"
        if consolidado
        else "https://www.boe.es/diario_boe/xml.php"
    )
    # Sin Content-Length (chunked): el corte es al recibir.
    respx.get(url).mock(return_value=httpx.Response(200, content=cuerpo()))
    client = BoeClient(settings)
    try:
        with pytest.raises(ValueError, match="supera el límite"):
            if consolidado:
                await client.fetch_consolidated_xml("BOE-A-2015-10565")
            else:
                await client.fetch_document_xml("BOE-A-2015-10565")
    finally:
        await client.aclose()
    assert len(leidos) <= 11  # se deja de leer al pasar de 1000 bytes


@respx.mock
async def test_content_length_por_encima_del_tope_se_rechaza(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from normarag.ingestion import boe

    monkeypatch.setattr(boe, "MAX_DOCUMENT_BYTES", 1000)
    respx.get("https://www.boe.es/diario_boe/xml.php").mock(
        return_value=httpx.Response(200, content=b"x" * 5000)
    )
    client = BoeClient(settings)
    try:
        with pytest.raises(ValueError, match="5000 bytes"):
            await client.fetch_document_xml("BOE-A-2015-10565")
    finally:
        await client.aclose()


@respx.mock
async def test_un_404_del_documento_no_se_reintenta(settings: Settings) -> None:
    route = respx.get("https://www.boe.es/diario_boe/xml.php").mock(
        return_value=httpx.Response(404)
    )
    client = BoeClient(settings)
    try:
        with pytest.raises(httpx.HTTPStatusError):
            await client.fetch_document_xml("BOE-A-2015-99999")
    finally:
        await client.aclose()
    assert route.call_count == 1
