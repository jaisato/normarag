"""Tests del cliente de arXiv (respx: sin red)."""

from __future__ import annotations

import asyncio
import traceback
from urllib.parse import parse_qs

import httpx
import pytest
import respx
from tenacity import wait_none

from normarag.config import Settings
from normarag.ingestion.arxiv import ArxivClient, ArxivError

#: La consulta la escribe quien lanza la ingesta: se trata como contenido.
CONSULTA = "CENTINELA_CONSULTA despido DNI 12345678Z"
FEED = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
<id>http://arxiv.org/abs/2401.00001v1</id><title>Un titulo</title>
<summary>Un resumen</summary><published>2024-01-01T00:00:00Z</published>
</entry></feed>"""


@pytest.fixture()
def settings() -> Settings:
    return Settings(_env_file=None)


@pytest.fixture(autouse=True)
def sin_esperas(monkeypatch: pytest.MonkeyPatch) -> None:
    """Los reintentos de los 5xx sin las esperas exponenciales."""
    monkeypatch.setattr(ArxivClient._query.retry, "wait", wait_none())  # type: ignore[attr-defined]


def _buscar(settings: Settings) -> list:
    async def buscar() -> list:
        client = ArxivClient(settings)
        try:
            return await client.search(CONSULTA, max_results=5)
        finally:
            await client.aclose()

    return asyncio.run(buscar())


@respx.mock
def test_la_consulta_va_en_el_cuerpo_de_un_post_y_no_en_la_url(settings: Settings) -> None:
    """En la URL acababa en el log de httpx, en el mensaje de HTTPStatusError y en
    el de cualquier proxy."""
    ruta = respx.post(settings.arxiv_base_url).mock(return_value=httpx.Response(200, content=FEED))

    [entrada] = _buscar(settings)

    assert entrada.entry_id == "2401.00001v1"
    peticion = ruta.calls.last.request
    assert not peticion.url.query
    assert CONSULTA.split()[0] not in str(peticion.url)
    formulario = parse_qs(peticion.content.decode())
    assert formulario["search_query"] == [CONSULTA]
    assert formulario["max_results"] == ["5"]
    assert peticion.headers["content-type"] == "application/x-www-form-urlencoded"


@respx.mock
def test_un_4xx_es_un_arxiv_error_sin_la_url_ni_la_consulta(settings: Settings) -> None:
    ruta = respx.post(settings.arxiv_base_url).mock(return_value=httpx.Response(400, text="mal"))

    with pytest.raises(ArxivError) as fallo:
        _buscar(settings)

    assert str(fallo.value) == "arXiv respondió 400"
    assert ruta.call_count == 1, "un 4xx no se reintenta"
    traza = "".join(traceback.format_exception(fallo.value))
    assert "CENTINELA" not in traza and settings.arxiv_base_url not in traza
    assert "HTTPStatusError" not in traza, "sin la excepción de httpx encadenada"


@respx.mock
def test_un_5xx_se_reintenta_y_acaba_en_arxiv_error(settings: Settings) -> None:
    ruta = respx.post(settings.arxiv_base_url).mock(return_value=httpx.Response(503))

    with pytest.raises(ArxivError, match="^arXiv respondió 503$"):
        _buscar(settings)

    assert ruta.call_count == 4


@respx.mock
def test_un_fallo_de_red_es_un_arxiv_error_con_su_tipo(settings: Settings) -> None:
    respx.post(settings.arxiv_base_url).mock(side_effect=httpx.ConnectError("sin red"))

    with pytest.raises(ArxivError, match=r"^arXiv no respondió \(httpx.ConnectError\)$"):
        _buscar(settings)
