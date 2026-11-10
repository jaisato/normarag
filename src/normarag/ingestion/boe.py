"""Conector del BOE — API de datos abiertos (https://www.boe.es/datosabiertos).

Endpoints usados (públicos, sin clave):

* Sumario diario: ``GET /datosabiertos/api/boe/sumario/{AAAAMMDD}`` con cabecera
  ``Accept: application/json`` (o ``application/xml``).
* XML de documento: ``GET /diario_boe/xml.php?id=BOE-A-AAAA-NNNNN``.

Cliente async (httpx) con reintentos exponenciales (tenacity) ante errores de
red y 5xx. Los 404 del sumario significan "día sin publicación" y se devuelven
como ``None`` en lugar de error.

TODO(jairo): conector EUR-Lex/Cellar (REST/SPARQL) con la misma interfaz.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from normarag.config import Settings

logger = logging.getLogger("normarag.ingestion.boe")

SUMMARY_PATH = "/datosabiertos/api/boe/sumario/{date}"
CONSOLIDATED_PATH = "/datosabiertos/api/legislacion-consolidada/id/{doc_id}"
DOCUMENT_XML_PATH = "/diario_boe/xml.php"
USER_AGENT = "NormaRAG/0.1 (+https://github.com/jaisato/normarag)"
#: Tope de tamaño por documento. El BOE más extenso ronda unos pocos MB; 32 MB
#: deja margen de sobra y acota el consumo de memoria del worker.
MAX_DOCUMENT_BYTES = 32 * 1024 * 1024


@dataclass(slots=True)
class BoeSummaryItem:
    """Ítem del sumario diario: un documento publicado en el BOE."""

    identificador: str
    titulo: str
    seccion: str
    seccion_nombre: str
    departamento: str
    url_xml: str
    url_html: str
    url_pdf: str


def _is_retryable(exc: BaseException) -> bool:
    """Reintenta ante fallos de transporte y respuestas 5xx."""
    if isinstance(exc, httpx.TransportError):
        return True
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500


def _as_list(node: Any) -> list[Any]:
    """La conversión XML->JSON del BOE devuelve dict si hay un único elemento."""
    if node is None:
        return []
    if isinstance(node, list):
        return node
    return [node]


def _url_text(node: Any) -> str:
    """Las URLs del sumario pueden ser cadena o dict {"texto": url, ...}."""
    if isinstance(node, dict):
        return str(node.get("texto", ""))
    return str(node or "")


class BoeClient:
    """Cliente async del BOE con reintentos y rate limiting implícito (timeout)."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._base = settings.boe_base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(30.0), headers={"User-Agent": USER_AGENT}
        )

    async def aclose(self) -> None:
        """Cierra el cliente HTTP si es propio."""
        if self._owns_client:
            await self._client.aclose()

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=0.5, max=8),
        retry=retry_if_exception(_is_retryable),
    )
    async def _get(self, url: str, **kwargs: Any) -> httpx.Response:
        response = await self._client.get(url, **kwargs)
        if response.status_code >= 500:
            # Fuerza HTTPStatusError para que tenacity reintente.
            response.raise_for_status()
        return response

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=0.5, max=8),
        retry=retry_if_exception(_is_retryable),
    )
    async def _get_capped(self, url: str, *, what: str, **kwargs: Any) -> bytes:
        """Cuerpo de un GET (2xx) sin pasar nunca de :data:`MAX_DOCUMENT_BYTES` en memoria.

        Antes se descargaba la respuesta entera (``response.content``) y el tope
        se comprobaba después: una respuesta anómala de varios GB (o un
        ``NORMARAG_BOE_BASE_URL`` mal apuntado) ya estaba en la memoria del
        worker cuando se rechazaba. Ahora se rechaza por ``Content-Length`` o
        en cuanto lo recibido (ya descomprimido: cubre también una bomba gzip)
        supera el tope.
        """
        async with self._client.stream("GET", url, **kwargs) as response:
            # 5xx: tenacity reintenta; 3xx/4xx: error definitivo, como antes.
            response.raise_for_status()
            declared = response.headers.get("content-length", "")
            if declared.isdigit() and int(declared) > MAX_DOCUMENT_BYTES:
                raise ValueError(
                    f"{what} de {declared} bytes: supera el límite de {MAX_DOCUMENT_BYTES} "
                    "(NORMARAG no descarga documentos ilimitados)"
                )
            parts: list[bytes] = []
            received = 0
            async for part in response.aiter_bytes():
                received += len(part)
                if received > MAX_DOCUMENT_BYTES:
                    raise ValueError(
                        f"{what}: más de {MAX_DOCUMENT_BYTES} bytes, supera el límite "
                        "(NORMARAG no descarga documentos ilimitados)"
                    )
                parts.append(part)
        return b"".join(parts)

    async def fetch_summary(self, date: dt.date) -> dict[str, Any] | None:
        """Descarga el sumario diario en JSON.

        Returns:
            El JSON del sumario, o ``None`` si no hay publicación ese día (404).
        """
        url = self._base + SUMMARY_PATH.format(date=date.strftime("%Y%m%d"))
        response = await self._get(url, headers={"Accept": "application/json"})
        if response.status_code == 404:
            logger.info("BOE sin sumario para %s (404)", date.isoformat())
            return None
        response.raise_for_status()
        return response.json()

    async def fetch_consolidated_xml(self, doc_id: str) -> bytes:
        """Descarga el XML de legislación consolidada (metadatos + texto vigente).

        Una sola petición trae los metadatos y todos los bloques con su
        historial de versiones. Solo sirve XML: pedir JSON devuelve 400.
        """
        url = self._base + CONSOLIDATED_PATH.format(doc_id=doc_id)
        return await self._get_capped(
            url, what=f"Consolidado {doc_id}", headers={"Accept": "application/xml"}
        )

    async def fetch_document_xml(self, doc_id: str) -> bytes:
        """Descarga el XML completo de un documento por su identificador BOE.

        Raises:
            ValueError: si la respuesta supera :data:`MAX_DOCUMENT_BYTES`. Sin
                tope, una respuesta anómala (o un endpoint reconfigurado por
                ``NORMARAG_BOE_BASE_URL``) puede agotar la memoria del worker.
        """
        url = self._base + DOCUMENT_XML_PATH
        return await self._get_capped(
            url,
            what=f"Documento {doc_id}",
            params={"id": doc_id},
            headers={"Accept": "application/xml"},
        )


def iter_summary_items(
    summary: dict[str, Any], sections: Iterable[str] | None = None
) -> Iterator[BoeSummaryItem]:
    """Recorre los ítems del sumario diario, opcionalmente filtrando secciones.

    Soporta las dos variantes de la API (elementos únicos como dict o listas) y
    los ítems colgados directamente del departamento o bajo epígrafes.
    """
    wanted = {str(s) for s in sections} if sections else None
    sumario = summary.get("data", {}).get("sumario", {})
    for diario in _as_list(sumario.get("diario")):
        for seccion in _as_list(diario.get("seccion")):
            codigo = str(seccion.get("codigo", ""))
            nombre = str(seccion.get("nombre", ""))
            if wanted is not None and codigo not in wanted:
                continue
            for depto in _as_list(seccion.get("departamento")):
                depto_nombre = str(depto.get("nombre", ""))
                item_groups = [_as_list(depto.get("item"))]
                item_groups.extend(
                    _as_list(epigrafe.get("item")) for epigrafe in _as_list(depto.get("epigrafe"))
                )
                for group in item_groups:
                    for item in group:
                        identificador = str(item.get("identificador", ""))
                        if not identificador:
                            continue
                        yield BoeSummaryItem(
                            identificador=identificador,
                            titulo=str(item.get("titulo", "")),
                            seccion=codigo,
                            seccion_nombre=nombre,
                            departamento=depto_nombre,
                            url_xml=_url_text(item.get("url_xml")),
                            url_html=_url_text(item.get("url_html")),
                            url_pdf=_url_text(item.get("url_pdf")),
                        )
