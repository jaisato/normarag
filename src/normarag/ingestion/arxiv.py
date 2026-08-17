"""Conector de arXiv (API Atom pública).

Demuestra la extensibilidad multi-fuente y multi-idioma del pipeline: el mismo
flujo registro -> procesado -> indexado funciona con artículos científicos.
Documentación de la API: https://info.arxiv.org/help/api/
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx
from lxml import etree
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from normarag.config import Settings
from normarag.ingestion.boe import USER_AGENT, _is_retryable

logger = logging.getLogger("normarag.ingestion.arxiv")

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


@dataclass(slots=True)
class ArxivEntry:
    """Entrada Atom de arXiv normalizada."""

    entry_id: str  #: p. ej. "2401.12345v2"
    title: str
    summary: str
    authors: tuple[str, ...]
    published: str  #: ISO de la fecha de publicación
    url_abs: str
    categories: tuple[str, ...]


def parse_arxiv_atom(xml_bytes: bytes) -> list[ArxivEntry]:
    """Parsea el feed Atom devuelto por la API de arXiv."""
    root = etree.fromstring(xml_bytes)
    entries: list[ArxivEntry] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
        entry_id = raw_id.rsplit("/abs/", 1)[-1] if "/abs/" in raw_id else raw_id
        published = (entry.findtext("atom:published", default="", namespaces=ATOM_NS) or "")[:10]
        entries.append(
            ArxivEntry(
                entry_id=entry_id,
                title=" ".join(
                    (entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").split()
                ),
                summary=" ".join(
                    (entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or "").split()
                ),
                authors=tuple(
                    (a.findtext("atom:name", default="", namespaces=ATOM_NS) or "").strip()
                    for a in entry.findall("atom:author", ATOM_NS)
                ),
                published=published,
                url_abs=raw_id,
                categories=tuple(
                    c.get("term", "") for c in entry.findall("atom:category", ATOM_NS)
                ),
            )
        )
    return entries


class ArxivClient:
    """Cliente async de la API Atom de arXiv con reintentos exponenciales."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._base = settings.arxiv_base_url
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
    async def search(self, query: str, max_results: int = 25, start: int = 0) -> list[ArxivEntry]:
        """Busca artículos en arXiv (``search_query`` con sintaxis de la API)."""
        response = await self._client.get(
            self._base,
            params={
                "search_query": query,
                "start": start,
                "max_results": max_results,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            },
        )
        response.raise_for_status()
        return parse_arxiv_atom(response.content)
