"""Tests de la orquestación de ingesta (sin red, sin Qdrant, sin embeddings).

``pipeline.py`` era el módulo más grande del proyecto sin un solo test, y es
donde viven el ciclo de vida del re-indexado y la contabilidad de la ingesta.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import httpx
import pytest
import respx

from normarag.config import Settings
from normarag.ingestion.pipeline import ingest_boe_date
from normarag.ingestion.registry import (
    STATUS_NO_CONTENT,
    STATUS_PARSED,
    STATUS_PROCESSED,
    IngestionRegistry,
)

SUMMARY_URL = "https://www.boe.es/datosabiertos/api/boe/sumario/20260730"
XML_URL = "https://www.boe.es/diario_boe/xml.php"


class FakeIndexer:
    """Indexador en memoria: registra qué se indexó y qué se purgó."""

    def __init__(self) -> None:
        self.indexed: list[tuple[str, str, int]] = []
        self.purged: list[tuple[str, str]] = []

    def index_chunks(self, chunks, **kwargs) -> int:
        doc_id = chunks[0].doc_id if chunks else ""
        self.indexed.append((doc_id, str(kwargs.get("doc_sha256", "")), len(chunks)))
        return len(chunks)

    def purge_stale_points(self, doc_id: str, doc_sha256: str) -> None:
        self.purged.append((doc_id, doc_sha256))


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        postgres_dsn=f"sqlite:///{tmp_path / 'registro.db'}",
        data_dir=tmp_path,
    )


@pytest.fixture()
def indexer(monkeypatch: pytest.MonkeyPatch) -> FakeIndexer:
    fake = FakeIndexer()
    monkeypatch.setattr(
        "normarag.ingestion.pipeline._build_indexer", lambda settings: fake
    )
    return fake


def _mock_boe(summary: dict, xml: bytes) -> None:
    respx.get(SUMMARY_URL).mock(return_value=httpx.Response(200, json=summary))
    respx.get(XML_URL).mock(return_value=httpx.Response(200, content=xml))


@respx.mock
async def test_ingesta_indexa_y_sella_la_version(
    settings: Settings, indexer: FakeIndexer, boe_summary: dict, boe_xml_bytes: bytes
) -> None:
    _mock_boe(boe_summary, boe_xml_bytes)
    report = await ingest_boe_date(dt.date(2026, 7, 30), settings, max_docs=1)

    assert report.processed == 1
    assert report.errors == 0
    assert report.total_chunks > 0
    doc_id, sha, n = indexer.indexed[0]
    assert doc_id == "BOE-A-2026-12345"
    assert sha, "cada punto debe llevar el sello de la versión del documento"
    # El barrido de huérfanos va DESPUÉS del upsert y con el mismo sello.
    assert indexer.purged == [("BOE-A-2026-12345", sha)]


@respx.mock
async def test_reingesta_es_idempotente(
    settings: Settings, indexer: FakeIndexer, boe_summary: dict, boe_xml_bytes: bytes
) -> None:
    _mock_boe(boe_summary, boe_xml_bytes)
    await ingest_boe_date(dt.date(2026, 7, 30), settings, max_docs=1)
    segunda = await ingest_boe_date(dt.date(2026, 7, 30), settings, max_docs=1)

    assert segunda.processed == 0
    assert segunda.skipped == 1
    assert len(indexer.indexed) == 1, "no debe reindexarse un documento sin cambios"


@respx.mock
async def test_skip_index_no_marca_procesado(
    settings: Settings, boe_summary: dict, boe_xml_bytes: bytes
) -> None:
    """Regresión: ``--skip-index`` excluía el documento del índice para siempre.

    Se marcaba ``processed`` sin haber indexado nada, y como el hash no vuelve a
    cambiar, ``should_process`` devolvía False en todas las ejecuciones futuras.
    """
    _mock_boe(boe_summary, boe_xml_bytes)
    await ingest_boe_date(dt.date(2026, 7, 30), settings, max_docs=1, skip_index=True)

    registry = IngestionRegistry(settings.postgres_dsn)
    assert registry.counts_by_status().get(STATUS_PARSED) == 1
    assert registry.counts_by_status().get(STATUS_PROCESSED) is None
    # Y sigue siendo candidato a indexarse en la siguiente pasada.
    assert registry.should_process("BOE-A-2026-12345", "cualquier-sha") is True


@respx.mock
async def test_documento_sin_fragmentos_no_cuenta_como_procesado(
    settings: Settings, indexer: FakeIndexer, boe_summary: dict
) -> None:
    """Regresión: 0 chunks se contaba como éxito y el documento desaparecía.

    Un XML válido que el parser no sabe estructurar produce cero fragmentos. Si
    se marca ``processed``, nunca se reintenta y nadie se entera de que ese
    documento no está en el índice.
    """
    vacio = b"<documento><metadatos><identificador>BOE-A-2026-12345</identificador>" \
            b"</metadatos><texto></texto></documento>"
    _mock_boe(boe_summary, vacio)
    report = await ingest_boe_date(dt.date(2026, 7, 30), settings, max_docs=1)

    assert report.processed == 0
    assert report.empty == 1
    assert report.empty_ids == ["BOE-A-2026-12345"]
    assert indexer.indexed == []

    registry = IngestionRegistry(settings.postgres_dsn)
    assert registry.counts_by_status().get(STATUS_NO_CONTENT) == 1
    assert registry.should_process("BOE-A-2026-12345", "otro-sha") is True


@respx.mock
async def test_un_documento_fallido_no_tumba_el_lote(
    settings: Settings, indexer: FakeIndexer, boe_summary: dict, boe_xml_bytes: bytes
) -> None:
    """Los fallos de descarga se contabilizan por documento, no abortan la ingesta."""
    respx.get(SUMMARY_URL).mock(return_value=httpx.Response(200, json=boe_summary))
    respx.get(XML_URL).mock(
        side_effect=[
            httpx.Response(404),
            httpx.Response(200, content=boe_xml_bytes),
        ]
    )
    report = await ingest_boe_date(dt.date(2026, 7, 30), settings, max_docs=2)

    assert report.errors == 1
    assert report.processed == 1
    assert len(report.error_ids) == 1


@respx.mock
async def test_el_timeout_de_rq_corta_el_job_en_vez_de_contar_como_error(
    settings: Settings,
    indexer: FakeIndexer,
    boe_summary: dict,
    boe_xml_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """El ``except Exception`` por documento se tragaba el JobTimeoutException
    con el que RQ corta un job, y el job seguía sin límite con el resto."""
    from rq.timeouts import JobTimeoutException

    def _corta(chunks, **kwargs):
        raise JobTimeoutException("Task exceeded maximum timeout value (3600 seconds)")

    monkeypatch.setattr(indexer, "index_chunks", _corta)
    _mock_boe(boe_summary, boe_xml_bytes)

    with pytest.raises(JobTimeoutException):
        await ingest_boe_date(dt.date(2026, 7, 30), settings, max_docs=2)
    # El documento en curso queda pendiente para el reintento, no en error.
    assert IngestionRegistry(settings.postgres_dsn).counts_by_status() == {"pending": 1}


@respx.mock
async def test_dia_sin_boletin_no_es_error(settings: Settings, indexer: FakeIndexer) -> None:
    respx.get(SUMMARY_URL).mock(return_value=httpx.Response(404, json={}))
    report = await ingest_boe_date(dt.date(2026, 7, 30), settings)
    assert report.as_dict() == {
        "source": "boe",
        "processed": 0,
        "skipped": 0,
        "errors": 0,
        "empty": 0,
        "total_chunks": 0,
        "error_ids": [],
        "empty_ids": [],
    }


@respx.mock
async def test_los_crudos_se_guardan_en_disco(
    settings: Settings, indexer: FakeIndexer, boe_summary: dict, boe_xml_bytes: bytes
) -> None:
    """El XML original se conserva para poder re-indexar sin volver a descargar."""
    _mock_boe(boe_summary, boe_xml_bytes)
    await ingest_boe_date(dt.date(2026, 7, 30), settings, max_docs=1)
    guardado = settings.data_dir / "raw" / "boe" / "BOE-A-2026-12345.xml"
    assert guardado.read_bytes() == boe_xml_bytes
