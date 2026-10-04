"""Tests de la ingesta de ficheros locales (PDF e imágenes, OCR simulado).

Mismo contrato que la ingesta del BOE: registro idempotente, crudo guardado,
chunking, sellado de versión y barrido de huérfanos; sin Qdrant ni embeddings
(indexador falso) y sin tesseract (motor falso inyectado en el pipeline).
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from normarag.config import Settings
from normarag.ingestion import pipeline
from normarag.ingestion.pipeline import ingest_local_files, run_ingest_sync
from normarag.ingestion.registry import (
    STATUS_ERROR,
    STATUS_NO_CONTENT,
    STATUS_PARSED,
    STATUS_PROCESSED,
    IngestionRegistry,
)
from normarag.processing import ocr
from normarag.processing.ocr import OcrUnavailableError

PdfBuilder = Callable[[Sequence[Sequence[str]]], bytes]

PAGINA_CON_TEXTO = [
    "TÍTULO I",
    "Disposiciones generales",
    "Artículo 1.- Objeto",
    "El presente convenio regula las condiciones de trabajo del personal.",
    "Artículo 2. Ámbito de aplicación",
    "Se aplica a todos los centros de trabajo de la empresa en España.",
]
TEXTO_OCR = (
    "Artículo 3.- Vigencia\n\nEl convenio tendrá una vigencia de dos años desde su firma.\n"
)


class FakeIndexer:
    """Indexador en memoria: registra qué se indexó, con qué metadatos y qué se purgó."""

    def __init__(self) -> None:
        self.indexed: list[tuple[str, dict[str, object], list[str]]] = []
        self.purged: list[tuple[str, str]] = []

    def index_chunks(self, chunks, **kwargs) -> int:
        self.indexed.append((chunks[0].doc_id, kwargs, [c.text for c in chunks]))
        return len(chunks)

    def purge_stale_points(self, doc_id: str, doc_sha256: str) -> None:
        self.purged.append((doc_id, doc_sha256))


class FakeEngine:
    def __init__(self, text: str = TEXTO_OCR) -> None:
        self.text = text
        self.calls: list[str] = []

    def recognize(self, image: bytes, *, suffix: str = ".png") -> str:
        self.calls.append(suffix)
        return self.text


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        postgres_dsn=f"sqlite:///{tmp_path / 'registro.db'}",
        data_dir=tmp_path / "data",
    )


@pytest.fixture()
def indexer(monkeypatch: pytest.MonkeyPatch) -> FakeIndexer:
    fake = FakeIndexer()
    monkeypatch.setattr(pipeline, "_build_indexer", lambda settings: fake)
    return fake


@pytest.fixture()
def engine(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    """Motor OCR simulado en lugar del Tesseract real (el CI no lo tiene)."""
    fake = FakeEngine()
    monkeypatch.setattr(pipeline, "build_ocr_engine", lambda settings: fake)
    return fake


@pytest.fixture()
def inbox(tmp_path: Path) -> Path:
    carpeta = tmp_path / "inbox"
    carpeta.mkdir()
    return carpeta


def _png_bytes() -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("L", (8, 8), color=255).save(buffer, format="PNG")
    return buffer.getvalue()


def test_ingesta_local_indexa_un_pdf_con_capa_de_texto(
    settings: Settings, indexer: FakeIndexer, inbox: Path, pdf_builder: PdfBuilder
) -> None:
    pdf = pdf_builder([PAGINA_CON_TEXTO])
    (inbox / "Convenio 2024.pdf").write_bytes(pdf)

    report = ingest_local_files([inbox], settings)

    assert report.as_dict() == {
        "source": "local",
        "processed": 1,
        "skipped": 0,
        "errors": 0,
        "empty": 0,
        "total_chunks": 2,
        "error_ids": [],
        "empty_ids": [],
    }
    doc_id, kwargs, textos = indexer.indexed[0]
    assert doc_id.startswith("local:convenio-2024-")
    assert kwargs["fuente"] == "local"
    assert kwargs["tipo_norma"] == "documento"
    assert kwargs["titulo_norma"] == "Convenio 2024"
    assert kwargs["rango"] == "" and kwargs["url_oficial"] == ""
    assert kwargs["doc_sha256"], "cada punto lleva el sello de la versión del fichero"
    assert textos == [
        "El presente convenio regula las condiciones de trabajo del personal.",
        "Se aplica a todos los centros de trabajo de la empresa en España.",
    ]
    # Barrido de versiones anteriores DESPUÉS del upsert, con el mismo sello.
    assert indexer.purged == [(doc_id, kwargs["doc_sha256"])]

    registry = IngestionRegistry(settings.postgres_dsn)
    assert registry.counts_by_status() == {STATUS_PROCESSED: 1}
    crudo = settings.data_dir / "raw" / "local" / (doc_id.removeprefix("local:") + ".pdf")
    assert crudo.read_bytes() == pdf, "el fichero original se conserva para re-indexar"


def test_reingesta_local_es_idempotente_salvo_con_force(
    settings: Settings, indexer: FakeIndexer, inbox: Path, pdf_builder: PdfBuilder
) -> None:
    (inbox / "convenio.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO]))
    ingest_local_files([inbox], settings)

    segunda = ingest_local_files([inbox], settings)
    assert (segunda.processed, segunda.skipped) == (0, 1)
    assert len(indexer.indexed) == 1

    forzada = ingest_local_files([inbox], settings, force=True)
    assert (forzada.processed, forzada.skipped) == (1, 0)
    assert len(indexer.indexed) == 2


def test_un_fichero_modificado_se_reprocesa_y_barre_la_version_anterior(
    settings: Settings, indexer: FakeIndexer, inbox: Path, pdf_builder: PdfBuilder
) -> None:
    fichero = inbox / "convenio.pdf"
    fichero.write_bytes(pdf_builder([PAGINA_CON_TEXTO]))
    ingest_local_files([inbox], settings)
    fichero.write_bytes(pdf_builder([PAGINA_CON_TEXTO + ["Artículo 3. Vigencia", "Dos años."]]))

    report = ingest_local_files([inbox], settings)

    assert report.processed == 1
    (doc_id, _, _), (mismo_id, kwargs, _) = indexer.indexed
    assert doc_id == mismo_id, "misma ruta => mismo documento, nueva versión"
    assert indexer.purged[-1] == (doc_id, kwargs["doc_sha256"])
    assert indexer.purged[0][1] != indexer.purged[1][1]


def test_pdf_escaneado_sin_ocr_queda_sin_contenido_y_no_se_cae(
    settings: Settings, indexer: FakeIndexer, inbox: Path, pdf_builder: PdfBuilder
) -> None:
    """Con OCR apagado (por defecto) un escaneo no es un error: queda ``sin_contenido``."""
    (inbox / "escaneo.pdf").write_bytes(pdf_builder([[], []]))

    report = ingest_local_files([inbox], settings)

    assert (report.processed, report.empty, report.errors) == (0, 1, 0)
    assert report.empty_ids[0].startswith("local:escaneo-")
    assert indexer.indexed == []
    registry = IngestionRegistry(settings.postgres_dsn)
    assert registry.counts_by_status() == {STATUS_NO_CONTENT: 1}
    # Sigue siendo candidato: activar el OCR y relanzar lo recupera.
    assert registry.should_process(report.empty_ids[0], "cualquier-sha") is True


def test_pdf_escaneado_con_ocr_se_indexa(
    settings: Settings,
    indexer: FakeIndexer,
    engine: FakeEngine,
    inbox: Path,
    pdf_builder: PdfBuilder,
    caplog: pytest.LogCaptureFixture,
) -> None:
    (inbox / "escaneo.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO, []]))

    with caplog.at_level("INFO", logger="normarag.ingestion.pipeline"):
        report = ingest_local_files([inbox], settings)

    assert (report.processed, report.total_chunks) == (1, 3)
    assert engine.calls == [".png"], "solo la página sin capa de texto pasa por el OCR"
    _, _, textos = indexer.indexed[0]
    assert textos[-1] == "El convenio tendrá una vigencia de dos años desde su firma."
    assert "2 página(s), 1 por OCR, 3 artículo(s), 3 fragmentos" in caplog.text


def test_imagen_solo_se_indexa_con_ocr(
    settings: Settings, indexer: FakeIndexer, inbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (inbox / "resolucion.png").write_bytes(_png_bytes())

    sin_ocr = ingest_local_files([inbox], settings)
    assert (sin_ocr.empty, sin_ocr.processed) == (1, 0)
    registry = IngestionRegistry(settings.postgres_dsn)
    assert registry.counts_by_status() == {STATUS_NO_CONTENT: 1}

    fake = FakeEngine("Resolución de la alcaldía.\nSe concede la licencia solicitada.")
    monkeypatch.setattr(pipeline, "build_ocr_engine", lambda settings: fake)
    con_ocr = ingest_local_files([inbox], settings)
    assert (con_ocr.processed, con_ocr.total_chunks) == (1, 1)
    assert fake.calls == [".png"]
    doc_id, _, textos = indexer.indexed[0]
    assert doc_id.startswith("local:resolucion-")
    # Las líneas de un mismo bloque se refluyen en un párrafo.
    assert textos == ["Resolución de la alcaldía. Se concede la licencia solicitada."]
    assert registry.counts_by_status() == {STATUS_PROCESSED: 1}
    assert (settings.data_dir / "raw" / "local" / (doc_id.removeprefix("local:") + ".png")).exists()


def test_ocr_activo_sin_binario_falla_antes_de_tocar_ningun_documento(
    settings: Settings,
    indexer: FakeIndexer,
    inbox: Path,
    pdf_builder: PdfBuilder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Un fallo por documento habría llenado el registro de errores idénticos."""
    (inbox / "a.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO]))
    monkeypatch.setattr(ocr.shutil, "which", lambda command: None)
    settings = settings.model_copy(update={"ocr_enabled": True})

    with pytest.raises(OcrUnavailableError, match="tesseract"):
        ingest_local_files([inbox], settings)

    assert indexer.indexed == []
    assert IngestionRegistry(settings.postgres_dsn).counts_by_status() == {}


def test_sin_el_grupo_ocr_la_ingesta_de_pdf_falla_con_el_paquete_a_instalar(
    settings: Settings,
    indexer: FakeIndexer,
    inbox: Path,
    pdf_builder: PdfBuilder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (inbox / "a.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO]))
    monkeypatch.setitem(sys.modules, "pypdfium2", None)

    with pytest.raises(OcrUnavailableError, match=r"pip install 'normarag\[ocr\]'"):
        ingest_local_files([inbox], settings)
    assert IngestionRegistry(settings.postgres_dsn).counts_by_status() == {}


def test_un_fichero_corrupto_no_tumba_el_lote(
    settings: Settings, indexer: FakeIndexer, inbox: Path, pdf_builder: PdfBuilder
) -> None:
    (inbox / "a-roto.pdf").write_bytes(b"%PDF-1.4 esto no es un PDF de verdad")
    (inbox / "b-bueno.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO]))

    report = ingest_local_files([inbox], settings)

    assert (report.processed, report.errors) == (1, 1)
    assert report.error_ids[0].startswith("local:a-roto-")
    assert len(indexer.indexed) == 1
    registry = IngestionRegistry(settings.postgres_dsn)
    assert registry.counts_by_status() == {STATUS_ERROR: 1, STATUS_PROCESSED: 1}
    # El fichero en error vuelve a intentarse en la siguiente pasada.
    assert registry.should_process(report.error_ids[0], "cualquier-sha") is True


def test_skip_index_marca_parsed_y_no_indexa(
    settings: Settings, indexer: FakeIndexer, inbox: Path, pdf_builder: PdfBuilder
) -> None:
    (inbox / "a.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO]))
    report = ingest_local_files([inbox], settings, skip_index=True)
    assert report.processed == 1
    assert indexer.indexed == [] and indexer.purged == []
    assert IngestionRegistry(settings.postgres_dsn).counts_by_status() == {STATUS_PARSED: 1}


def test_directorio_sin_ficheros_admitidos_devuelve_informe_vacio(
    settings: Settings, indexer: FakeIndexer, inbox: Path
) -> None:
    (inbox / "leeme.txt").write_text("nada", encoding="utf-8")
    report = ingest_local_files([inbox], settings)
    assert report.as_dict()["processed"] == 0 and report.source == "local"
    assert not (settings.data_dir / "raw").exists()


def test_run_ingest_sync_local_exige_rutas_y_devuelve_el_informe(
    settings: Settings, indexer: FakeIndexer, inbox: Path, pdf_builder: PdfBuilder
) -> None:
    with pytest.raises(ValueError, match="--path"):
        run_ingest_sync("local", paths=["", "  "], settings=settings)
    with pytest.raises(ValueError, match="'local'"):
        run_ingest_sync("ftp", settings=settings)

    (inbox / "a.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO]))
    informe = run_ingest_sync("local", paths=[str(inbox)], settings=settings)
    assert informe["source"] == "local" and informe["processed"] == 1
