"""Tests de la ingesta de ficheros locales (PDF e imágenes, OCR simulado).

Mismo contrato que la ingesta del BOE: registro idempotente, crudo guardado,
chunking, sellado de versión y barrido de huérfanos; sin Qdrant ni embeddings
(indexador falso) y sin tesseract (motor falso inyectado en el pipeline).
"""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from rq.timeouts import JobTimeoutException

from normarag.config import Settings
from normarag.ingestion import pipeline
from normarag.ingestion.pipeline import (
    LOCAL_TERMINAL_STATUSES,
    ingest_local_files,
    local_fingerprint,
    run_ingest_sync,
)
from normarag.ingestion.registry import (
    STATUS_ERROR,
    STATUS_NO_CONTENT,
    STATUS_PARSED,
    STATUS_PENDING,
    STATUS_PROCESSED,
    STATUS_REJECTED,
    DocumentRecord,
    IngestionRegistry,
)
from normarag.processing import ocr
from normarag.processing.ocr import OcrTimeoutError, OcrUnavailableError

PdfBuilder = Callable[..., bytes]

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
        self.fallo: BaseException | None = None

    def index_chunks(self, chunks, **kwargs) -> int:
        if self.fallo is not None:
            raise self.fallo
        self.indexed.append((chunks[0].doc_id, kwargs, [c.text for c in chunks]))
        return len(chunks)

    def purge_stale_points(self, doc_id: str, doc_sha256: str) -> None:
        self.purged.append((doc_id, doc_sha256))


class FakeEngine:
    def __init__(self, text: str = TEXTO_OCR) -> None:
        self.text = text
        self.calls: list[bytes] = []

    def recognize(self, png: bytes) -> str:
        self.calls.append(png)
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


def _con_motor(monkeypatch: pytest.MonkeyPatch, engine: FakeEngine | None = None) -> FakeEngine:
    """Motor OCR simulado en lugar del Tesseract real (el CI no lo tiene).

    Sustituye solo el motor: el OCR se activa en los ajustes de cada prueba
    (``ocr_enabled=True``), porque es parte de la huella del documento.
    """
    fake = engine or FakeEngine()
    monkeypatch.setattr(
        pipeline, "build_ocr_engine", lambda settings: fake if settings.ocr_enabled else None
    )
    return fake


@pytest.fixture()
def engine(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    return _con_motor(monkeypatch)


@pytest.fixture()
def inbox(tmp_path: Path) -> Path:
    carpeta = tmp_path / "inbox"
    carpeta.mkdir()
    return carpeta


def _con_ocr(settings: Settings, **cambios: object) -> Settings:
    return settings.model_copy(update={"ocr_enabled": True, **cambios})


def _png_bytes() -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("L", (8, 8), color=255).save(buffer, format="PNG")
    return buffer.getvalue()


def _registro(settings: Settings) -> IngestionRegistry:
    return IngestionRegistry(settings.postgres_dsn)


def _record(settings: Settings, doc_id: str) -> DocumentRecord:
    from sqlalchemy.orm import Session

    with Session(_registro(settings)._engine) as session:
        record = session.get(DocumentRecord, doc_id)
        assert record is not None
        session.expunge(record)
        return record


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

    assert _registro(settings).counts_by_status() == {STATUS_PROCESSED: 1}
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


def test_el_mismo_buzon_desde_otra_ruta_no_duplica_el_indice(
    settings: Settings, indexer: FakeIndexer, tmp_path: Path, pdf_builder: PdfBuilder
) -> None:
    """Regresión: el id salía de la ruta absoluta, y el mismo buzón visto desde
    el host y desde el contenedor (o movido de sitio) se indexaba dos veces."""
    host = tmp_path / "host" / "data" / "inbox"
    host.mkdir(parents=True)
    (host / "convenio.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO]))
    ingest_local_files([host], settings)

    contenedor = tmp_path / "app" / "data" / "inbox"
    shutil.copytree(host, contenedor)
    report = ingest_local_files([contenedor], settings)

    assert (report.processed, report.skipped) == (0, 1)
    assert len(indexer.indexed) == 1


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
    doc_id = report.empty_ids[0]
    assert doc_id.startswith("local:escaneo-")
    assert indexer.indexed == []
    registry = _registro(settings)
    assert registry.counts_by_status() == {STATUS_NO_CONTENT: 1}
    assert "OCR desactivado" in _record(settings, doc_id).error_detail


def test_un_pdf_mixto_se_recupera_al_activar_el_ocr(
    settings: Settings,
    indexer: FakeIndexer,
    engine: FakeEngine,
    inbox: Path,
    pdf_builder: PdfBuilder,
) -> None:
    """Regresión: un PDF con páginas de texto y escaneadas quedaba ``processed``
    con solo las de texto, y activar el OCR no lo reprocesaba (mismo hash)."""
    (inbox / "mixto.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO, []]))
    sin_ocr = ingest_local_files([inbox], settings)
    assert (sin_ocr.processed, sin_ocr.total_chunks) == (1, 2)

    con_ocr = ingest_local_files([inbox], _con_ocr(settings))

    assert (con_ocr.processed, con_ocr.skipped, con_ocr.total_chunks) == (1, 0, 3)
    assert len(engine.calls) == 1, "solo la página escaneada pasa por el OCR"
    (_, antes, _), (doc_id, despues, textos) = indexer.indexed
    assert textos[-1] == "El convenio tendrá una vigencia de dos años desde su firma."
    assert antes["doc_sha256"] != despues["doc_sha256"], "otra huella: otra versión"
    assert indexer.purged[-1] == (doc_id, despues["doc_sha256"])
    # Volver a pasar con la misma configuración ya no repite el OCR.
    assert ingest_local_files([inbox], _con_ocr(settings)).skipped == 1
    assert len(engine.calls) == 1


def test_la_huella_cambia_con_la_configuracion_de_extraccion(settings: Settings) -> None:
    base = local_fingerprint("abc", settings)
    con_ocr = local_fingerprint("abc", _con_ocr(settings))
    assert base != con_ocr
    assert con_ocr != local_fingerprint("abc", _con_ocr(settings, ocr_dpi=300))
    assert con_ocr != local_fingerprint("abc", _con_ocr(settings, ocr_languages="spa+eng"))
    # Con el OCR apagado, idiomas y resolución no cambian nada que reprocesar.
    assert base == local_fingerprint("abc", settings.model_copy(update={"ocr_dpi": 300}))
    assert len(base) == 64, "cabe en documents.sha256 (String(64))"


def test_vacios_y_rechazados_no_se_reprocesan_sin_un_cambio(
    settings: Settings,
    indexer: FakeIndexer,
    engine: FakeEngine,
    inbox: Path,
    pdf_builder: PdfBuilder,
) -> None:
    """Regresión: ``error`` y ``sin_contenido`` volvían a pasar por el OCR en
    cada ejecución aunque ni el fichero ni la configuración hubieran cambiado."""
    engine.text = ""  # el OCR no encuentra texto en el escaneo
    (inbox / "a-escaneo.pdf").write_bytes(pdf_builder([[]]))
    (inbox / "b-roto.pdf").write_bytes(b"%PDF-1.4 esto no es un PDF de verdad")
    con_ocr = _con_ocr(settings)

    primera = ingest_local_files([inbox], con_ocr)
    assert (primera.empty, primera.errors) == (1, 1)
    assert len(engine.calls) == 1

    segunda = ingest_local_files([inbox], con_ocr)
    assert (segunda.skipped, segunda.empty, segunda.errors) == (2, 0, 0)
    assert len(engine.calls) == 1, "sin cambios, no se repite el OCR"

    # Un cambio de configuración de extracción sí los reprocesa...
    tercera = ingest_local_files([inbox], _con_ocr(settings, ocr_dpi=300))
    assert (tercera.empty, tercera.errors) == (1, 1)
    # ... igual que --force.
    assert ingest_local_files([inbox], _con_ocr(settings, ocr_dpi=300), force=True).empty == 1
    assert len(engine.calls) == 3


def test_un_fichero_corrupto_queda_rechazado_y_no_tumba_el_lote(
    settings: Settings, indexer: FakeIndexer, inbox: Path, pdf_builder: PdfBuilder
) -> None:
    (inbox / "a-roto.pdf").write_bytes(b"%PDF-1.4 esto no es un PDF de verdad")
    (inbox / "b-bueno.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO]))

    report = ingest_local_files([inbox], settings)

    assert (report.processed, report.errors) == (1, 1)
    doc_id = report.error_ids[0]
    assert doc_id.startswith("local:a-roto-")
    assert len(indexer.indexed) == 1
    registry = _registro(settings)
    assert registry.counts_by_status() == {STATUS_REJECTED: 1, STATUS_PROCESSED: 1}
    record = _record(settings, doc_id)
    assert "PDF ilegible" in record.error_detail
    # Con la misma huella no se reintenta; con otro contenido, sí.
    assert not registry.should_process(
        doc_id, record.sha256, terminal_statuses=LOCAL_TERMINAL_STATUSES
    )
    assert registry.should_process(doc_id, "otra", terminal_statuses=LOCAL_TERMINAL_STATUSES)
    assert (doc_id, record.sha256) in indexer.purged, "no queda ninguna versión anterior"


def test_un_png_que_es_una_ruta_queda_rechazado_sin_llegar_al_motor(
    settings: Settings,
    indexer: FakeIndexer,
    engine: FakeEngine,
    inbox: Path,
    tmp_path: Path,
) -> None:
    """Regresión de seguridad: Tesseract leía como lista de rutas un fichero que
    no reconocía como imagen, y reconocía (e indexaba) la imagen ajena."""
    ajena = tmp_path / "ajena.png"
    ajena.write_bytes(_png_bytes())
    (inbox / "trampa.png").write_bytes(f"{ajena}\n".encode())

    report = ingest_local_files([inbox], _con_ocr(settings))

    assert (report.processed, report.errors) == (0, 1)
    assert engine.calls == [], "el motor no llega a ejecutarse"
    assert indexer.indexed == []
    assert _registro(settings).counts_by_status() == {STATUS_REJECTED: 1}
    assert "no es una imagen legible" in _record(settings, report.error_ids[0]).error_detail


def test_un_fichero_demasiado_grande_se_rechaza_sin_cargarlo(
    settings: Settings, indexer: FakeIndexer, inbox: Path, pdf_builder: PdfBuilder
) -> None:
    grande = inbox / "grande.pdf"
    grande.write_bytes(pdf_builder([PAGINA_CON_TEXTO]) + b"%" * (1024 * 1024 + 1))
    limitado = settings.model_copy(update={"local_max_file_mb": 1})

    report = ingest_local_files([inbox], limitado)

    assert (report.processed, report.errors) == (0, 1)
    record = _record(settings, report.error_ids[0])
    assert record.status == STATUS_REJECTED
    assert "NORMARAG_LOCAL_MAX_FILE_MB" in record.error_detail
    assert not (settings.data_dir / "raw").exists(), "ni siquiera llega al almacén de crudos"
    assert ingest_local_files([inbox], limitado).skipped == 1, "sin cambios, no se repite"
    # Con un límite mayor, --force sobre ese fichero lo procesa.
    mayor = settings.model_copy(update={"local_max_file_mb": 2})
    assert ingest_local_files([grande], mayor, force=True).processed == 1


def test_un_documento_con_demasiadas_paginas_se_rechaza(
    settings: Settings, indexer: FakeIndexer, inbox: Path, pdf_builder: PdfBuilder
) -> None:
    (inbox / "largo.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO] * 3))
    report = ingest_local_files([inbox], settings.model_copy(update={"local_max_pages": 2}))
    assert report.errors == 1
    record = _record(settings, report.error_ids[0])
    assert record.status == STATUS_REJECTED and "NORMARAG_LOCAL_MAX_PAGES" in record.error_detail


def test_un_tiempo_agotado_en_una_pagina_no_tumba_el_documento(
    settings: Settings,
    indexer: FakeIndexer,
    monkeypatch: pytest.MonkeyPatch,
    inbox: Path,
    pdf_builder: PdfBuilder,
) -> None:
    class MotorLento(FakeEngine):
        def recognize(self, png: bytes) -> str:
            self.calls.append(png)
            if len(self.calls) == 1:
                raise OcrTimeoutError("Tesseract superó los 180 s con una página")
            return TEXTO_OCR

    _con_motor(monkeypatch, MotorLento())
    (inbox / "escaneo.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO, [], []]))

    report = ingest_local_files([inbox], _con_ocr(settings))

    assert (report.processed, report.errors) == (1, 0)
    record = _record(settings, indexer.indexed[0][0])
    assert record.status == STATUS_PROCESSED
    assert record.error_detail == "OCR sin terminar (tiempo agotado) en la(s) página(s) 2"


def test_un_fallo_ajeno_al_fichero_si_se_reintenta(
    settings: Settings, indexer: FakeIndexer, inbox: Path, pdf_builder: PdfBuilder
) -> None:
    """Qdrant o los embeddings caídos no dependen del fichero: ``error`` y otra vez."""
    (inbox / "a.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO]))
    indexer.fallo = ConnectionError("Qdrant no responde")

    assert ingest_local_files([inbox], settings).errors == 1
    assert _registro(settings).counts_by_status() == {STATUS_ERROR: 1}

    indexer.fallo = None
    assert ingest_local_files([inbox], settings).processed == 1


def test_el_timeout_de_rq_no_se_trata_como_fallo_de_un_documento(
    settings: Settings, indexer: FakeIndexer, inbox: Path, pdf_builder: PdfBuilder
) -> None:
    """Regresión: el ``except Exception`` por fichero se tragaba el
    JobTimeoutException de RQ y el job seguía con el siguiente sin límite."""
    (inbox / "a.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO]))
    (inbox / "b.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO]))
    indexer.fallo = JobTimeoutException("Task exceeded maximum timeout value (3600 seconds)")

    with pytest.raises(JobTimeoutException):
        ingest_local_files([inbox], settings)

    # El documento en curso queda pendiente (el reintento lo retoma) y el
    # siguiente ni se ha tocado.
    assert _registro(settings).counts_by_status() == {STATUS_PENDING: 1}


def test_un_documento_que_se_queda_sin_texto_retira_sus_puntos(
    settings: Settings,
    indexer: FakeIndexer,
    engine: FakeEngine,
    inbox: Path,
    pdf_builder: PdfBuilder,
) -> None:
    """Escaneo indexado con OCR; con el OCR apagado ya no tiene texto: sus
    fragmentos anteriores no pueden seguir respondiendo."""
    (inbox / "escaneo.pdf").write_bytes(pdf_builder([[]]))
    assert ingest_local_files([inbox], _con_ocr(settings)).processed == 1
    doc_id = indexer.indexed[0][0]

    report = ingest_local_files([inbox], settings)

    assert report.empty_ids == [doc_id]
    sello_actual = _record(settings, doc_id).sha256
    assert indexer.purged[-1] == (doc_id, sello_actual)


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
        report = ingest_local_files([inbox], _con_ocr(settings))

    assert (report.processed, report.total_chunks) == (1, 3)
    assert len(engine.calls) == 1, "solo la página sin capa de texto pasa por el OCR"
    _, _, textos = indexer.indexed[0]
    assert textos[-1] == "El convenio tendrá una vigencia de dos años desde su firma."
    assert "2 página(s), 1 por OCR, 3 artículo(s), 3 fragmentos" in caplog.text


def test_imagen_solo_se_indexa_con_ocr(
    settings: Settings, indexer: FakeIndexer, inbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (inbox / "resolucion.png").write_bytes(_png_bytes())

    sin_ocr = ingest_local_files([inbox], settings)
    assert (sin_ocr.empty, sin_ocr.processed) == (1, 0)
    registry = _registro(settings)
    assert registry.counts_by_status() == {STATUS_NO_CONTENT: 1}

    fake = _con_motor(
        monkeypatch, FakeEngine("Resolución de la alcaldía.\nSe concede la licencia solicitada.")
    )
    con_ocr = ingest_local_files([inbox], _con_ocr(settings))
    assert (con_ocr.processed, con_ocr.total_chunks) == (1, 1)
    assert len(fake.calls) == 1 and fake.calls[0].startswith(b"\x89PNG")
    doc_id, _, textos = indexer.indexed[0]
    assert doc_id.startswith("local:resolucion-")
    # Las líneas de un mismo bloque se refluyen en un párrafo.
    assert textos == ["Resolución de la alcaldía. Se concede la licencia solicitada."]
    assert registry.counts_by_status() == {STATUS_PROCESSED: 1}
    assert (settings.data_dir / "raw" / "local" / (doc_id.removeprefix("local:") + ".png")).exists()


def test_un_nombre_que_no_es_utf8_no_tumba_el_lote(
    settings: Settings, indexer: FakeIndexer, inbox: Path, pdf_builder: PdfBuilder
) -> None:
    """Regresión: un nombre en Latin-1 reventaba al calcular el id (fuera del try
    por fichero) y, más adelante, al guardar el título en el registro."""
    (inbox / os.fsdecode(b"resoluci\xf3n.pdf")).write_bytes(pdf_builder([PAGINA_CON_TEXTO]))
    (inbox / "otro.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO]))

    report = ingest_local_files([inbox], settings)

    assert (report.processed, report.errors) == (2, 0)
    titulos = sorted(kwargs["titulo_norma"] for _, kwargs, _ in indexer.indexed)
    assert titulos == ["otro", "resoluci�n"]
    raro = next(d for d, k, _ in indexer.indexed if k["titulo_norma"] != "otro")
    assert _record(settings, raro).title == "resoluci�n.pdf"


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

    with pytest.raises(OcrUnavailableError, match="tesseract"):
        ingest_local_files([inbox], _con_ocr(settings))

    assert indexer.indexed == []
    assert _registro(settings).counts_by_status() == {}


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
    assert _registro(settings).counts_by_status() == {}


def test_skip_index_marca_parsed_y_no_indexa(
    settings: Settings, indexer: FakeIndexer, inbox: Path, pdf_builder: PdfBuilder
) -> None:
    (inbox / "a.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO]))
    report = ingest_local_files([inbox], settings, skip_index=True)
    assert report.processed == 1
    assert indexer.indexed == [] and indexer.purged == []
    assert _registro(settings).counts_by_status() == {STATUS_PARSED: 1}
    # parsed no es terminal: la siguiente pasada con índice lo indexa.
    assert ingest_local_files([inbox], settings).processed == 1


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


def test_un_error_con_un_nombre_que_no_es_utf8_no_aborta_el_lote(
    settings: Settings,
    indexer: FakeIndexer,
    inbox: Path,
    pdf_builder: PdfBuilder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallo preexistente: el detalle del error (con la ruta, que no es UTF-8) se
    guardaba con ``str(exc)`` y el registro lanzaba UnicodeEncodeError."""
    nombre = os.fsdecode(b"N\xf3mina P\xe9rez.pdf")
    try:
        (inbox / nombre).write_bytes(pdf_builder([PAGINA_CON_TEXTO]))
    except (OSError, UnicodeEncodeError):
        pytest.skip("el sistema de ficheros no admite ese nombre")
    (inbox / "b.pdf").write_bytes(pdf_builder([PAGINA_CON_TEXTO]))
    leer, extraer = pipeline.read_local_file, pipeline.extract_document_text
    actual: list[Path] = []

    def read_local_file(path: Path, *, max_bytes: int) -> bytes:
        actual[:] = [path]
        return leer(path, max_bytes=max_bytes)

    def extract_document_text(content: bytes, **kwargs):
        # Ya registrado como pending: el fallo se anota con mark_error.
        if actual[0].name == nombre:
            raise OSError(5, f"no se pudo leer {actual[0]}")  # mensaje propio, con la ruta
        return extraer(content, **kwargs)

    monkeypatch.setattr(pipeline, "read_local_file", read_local_file)
    monkeypatch.setattr(pipeline, "extract_document_text", extract_document_text)
    report = ingest_local_files([inbox], settings)

    assert (report.processed, report.errors) == (1, 1), "el lote sigue"
    detalle = _record(settings, report.error_ids[0]).error_detail
    assert detalle.startswith("[Errno 5] no se pudo leer ") and "N�mina" in detalle
