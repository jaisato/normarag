"""Tests de idempotencia del registro de ingesta (SQLite en fichero temporal)."""

from __future__ import annotations

from pathlib import Path

from normarag.ingestion.registry import IngestionRegistry


def _registry(tmp_path: Path) -> IngestionRegistry:
    return IngestionRegistry(f"sqlite:///{tmp_path / 'registro.db'}")


def test_flujo_idempotente(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    doc_id, sha = "BOE-A-2026-12345", "f" * 64

    assert registry.should_process(doc_id, sha) is True  # nuevo
    registry.register_pending(doc_id, source="boe", sha256=sha, title="Ley 5/2026")
    assert registry.should_process(doc_id, sha) is True  # pendiente, no terminado

    registry.mark_processed(doc_id)
    assert registry.should_process(doc_id, sha) is False  # ya procesado, mismo hash
    assert registry.should_process(doc_id, "0" * 64) is True  # consolidación: hash nuevo


def test_error_permite_reproceso(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    doc_id, sha = "BOE-A-2026-77777", "a" * 64
    registry.register_pending(doc_id, source="boe", sha256=sha)
    registry.mark_error(doc_id, "fallo de parsing")
    assert registry.should_process(doc_id, sha) is True
    counts = registry.counts_by_status()
    assert counts.get("error") == 1


def test_los_estados_terminales_son_configurables(tmp_path: Path) -> None:
    """La ingesta local no repite el OCR de un documento vacío o rechazado con la
    misma huella; el BOE sigue reintentándolo todo salvo lo procesado."""
    registry = _registry(tmp_path)
    locales = ("processed", "sin_contenido", "rechazado")
    for doc_id, marcar in (
        ("local:vacio-00000001", lambda d: registry.mark_no_content(d, "sin texto")),
        ("local:roto-00000002", lambda d: registry.mark_rejected(d, "PDF ilegible")),
    ):
        registry.register_pending(doc_id, source="local", sha256="b" * 64)
        marcar(doc_id)
        assert registry.should_process(doc_id, "b" * 64) is True  # semántica del BOE
        assert registry.should_process(doc_id, "b" * 64, terminal_statuses=locales) is False
        assert registry.should_process(doc_id, "c" * 64, terminal_statuses=locales) is True
    assert registry.counts_by_status() == {"sin_contenido": 1, "rechazado": 1}


def test_un_aviso_se_guarda_aunque_el_documento_se_procese(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    registry.register_pending("local:x-00000003", source="local", sha256="d" * 64)
    registry.mark_processed("local:x-00000003", "OCR sin terminar en la página 2")
    assert registry.should_process("local:x-00000003", "d" * 64) is False


# --- ingesta programada por día (tabla ingest_runs) --------------------------


def test_estado_de_un_dia_se_crea_y_se_actualiza(tmp_path: Path) -> None:
    import datetime as dt

    from normarag.ingestion.registry import RUN_ENQUEUED, RUN_PROCESSED, RUN_RUNNING

    registry = _registry(tmp_path)
    dia = dt.date(2026, 8, 20)
    assert registry.run_statuses("boe", [dia]) == {}

    registry.record_run("boe", dia, RUN_ENQUEUED, job_id="job-1")
    estado = registry.run_statuses("boe", [dia])[dia]
    assert estado.status == RUN_ENQUEUED
    assert 0.0 <= estado.age_seconds < 60.0

    # El worker marca "running" sin conocer el job id: se conserva.
    registry.record_run("boe", dia, RUN_RUNNING)
    registry.record_run("boe", dia, RUN_PROCESSED, processed=12, errors=0)
    assert registry.run_statuses("boe", [dia])[dia].status == RUN_PROCESSED
    assert registry.last_successful_run_date("boe") == dia


def test_los_estados_no_se_mezclan_entre_fuentes_ni_dias(tmp_path: Path) -> None:
    import datetime as dt

    from normarag.ingestion.registry import RUN_ERROR, RUN_PROCESSED

    registry = _registry(tmp_path)
    d19, d20, d21 = dt.date(2026, 8, 19), dt.date(2026, 8, 20), dt.date(2026, 8, 21)
    registry.record_run("boe", d19, RUN_PROCESSED)
    registry.record_run("boe", d20, RUN_ERROR, detail="3 documento(s) con error")
    registry.record_run("arxiv", d21, RUN_PROCESSED)

    estados = registry.run_statuses("boe", [d19, d20, d21])
    assert set(estados) == {d19, d20}
    assert estados[d20].status == RUN_ERROR
    # El último éxito es por fuente: el del 21 es de arXiv.
    assert registry.last_successful_run_date("boe") == d19
    assert registry.last_successful_run_date("arxiv") == d21
    assert registry.last_successful_run_date("eurlex") is None
    assert registry.run_statuses("boe", []) == {}


def test_los_errores_del_registro_no_llevan_sus_parametros(tmp_path: Path) -> None:
    """El mensaje de un error de SQLAlchemy incluye los parámetros de la sentencia
    (el título, que en un fichero local es su nombre) y acaba en los logs de la
    ingesta y del worker: solo con la captura activa (para depurar)."""
    import pytest
    from sqlalchemy import insert
    from sqlalchemy.exc import IntegrityError

    from normarag import privacy
    from normarag.ingestion.registry import DocumentRecord

    fila = {"id": "local:x-1a2b3c4d", "source": "local", "sha256": "s",
            "title": "Nomina CENTINELA_TITULO.pdf"}
    for captura, visible in ((False, False), (True, True)):
        privacy.set_capture_content(captura)
        registro = IngestionRegistry(f"sqlite:///{tmp_path / f'r{captura}.db'}")
        with registro._engine.begin() as conexion:
            conexion.execute(insert(DocumentRecord), [fila])
        with pytest.raises(IntegrityError) as fallo, registro._engine.begin() as conexion:
            conexion.execute(insert(DocumentRecord), [fila])
        assert ("CENTINELA_TITULO" in str(fallo.value)) is visible
        assert ("hidden due to hide_parameters" in str(fallo.value)) is not visible


def test_un_detalle_con_un_nombre_que_no_es_utf8_se_guarda(tmp_path: Path) -> None:
    """El mensaje de un OSError con un nombre que no es UTF-8 lleva surrogates: al
    guardarlo, sqlite3 (y psycopg) lanzaban UnicodeEncodeError y abortaban el lote."""
    import os

    from normarag.ingestion.registry import DETAIL_MAX_CHARS, DocumentRecord, storable_text

    registro = IngestionRegistry(f"sqlite:///{tmp_path / 'r.db'}")
    nombre = os.fsdecode(b"N\xf3mina P\xe9rez.pdf")
    registro.register_pending("local:nomina-1a2b3c4d", source="local", sha256="s", title=nombre)
    detalle = f"[Errno 5] no se pudo leer {nombre!s} \ud800"
    registro.mark_error("local:nomina-1a2b3c4d", detalle)
    registro.record_run("boe", __import__("datetime").date(2026, 8, 20), "error", detail=detalle)

    from sqlalchemy.orm import Session

    with Session(registro._engine) as sesion:
        fila = sesion.get(DocumentRecord, "local:nomina-1a2b3c4d")
        assert fila is not None
        assert fila.status == "error"
        assert fila.error_detail == "[Errno 5] no se pudo leer N�mina P�rez.pdf ?"
        assert fila.title == "N�mina P�rez.pdf"
    assert len(storable_text("x" * 5000)) == DETAIL_MAX_CHARS
    assert storable_text("Nómina", limit=None) == "Nómina"
