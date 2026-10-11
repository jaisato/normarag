"""Tests del CLI de ingesta (ingestion/run.py): argumentos, códigos de salida y mensajes."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from normarag.ingestion import run
from normarag.processing.ocr import OcrUnavailableError


def _pipeline_falso(monkeypatch: pytest.MonkeyPatch, resultado=None, error=None):
    llamadas: list[tuple[str, dict]] = []

    def _run(source, **kwargs):
        llamadas.append((source, kwargs))
        if error is not None:
            raise error
        return resultado

    monkeypatch.setattr("normarag.ingestion.pipeline.run_ingest_sync", _run)
    return llamadas


def test_source_local_exige_al_menos_un_path(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        run.main(["--source", "local"])
    assert excinfo.value.code == 2
    assert "--source local requiere al menos un --path" in capsys.readouterr().err


def test_el_cli_local_pasa_las_rutas_al_pipeline(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    informe = {"source": "local", "processed": 2, "errors": 0, "error_ids": []}
    llamadas = _pipeline_falso(monkeypatch, informe)

    codigo = run.main(
        ["--source", "local", "--path", "data/inbox", "--path", "otro.pdf", "--skip-index"]
    )

    assert codigo == 0
    assert json.loads(capsys.readouterr().out) == informe
    (source, kwargs), = llamadas
    assert source == "local"
    assert kwargs["paths"] == ["data/inbox", "otro.pdf"]
    assert kwargs["skip_index"] is True
    assert kwargs["date_iso"] is None


def test_el_cli_devuelve_1_si_hay_documentos_con_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _pipeline_falso(monkeypatch, {"source": "boe", "processed": 1, "errors": 1})
    assert run.main(["--date", "2026-07-30"]) == 1


def test_sin_ocr_disponible_el_cli_sale_con_codigo_2_y_un_mensaje_sin_traza(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _pipeline_falso(
        monkeypatch, error=OcrUnavailableError("No se encuentra el binario 'tesseract' en el PATH")
    )
    codigo = run.main(["--source", "local", "--path", "data/inbox"])
    assert codigo == 2
    captura = capsys.readouterr()
    assert captura.err.strip() == "error: No se encuentra el binario 'tesseract' en el PATH"
    assert "Traceback" not in captura.err
    assert captura.out == ""


def test_enqueue_local_entrega_las_rutas_al_worker(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    capturado: dict[str, object] = {}

    def _enqueue(source, **kwargs):
        capturado["source"], capturado["kwargs"] = source, kwargs
        return "job-42"

    monkeypatch.setattr("normarag.ingestion.worker.enqueue_ingest", _enqueue)
    codigo = run.main(["--source", "local", "--path", "/app/data/inbox", "--enqueue"])

    assert codigo == 0
    assert json.loads(capsys.readouterr().out) == {"enqueued": True, "job_id": "job-42"}
    assert capturado["source"] == "local"
    kwargs = capturado["kwargs"]
    assert isinstance(kwargs, dict) and kwargs["paths"] == ["/app/data/inbox"]


def test_el_cli_aplica_la_politica_de_privacidad_antes_de_ingerir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Clave de las huellas y captura del entorno, antes de que el pipeline registre nada."""
    from normarag import privacy

    estado: list[tuple[bool, bool]] = []

    def _run(source, **kwargs):
        estado.append((privacy.hash_key_configured(), privacy.capture_content_enabled()))
        return {"source": source, "processed": 0, "errors": 0}

    monkeypatch.chdir(tmp_path)  # sin un .env del desarrollador
    monkeypatch.setenv("NORMARAG_TELEMETRY_HASH_KEY", "clave-del-despliegue-de-prueba")
    monkeypatch.setenv("NORMARAG_TELEMETRY_CAPTURE_CONTENT", "true")
    monkeypatch.setattr("normarag.ingestion.pipeline.run_ingest_sync", _run)

    assert run.main(["--date", "2026-07-30"]) == 0
    assert estado == [(True, True)]


@pytest.mark.parametrize(
    ("ruta", "mensaje"),
    [
        ("no-existe", r"^error: No existe: .*no-existe$"),
        ("nota.txt", r"^error: Formato no admitido: .*nota\.txt \(admitidos: "),
    ],
)
def test_un_path_que_no_sirve_es_un_error_de_uso_en_una_linea(
    ruta: str, mensaje: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Es la respuesta al operador sobre lo que escribió: código 2 y sin traza
    (cualquier otra excepción la registra saneada el excepthook)."""
    (tmp_path / "nota.txt").write_text("x", encoding="utf-8")
    codigo = run.main(["--source", "local", "--path", str(tmp_path / ruta), "--skip-index"])
    assert codigo == 2
    captura = capsys.readouterr()
    assert re.match(mensaje, captura.err.strip())
    assert "Traceback" not in captura.err and captura.out == ""
