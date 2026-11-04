"""Tests del CLI de ingesta (ingestion/run.py): argumentos, códigos de salida y mensajes."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import QdrantClient, models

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


# --- --renumber-order: mantenimiento del índice -----------------------------------


class _ClienteConIndices(QdrantClient):
    """Qdrant en memoria que simula los índices de payload que ese modo no tiene.

    ``create_payload_index`` solo los anota y ``get_collection`` los lista en
    ``payload_schema``, como haría un servidor: lo justo para ver qué índice pide
    el CLI y qué informa después.
    """

    def __init__(self) -> None:
        super().__init__(":memory:")
        self.indices: list[tuple[str, Any]] = []

    def create_payload_index(self, collection_name: str, field_name: str, **kwargs: Any) -> Any:
        self.indices.append((field_name, kwargs.get("field_schema")))
        return models.UpdateResult(operation_id=0, status=models.UpdateStatus.COMPLETED)

    def get_collection(self, collection_name: str, **kwargs: Any) -> Any:
        info = super().get_collection(collection_name, **kwargs)
        esquema = {
            campo: models.PayloadIndexInfo(data_type=tipo, points=0) for campo, tipo in self.indices
        }
        return info.model_copy(update={"payload_schema": esquema})


def _coleccion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ordenes: list[int]
) -> tuple[_ClienteConIndices, list[str]]:
    """Qdrant en memoria con un documento ``DOC`` de esos ``orden``, detrás del CLI.

    Sin índice de payload de ``orden``: una colección de antes de que existiera.
    """
    monkeypatch.chdir(tmp_path)  # sin un .env del desarrollador
    monkeypatch.setenv("NORMARAG_QDRANT_COLLECTION", "mantenimiento")
    cliente = _ClienteConIndices()
    cliente.create_collection(
        "mantenimiento",
        vectors_config={"v": models.VectorParams(size=2, distance=models.Distance.COSINE)},
    )
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"doc-{i}")) for i in range(len(ordenes))]
    cliente.upsert(
        "mantenimiento",
        points=[
            models.PointStruct(
                id=pid,
                vector={"v": [1.0, 0.0]},
                payload={"doc_id": "DOC", "parent_id": f"DOC#art-{i}", "orden": orden},
            )
            for i, (pid, orden) in enumerate(zip(ids, ordenes, strict=True))
        ],
    )
    monkeypatch.setattr("normarag.indexing.collection.get_client", lambda settings: cliente)
    return cliente, ids


def _ordenes(cliente: QdrantClient, ids: list[str]) -> list[object]:
    puntos = {str(p.id): p.payload for p in cliente.retrieve("mantenimiento", ids=ids)}
    return [(puntos[pid] or {}).get("orden") for pid in ids]


def test_renumber_order_es_en_seco_salvo_con_apply(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cliente, ids = _coleccion(monkeypatch, tmp_path, [0, 2, 5])

    assert run.main(["--renumber-order"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "dry_run": True,
        "documents": 1,
        "points": 3,
        "documents_changed": 1,
        "points_changed": 2,
        "changes": {"DOC": 2},
        "missing_ids": [],
        "orden_index": "missing",
    }
    assert _ordenes(cliente, ids) == [0, 2, 5], "en seco no se escribe nada"
    assert cliente.indices == [], "en seco tampoco se crea el índice"

    assert run.main(["--renumber-order", "--apply", "--doc-id", "DOC"]) == 0
    informe = json.loads(capsys.readouterr().out)
    assert (informe["dry_run"], informe["orden_index"]) == (False, "created")
    assert _ordenes(cliente, ids) == [0, 1, 2]
    # El índice que crea la ingesta, con su misma definición (entero).
    assert cliente.indices == [("orden", models.PayloadSchemaType.INTEGER)]

    assert run.main(["--renumber-order", "--apply"]) == 0
    informe = json.loads(capsys.readouterr().out)
    assert (informe["points_changed"], informe["orden_index"]) == (0, "present"), "idempotente"
    assert len(cliente.indices) == 1, "el índice no se vuelve a crear"


def test_renumber_order_con_un_doc_id_que_no_esta_sale_con_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _coleccion(monkeypatch, tmp_path, [0, 1])

    assert run.main(["--renumber-order", "--doc-id", "NO-ESTA"]) == 1
    assert json.loads(capsys.readouterr().out)["missing_ids"] == ["NO-ESTA"]


def test_renumber_order_sin_la_coleccion_sale_con_2_y_un_mensaje(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _coleccion(monkeypatch, tmp_path, [0])
    monkeypatch.setenv("NORMARAG_QDRANT_COLLECTION", "no-existe")

    assert run.main(["--renumber-order", "--apply"]) == 2
    captura = capsys.readouterr()
    assert captura.err.strip() == (
        "error: no existe la coleccion 'no-existe' (NORMARAG_QDRANT_COLLECTION)"
    )
    assert captura.out == ""


@pytest.mark.parametrize(
    ("argumentos", "mensaje"),
    [
        (["--renumber-order", "--force"], "--renumber-order no se combina con --force"),
        (
            ["--renumber-order", "--enqueue", "--date", "2026-07-30"],
            "--renumber-order no se combina con --date, --enqueue",
        ),
        (["--renumber-order", "--source", "local"], "--renumber-order no se combina con --source"),
        (["--apply"], "--apply solo vale con --renumber-order"),
        (["--apply", "--source", "local"], "--apply solo vale con --renumber-order"),
    ],
)
def test_renumber_order_y_apply_mal_combinados_son_un_error_de_uso(
    argumentos: list[str], mensaje: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        run.main(argumentos)
    assert excinfo.value.code == 2
    assert capsys.readouterr().err.strip().endswith(f"error: {mensaje}")
