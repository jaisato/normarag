"""Tests del encolado RQ y del job de ingesta (sin Redis: cola doble)."""

from __future__ import annotations

import datetime as dt
import logging
import traceback
from pathlib import Path

import pytest

from normarag.config import get_settings
from normarag.ingestion import worker
from normarag.ingestion.registry import RUN_ERROR, RUN_PROCESSED, IngestionRegistry


def _cola_falsa(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Sustituye Redis y la cola RQ por dobles que capturan lo encolado."""
    import redis
    import rq

    capturado: dict = {}

    class FakeQueue:
        def __init__(self, name: str, connection=None) -> None:
            capturado["queue"] = name

        def enqueue(self, f, *args, **kwargs):
            capturado["f"], capturado["args"], capturado["kwargs"] = f, args, kwargs

            class Job:
                id = "job-77"

            return Job()

    monkeypatch.setattr(redis.Redis, "from_url", classmethod(lambda cls, url: object()))
    monkeypatch.setattr(rq, "Queue", FakeQueue)
    return capturado


def test_enqueue_lleva_reintentos_y_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fallo transitorio (BOE o Postgres caídos un rato) ya no deja el job en failed."""
    import rq

    capturado = _cola_falsa(monkeypatch)

    job_id = worker.enqueue_ingest("boe", date_iso="2026-08-20", sections=["1", "3"])

    assert job_id == "job-77"
    assert capturado["queue"] == worker.QUEUE_NAME
    assert capturado["f"] is worker.ingest_job
    assert capturado["args"] == ("boe", "2026-08-20", None, ["1", "3"], None, False)
    assert capturado["kwargs"]["job_timeout"] == 3600
    assert "paths" not in capturado["kwargs"], "un job del BOE no cambia de forma"
    retry = capturado["kwargs"]["retry"]
    assert isinstance(retry, rq.Retry)
    assert retry.max == 3
    assert retry.intervals == [60, 300, 900]


def test_enqueue_local_envia_las_rutas_como_argumento_con_nombre(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Las rutas viajan aparte y solo cuando las hay: un worker anterior sigue
    entendiendo los jobs del BOE, y el de ``local`` las recibe por su nombre."""
    capturado = _cola_falsa(monkeypatch)

    worker.enqueue_ingest("local", paths=[Path("/app/data/inbox"), "/app/data/otro.pdf"])

    assert capturado["args"] == ("local", None, None, None, None, False)
    assert capturado["kwargs"]["paths"] == ["/app/data/inbox", "/app/data/otro.pdf"]


def test_la_descripcion_del_job_no_lleva_rutas_ni_consulta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """El worker de RQ escribe la descripción en su log al empezar y al terminar
    cada job; la de por defecto es la llamada entera, argumentos incluidos."""
    capturado = _cola_falsa(monkeypatch)
    worker.enqueue_ingest("local", paths=["/app/data/inbox/Ana García", "/app/data/x.pdf"])
    assert capturado["kwargs"]["description"] == "ingesta local 2 ruta(s)"

    worker.enqueue_ingest("arxiv", query="despido de Ana García")
    assert capturado["kwargs"]["description"] == "ingesta arxiv con consulta"

    worker.enqueue_ingest("boe", date_iso="2026-08-20")
    assert capturado["kwargs"]["description"] == "ingesta boe 2026-08-20"


@pytest.fixture()
def registro(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> IngestionRegistry:
    dsn = f"sqlite:///{tmp_path / 'registro.db'}"
    monkeypatch.setenv("NORMARAG_POSTGRES_DSN", dsn)
    get_settings.cache_clear()
    return IngestionRegistry(dsn)


def _pipeline_falso(
    monkeypatch: pytest.MonkeyPatch, resultado=None, error: Exception | None = None
):
    llamadas: list[tuple] = []

    def _run(source, date_iso, **kwargs):
        llamadas.append((source, date_iso, kwargs))
        if error is not None:
            raise error
        return resultado

    monkeypatch.setattr("normarag.ingestion.pipeline.run_ingest_sync", _run)
    return llamadas


def test_el_job_anota_el_dia_como_ingerido(
    monkeypatch: pytest.MonkeyPatch, registro: IngestionRegistry
) -> None:
    informe = {"source": "boe", "processed": 4, "errors": 0, "error_ids": []}
    llamadas = _pipeline_falso(monkeypatch, informe)
    assert worker.ingest_job("boe", "2026-08-20", sections=["1"]) == informe
    assert llamadas[0][2]["sections"] == ["1"]
    estado = registro.run_statuses("boe", [dt.date(2026, 8, 20)])[dt.date(2026, 8, 20)]
    assert estado.status == RUN_PROCESSED
    assert registro.last_successful_run_date("boe") == dt.date(2026, 8, 20)


def test_un_domingo_sin_boletin_cuenta_como_ingerido(
    monkeypatch: pytest.MonkeyPatch, registro: IngestionRegistry
) -> None:
    """Cero documentos y cero errores es un día hecho: el backfill no vuelve sobre él."""
    _pipeline_falso(monkeypatch, {"source": "boe", "processed": 0, "errors": 0})
    worker.ingest_job("boe", "2026-08-23")
    assert registro.run_statuses("boe", [dt.date(2026, 8, 23)])[dt.date(2026, 8, 23)].status == (
        RUN_PROCESSED
    )


def test_documentos_con_error_dejan_el_dia_pendiente(
    monkeypatch: pytest.MonkeyPatch, registro: IngestionRegistry
) -> None:
    """El pipeline no revienta por un documento; el día debe reencolarse igualmente."""
    _pipeline_falso(
        monkeypatch,
        {"source": "boe", "processed": 3, "errors": 1, "error_ids": ["BOE-A-2026-1"]},
    )
    worker.ingest_job("boe", "2026-08-20")
    estado = registro.run_statuses("boe", [dt.date(2026, 8, 20)])[dt.date(2026, 8, 20)]
    assert estado.status == RUN_ERROR
    assert registro.last_successful_run_date("boe") is None


def test_un_job_que_revienta_anota_el_error_y_lo_propaga(
    monkeypatch: pytest.MonkeyPatch, registro: IngestionRegistry
) -> None:
    """Propagar es lo que activa el Retry de RQ; anotar, lo que ve el planificador."""
    _pipeline_falso(monkeypatch, error=ConnectionError("boe.es no responde"))
    with pytest.raises(worker.IngestJobError, match="^ConnectionError$"):
        worker.ingest_job("boe", "2026-08-20")
    assert registro.run_statuses("boe", [dt.date(2026, 8, 20)])[dt.date(2026, 8, 20)].status == (
        RUN_ERROR
    )


def test_lo_que_sale_de_un_job_solo_lleva_el_tipo(
    monkeypatch: pytest.MonkeyPatch, registro: IngestionRegistry, caplog: pytest.LogCaptureFixture
) -> None:
    """RQ escribe en su log la traza de lo que sale del job (mensaje incluido) y la
    guarda en Redis: un error de uso nombraba la ruta del buzón."""
    ruta = "/app/data/inbox/CENTINELA_CARPETA"
    _pipeline_falso(monkeypatch, error=FileNotFoundError(2, "No such file or directory", ruta))
    with (
        caplog.at_level(logging.ERROR, logger="normarag.ingestion.worker"),
        pytest.raises(worker.IngestJobError) as fallo,
    ):
        worker.ingest_job("local", paths=[ruta])

    assert str(fallo.value) == "FileNotFoundError"
    assert fallo.value.__cause__ is None and fallo.value.__suppress_context__
    assert "CENTINELA" not in "".join(traceback.format_exception(fallo.value))
    # La traza saneada queda en el log de normarag.
    assert "La ingesta local falló" in caplog.text
    assert "FileNotFoundError: [Errno 2] No such file or directory" in caplog.text
    assert "CENTINELA" not in caplog.text


def test_las_ingestas_sin_dia_no_se_anotan(
    monkeypatch: pytest.MonkeyPatch, registro: IngestionRegistry
) -> None:
    _pipeline_falso(monkeypatch, {"source": "arxiv", "processed": 2, "errors": 0})
    worker.ingest_job("arxiv", None, query="rag")
    worker.ingest_job("boe", None)
    assert registro.last_successful_run_date("arxiv") is None
    assert registro.last_successful_run_date("boe") is None


def test_el_job_local_entrega_las_rutas_al_pipeline(
    monkeypatch: pytest.MonkeyPatch, registro: IngestionRegistry
) -> None:
    informe = {"source": "local", "processed": 1, "errors": 0}
    llamadas = _pipeline_falso(monkeypatch, informe)
    assert worker.ingest_job("local", paths=["/app/data/inbox"]) == informe
    assert llamadas[0][0] == "local"
    assert llamadas[0][2]["paths"] == ["/app/data/inbox"]
    assert registro.last_successful_run_date("local") is None, "sin día, nada que anotar"


def test_un_registro_inaccesible_no_altera_el_resultado_del_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NORMARAG_POSTGRES_DSN", "postgresql+psycopg://x:y@host.invalido:1/db")
    get_settings.cache_clear()
    informe = {"source": "boe", "processed": 1, "errors": 0}
    _pipeline_falso(monkeypatch, informe)
    assert worker.ingest_job("boe", "2026-08-20") == informe


# --- comprobación del OCR al arrancar el worker ------------------------------------


def _ocr_settings(**kwargs: object):
    from normarag.config import Settings

    return Settings(_env_file=None, **kwargs)


def test_el_worker_no_arranca_con_ocr_activo_sin_tesseract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """En la imagen (REQUIRE_EXTRAS=true) un OCR configurado e imposible es un
    fallo de arranque del worker, no un error en cada documento."""
    from normarag.processing import ocr

    monkeypatch.setattr(ocr.shutil, "which", lambda command: None)
    with pytest.raises(ocr.OcrUnavailableError, match="binario tesseract"):
        worker.check_ocr(_ocr_settings(ocr_enabled=True, require_extras=True))


def test_en_desarrollo_el_worker_solo_avisa(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from normarag.processing import ocr

    monkeypatch.setattr(ocr.shutil, "which", lambda command: None)
    with caplog.at_level("WARNING", logger="normarag.ingestion.worker"):
        worker.check_ocr(_ocr_settings(ocr_enabled=True, require_extras=False))
    assert "binario tesseract" in caplog.text


def test_con_el_ocr_apagado_el_worker_no_exige_nada(monkeypatch: pytest.MonkeyPatch) -> None:
    from normarag.processing import ocr

    monkeypatch.setattr(ocr.shutil, "which", lambda command: None)
    worker.check_ocr(_ocr_settings(require_extras=True))


def test_el_worker_comprueba_tambien_el_idioma(monkeypatch: pytest.MonkeyPatch) -> None:
    from normarag.processing import ocr

    monkeypatch.setattr(ocr.shutil, "which", lambda command: f"/usr/bin/{command}")
    monkeypatch.setattr(ocr, "tesseract_languages", lambda command="tesseract": {"eng", "osd"})
    with pytest.raises(ocr.OcrUnavailableError, match="tesseract-ocr-spa"):
        worker.check_ocr(_ocr_settings(ocr_enabled=True, require_extras=True))


# --- política de privacidad, caducidad de los fallidos y resultado del job -------


def test_el_worker_aplica_la_politica_de_privacidad_antes_del_primer_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """RQ hace fork por job y el hijo hereda la política: tiene que estar puesta
    antes de ``work()`` (clave de las huellas, captura y logs de terceros)."""
    import redis
    import rq

    from normarag import privacy

    estado: list[tuple[bool, bool]] = []

    class WorkerFalso:
        def __init__(self, queues, connection=None) -> None:
            pass

        def work(self, with_scheduler: bool = False) -> None:
            estado.append((privacy.hash_key_configured(), privacy.capture_content_enabled()))

    monkeypatch.chdir(tmp_path)  # sin un .env del desarrollador
    monkeypatch.setenv("NORMARAG_TELEMETRY_HASH_KEY", "clave-del-despliegue-de-prueba")
    monkeypatch.setenv("NORMARAG_TELEMETRY_CAPTURE_CONTENT", "true")
    monkeypatch.setattr(redis.Redis, "from_url", classmethod(lambda cls, url: object()))
    monkeypatch.setattr(rq, "Queue", lambda name, connection=None: name)
    monkeypatch.setattr(rq, "Worker", WorkerFalso)
    get_settings.cache_clear()

    worker.main()

    assert estado == [(True, True)]


def test_un_job_fallido_caduca_en_un_dia(monkeypatch: pytest.MonkeyPatch) -> None:
    """RQ guarda un año los jobs fallidos, con sus argumentos (consulta, rutas)."""
    capturado = _cola_falsa(monkeypatch)
    worker.enqueue_ingest("arxiv", query="despido de Ana García")
    assert capturado["kwargs"]["failure_ttl"] == 24 * 3600

    monkeypatch.setenv("NORMARAG_INGEST_FAILURE_TTL_SECONDS", "3600")
    get_settings.cache_clear()
    worker.enqueue_ingest("local", paths=["/app/data/inbox"])
    assert capturado["kwargs"]["failure_ttl"] == 3600


def test_el_resultado_del_job_no_lleva_los_nombres_de_los_ficheros(
    monkeypatch: pytest.MonkeyPatch, registro: IngestionRegistry
) -> None:
    """RQ escribe el resultado en su log (DEBUG) y lo guarda en Redis: los ids
    locales llevan el slug del nombre del fichero."""
    from normarag import privacy
    from normarag.ingestion.local import local_doc_id

    privacy.set_hash_key("clave-del-despliegue-de-prueba")
    con_error = local_doc_id("clientes/Nomina CENTINELA Ana.pdf")
    vacio = local_doc_id("clientes/Despido CENTINELA.pdf")
    informe = {
        "source": "local",
        "processed": 1,
        "errors": 1,
        "empty": 1,
        "error_ids": [con_error],
        "empty_ids": [vacio],
    }
    _pipeline_falso(monkeypatch, informe)

    resultado = worker.ingest_job("local", paths=["/app/data/inbox"])

    assert resultado["error_ids"] == [privacy.safe_id(con_error)]
    assert resultado["empty_ids"] == [privacy.safe_id(vacio)]
    assert "centinela" not in repr(resultado).lower()
    assert {k: v for k, v in resultado.items() if not k.endswith("_ids")} == {
        "source": "local", "processed": 1, "errors": 1, "empty": 1
    }
