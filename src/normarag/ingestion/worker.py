"""Encolado y worker RQ para la ingesta en segundo plano.

* Encolar: :func:`enqueue_ingest` (usado por el CLI ``--enqueue`` y por
  ``POST /admin/ingest`` con ``enqueue=true``).
* Worker: ``python -m normarag.ingestion.worker`` (servicio ``worker`` en
  compose.yaml).
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Iterable

QUEUE_NAME = "normarag-ingest"
#: Reintentos de un job que revienta (BOE o Postgres caídos un rato). Los
#: intervalos crecen; los aplica el scheduler de RQ, de ahí ``with_scheduler``
#: en el worker. Sin esto, un fallo transitorio dejaba el job en failed y el
#: boletín sin ingerir hasta que alguien lo relanzara a mano.
RETRY_MAX = 3
RETRY_INTERVALS_SECONDS = (60, 300, 900)

logger = logging.getLogger("normarag.ingestion.worker")


def _record_run(source: str, date_iso: str | None, status: str, **campos: object) -> None:
    """Anota en ``ingest_runs`` el estado de la ingesta de un día (si aplica).

    Solo las ingestas por fecha del BOE tienen "día": es lo que el planificador
    consulta para el backfill. Un fallo al anotar se registra y no altera el
    resultado del job: el estado es memoria del planificador, no del pipeline.
    """
    if source != "boe" or not date_iso:
        return
    try:
        from normarag.config import get_settings
        from normarag.ingestion.registry import IngestionRegistry

        IngestionRegistry(get_settings().postgres_dsn).record_run(
            source, dt.date.fromisoformat(date_iso), status, **campos  # type: ignore[arg-type]
        )
    except Exception:
        logger.exception("No se pudo anotar el estado '%s' de la ingesta del %s", status, date_iso)


def ingest_job(
    source: str,
    date_iso: str | None = None,
    query: str | None = None,
    sections: list[str] | None = None,
    max_docs: int | None = None,
    skip_index: bool = False,
    paths: list[str] | None = None,
) -> dict[str, object]:
    """Función ejecutada por el worker RQ (importable por ruta punteada).

    Además de ejecutar el pipeline, deja en ``ingest_runs`` el resultado del
    día: ``processed`` si terminó sin errores (también con cero documentos: un
    domingo sin boletín está ingerido), ``error`` si algún documento falló o el
    job reventó. Es lo que decide si el planificador vuelve sobre ese día.
    """
    from normarag.ingestion.pipeline import run_ingest_sync
    from normarag.ingestion.registry import RUN_ERROR, RUN_PROCESSED, RUN_RUNNING

    _record_run(source, date_iso, RUN_RUNNING)
    try:
        report = run_ingest_sync(
            source,
            date_iso,
            query=query,
            sections=sections,
            max_docs=max_docs,
            skip_index=skip_index,
            paths=paths,
        )
    except Exception as exc:
        _record_run(source, date_iso, RUN_ERROR, detail=f"{type(exc).__name__}: {exc}")
        raise
    procesados = int(report.get("processed", 0))  # type: ignore[call-overload]
    errores = int(report.get("errors", 0))  # type: ignore[call-overload]
    if errores:
        _record_run(
            source,
            date_iso,
            RUN_ERROR,
            processed=procesados,
            errors=errores,
            detail=f"{errores} documento(s) con error: {report.get('error_ids', [])}",
        )
    else:
        _record_run(source, date_iso, RUN_PROCESSED, processed=procesados, errors=0)
    return report


def enqueue_ingest(
    source: str,
    *,
    date_iso: str | None = None,
    query: str | None = None,
    sections: Iterable[str] | None = None,
    max_docs: int | None = None,
    skip_index: bool = False,
    paths: Iterable[str] | None = None,
) -> str:
    """Encola un trabajo de ingesta en RQ y devuelve el id del job.

    ``paths`` (fuente ``local``) son rutas **del worker**: en compose, api y
    worker comparten el volumen ``/app/data``, así que un buzón como
    ``/app/data/inbox`` vale para los dos. Viaja como argumento con nombre y
    solo cuando hay rutas, para que un worker con la versión anterior siga
    entendiendo los jobs del BOE.
    """
    from redis import Redis
    from rq import Queue, Retry

    from normarag.config import get_settings

    settings = get_settings()
    connection = Redis.from_url(settings.redis_url)
    queue = Queue(QUEUE_NAME, connection=connection)
    extra: dict[str, object] = {"paths": [str(p) for p in paths]} if paths else {}
    job = queue.enqueue(
        ingest_job,
        source,
        date_iso,
        query,
        list(sections) if sections else None,
        max_docs,
        skip_index,
        **extra,
        job_timeout=3600,
        retry=Retry(max=RETRY_MAX, interval=list(RETRY_INTERVALS_SECONDS)),
    )
    logger.info("Job de ingesta encolado: %s (%s)", job.id, source)
    return str(job.id)


def main() -> None:
    """Arranca un worker RQ escuchando la cola de ingesta."""
    from redis import Redis
    from rq import Queue, Worker

    from normarag.config import get_settings

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s :: %(message)s"
    )
    settings = get_settings()
    connection = Redis.from_url(settings.redis_url)
    worker = Worker([Queue(QUEUE_NAME, connection=connection)], connection=connection)
    logger.info("Worker RQ escuchando la cola '%s'", QUEUE_NAME)
    # with_scheduler: los reintentos con intervalo (Retry) los reencola el
    # scheduler de RQ; sin él quedaban en el registro de programados para siempre.
    worker.work(with_scheduler=True)


if __name__ == "__main__":
    main()
