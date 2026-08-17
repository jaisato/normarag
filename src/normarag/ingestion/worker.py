"""Encolado y worker RQ para la ingesta en segundo plano.

* Encolar: :func:`enqueue_ingest` (usado por el CLI ``--enqueue`` y por
  ``POST /admin/ingest`` con ``enqueue=true``).
* Worker: ``python -m normarag.ingestion.worker`` (servicio ``worker`` en
  compose.yaml).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

QUEUE_NAME = "normarag-ingest"

logger = logging.getLogger("normarag.ingestion.worker")


def ingest_job(
    source: str,
    date_iso: str | None = None,
    query: str | None = None,
    sections: list[str] | None = None,
    max_docs: int | None = None,
    skip_index: bool = False,
) -> dict[str, object]:
    """Función ejecutada por el worker RQ (importable por ruta punteada)."""
    from normarag.ingestion.pipeline import run_ingest_sync

    return run_ingest_sync(
        source,
        date_iso,
        query=query,
        sections=sections,
        max_docs=max_docs,
        skip_index=skip_index,
    )


def enqueue_ingest(
    source: str,
    *,
    date_iso: str | None = None,
    query: str | None = None,
    sections: Iterable[str] | None = None,
    max_docs: int | None = None,
    skip_index: bool = False,
) -> str:
    """Encola un trabajo de ingesta en RQ y devuelve el id del job."""
    from redis import Redis
    from rq import Queue

    from normarag.config import get_settings

    settings = get_settings()
    connection = Redis.from_url(settings.redis_url)
    queue = Queue(QUEUE_NAME, connection=connection)
    job = queue.enqueue(
        ingest_job,
        source,
        date_iso,
        query,
        list(sections) if sections else None,
        max_docs,
        skip_index,
        job_timeout=3600,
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
    worker.work(with_scheduler=False)


if __name__ == "__main__":
    main()
