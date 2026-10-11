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
from typing import TYPE_CHECKING

from normarag import privacy

if TYPE_CHECKING:
    from normarag.config import Settings

QUEUE_NAME = "normarag-ingest"
#: Reintentos de un job que revienta (BOE o Postgres caídos un rato). Los
#: intervalos crecen; los aplica el scheduler de RQ, de ahí ``with_scheduler``
#: en el worker. Sin esto, un fallo transitorio dejaba el job en failed y el
#: boletín sin ingerir hasta que alguien lo relanzara a mano.
RETRY_MAX = 3
RETRY_INTERVALS_SECONDS = (60, 300, 900)

logger = logging.getLogger("normarag.ingestion.worker")


class IngestJobError(privacy.SafeMessageError):
    """Lo que sale de un job de ingesta que revienta: solo el tipo del fallo.

    RQ escribe en el log del worker la traza completa de lo que sale de un job
    (mensaje incluido) junto a sus argumentos, y la guarda en Redis. El mensaje
    de la excepción original puede llevar una ruta del buzón o la consulta de
    arXiv; su traza saneada queda en el log de normarag.
    """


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
    except Exception as exc:  # noqa: BLE001 - el estado no altera el resultado del job
        privacy.log_exception(
            logger, f"No se pudo anotar el estado '{status}' de la ingesta del {date_iso}", exc
        )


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

    Devuelve el informe con los ids de documentos locales seudonimizados
    (:func:`normarag.ingestion.pipeline.report_for_log`): RQ escribe el
    resultado en su log y lo guarda en Redis, y nadie lo lee con los ids
    completos (el CLI con ``--enqueue`` y la API solo devuelven el id del job).

    Raises:
        IngestJobError: si el pipeline revienta (activa el ``Retry`` de RQ). Solo
            lleva el tipo de la excepción original; la traza saneada va al log.
    """
    from normarag.ingestion.pipeline import report_for_log, run_ingest_sync
    from normarag.ingestion.registry import RUN_ERROR, RUN_PROCESSED, RUN_RUNNING

    _record_run(source, date_iso, RUN_RUNNING)
    fallo: Exception | None = None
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
    except Exception as exc:  # noqa: BLE001 - se registra y sale como IngestJobError
        fallo = exc
    if fallo is not None:
        # Fuera del except: una excepción que salte aquí (el corte por tiempo de
        # RQ, p. ej.) no lleva la original encadenada como contexto.
        _record_run(source, date_iso, RUN_ERROR, detail=f"{type(fallo).__name__}: {fallo}")
        privacy.log_exception(
            logger,
            f"La ingesta {source} falló",
            fallo,
            secrets=[query or "", *(paths or [])],
        )
        raise IngestJobError(privacy.error_type(fallo)) from None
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
    return report_for_log(report)


def job_description(
    source: str, date_iso: str | None, *, query: str | None = None, n_paths: int = 0
) -> str:
    """Descripción del job, que el worker de RQ escribe en su log al empezar y
    al terminar cada uno (y que muestran ``rq info`` y los paneles de RQ).

    Por defecto RQ la compone con la llamada entera, argumentos incluidos: las
    rutas del buzón de la ingesta local y la consulta de arXiv acababan en el
    log del worker. Aquí solo van la fuente, el día y cuántas rutas hay.
    """
    partes = [f"ingesta {source}"]
    if date_iso:
        partes.append(date_iso)
    if query:
        partes.append("con consulta")
    if n_paths:
        partes.append(f"{n_paths} ruta(s)")
    return " ".join(partes)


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

    Un job que falla del todo (agotados los reintentos) queda en Redis con sus
    argumentos ``NORMARAG_INGEST_FAILURE_TTL_SECONDS`` (un día por defecto), no
    el año que RQ aplica si no se le dice nada.
    """
    from redis import Redis
    from rq import Queue, Retry

    from normarag.config import get_settings

    settings = get_settings()
    connection = Redis.from_url(settings.redis_url)
    queue = Queue(QUEUE_NAME, connection=connection)
    rutas = [str(p) for p in paths] if paths else []
    extra: dict[str, object] = {"paths": rutas} if rutas else {}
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
        failure_ttl=settings.ingest_failure_ttl_seconds,
        retry=Retry(max=RETRY_MAX, interval=list(RETRY_INTERVALS_SECONDS)),
        description=job_description(source, date_iso, query=query, n_paths=len(rutas)),
    )
    logger.info("Job de ingesta encolado: %s (%s)", job.id, source)
    return str(job.id)


def check_ocr(settings: Settings) -> None:
    """Comprueba al arrancar que el OCR configurado puede funcionar aquí.

    Es el worker, y no la API, quien reconoce documentos (jobs de ``--source
    local``). Con ``NORMARAG_REQUIRE_EXTRAS=true`` (la imagen Docker), si el OCR
    está activo y falta el grupo ``ocr``, el binario o alguno de sus idiomas,
    el worker no arranca y el mensaje dice qué falta; en desarrollo, solo avisa.
    Con el OCR apagado no se exige nada.

    Raises:
        OcrUnavailableError: si falta algo y ``require_extras`` está activo.
    """
    from normarag.processing.ocr import OcrUnavailableError, ensure_ocr_available

    try:
        ensure_ocr_available(settings)
    except OcrUnavailableError as exc:
        if settings.require_extras:
            raise
        logger.warning("%s", exc)


def main() -> None:
    """Arranca un worker RQ escuchando la cola de ingesta."""
    from redis import Redis
    from rq import Queue, Worker

    from normarag.config import get_settings
    from normarag.observability import configure_logging, configure_privacy

    configure_logging()
    settings = get_settings()
    # Antes del primer job: RQ hace fork por job y el hijo hereda la política.
    configure_privacy(settings)
    check_ocr(settings)
    connection = Redis.from_url(settings.redis_url)
    worker = Worker([Queue(QUEUE_NAME, connection=connection)], connection=connection)
    logger.info("Worker RQ escuchando la cola '%s'", QUEUE_NAME)
    # with_scheduler: los reintentos con intervalo (Retry) los reencola el
    # scheduler de RQ; sin él quedaban en el registro de programados para siempre.
    worker.work(with_scheduler=True)


if __name__ == "__main__":
    main()
