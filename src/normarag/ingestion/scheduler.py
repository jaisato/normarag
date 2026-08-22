"""Planificador de la ingesta diaria del BOE.

El BOE publica cada mañana; sin planificador, el corpus solo crece cuando
alguien se acuerda de lanzar la ingesta a mano — y un RAG normativo con el
índice congelado se degrada en silencio un poco cada día.

Diseño deliberadamente pequeño: un bucle que duerme hasta la hora configurada y
**encola** el trabajo en RQ (no lo ejecuta él: el worker existente ya sabe
hacerlo, con sus reintentos y su registro idempotente). Sin dependencias nuevas:
el cálculo de la próxima ejecución es puro y testeable, y el bucle usa la cola
que ya existe. Se descartó rq-scheduler (dependencia extra para lo mismo) y el
cron del sistema (invisible para compose y sin registro en los logs del stack).

Arranque: ``python -m normarag.ingestion.scheduler`` (servicio ``scheduler`` en
compose, perfil por defecto).
"""

from __future__ import annotations

import datetime as dt
import logging
import time

logger = logging.getLogger("normarag.ingestion.scheduler")


def next_run(now: dt.datetime, hour: int, minute: int = 0) -> dt.datetime:
    """Próxima ejecución: hoy a las ``hour:minute``, o mañana si ya pasó.

    Puro y sin reloj propio para que los tests no dependan de la hora real.
    """
    candidate = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate <= now:
        candidate += dt.timedelta(days=1)
    return candidate


def ingest_date_for(run_at: dt.datetime) -> dt.date:
    """Fecha del sumario a ingerir en una ejecución dada.

    Se ingiere el boletín **del propio día**: el BOE publica de madrugada y el
    planificador corre después (por defecto a las 06:00).
    """
    return run_at.date()


def run_forever(
    *,
    hour: int,
    minute: int = 0,
    enqueue=None,
    sleep=time.sleep,
    clock=None,
    max_iterations: int | None = None,
) -> None:
    """Bucle del planificador: dormir hasta la hora y encolar la ingesta.

    Args:
        enqueue: función que encola la ingesta (inyectable en tests). Por
            defecto, :func:`normarag.ingestion.worker.enqueue_ingest`.
        sleep/clock: inyectables para testear el bucle sin esperar de verdad.
        max_iterations: tope de ciclos (los tests lo usan; producción, None).

    Un fallo al encolar (Redis caído en ese momento) no tumba el planificador:
    se registra y se reintenta al día siguiente. El documento no se pierde: la
    ingesta es idempotente y cualquier ejecución posterior lo recoge.
    """
    if enqueue is None:
        from normarag.ingestion.worker import enqueue_ingest

        enqueue = lambda date_iso: enqueue_ingest("boe", date_iso=date_iso)  # noqa: E731

    clock = clock or (lambda: dt.datetime.now())
    iteraciones = 0
    while max_iterations is None or iteraciones < max_iterations:
        iteraciones += 1
        ahora = clock()
        objetivo = next_run(ahora, hour, minute)
        espera = (objetivo - ahora).total_seconds()
        logger.info(
            "Próxima ingesta programada: %s (en %.0f s)", objetivo.isoformat(), espera
        )
        sleep(max(0.0, espera))
        fecha = ingest_date_for(objetivo)
        try:
            job_id = enqueue(fecha.isoformat())
            logger.info("Ingesta del %s encolada (job %s)", fecha.isoformat(), job_id)
        except Exception:
            logger.exception(
                "No se pudo encolar la ingesta del %s; se reintentará en el "
                "siguiente ciclo (la ingesta es idempotente: no se pierde nada)",
                fecha.isoformat(),
            )


def main() -> None:
    """Punto de entrada del servicio de planificación."""
    from normarag.config import get_settings

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s :: %(message)s"
    )
    settings = get_settings()
    if not settings.ingest_schedule_enabled:
        logger.warning("Planificador deshabilitado (NORMARAG_INGEST_SCHEDULE_ENABLED=false)")
        return
    logger.info(
        "Planificador activo: ingesta diaria del BOE a las %02d:%02d",
        settings.ingest_schedule_hour,
        settings.ingest_schedule_minute,
    )
    run_forever(
        hour=settings.ingest_schedule_hour,
        minute=settings.ingest_schedule_minute,
    )


if __name__ == "__main__":
    main()
