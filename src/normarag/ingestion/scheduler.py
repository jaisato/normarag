"""Planificador de la ingesta diaria del BOE, con backfill acotado.

El BOE publica cada mañana; sin planificador, el corpus solo crece cuando
alguien se acuerda de lanzar la ingesta a mano — y un RAG normativo con el
índice congelado se degrada en silencio un poco cada día.

Diseño deliberadamente pequeño: un bucle que duerme hasta la hora configurada y
**encola** el trabajo en RQ (no lo ejecuta él: el worker existente ya sabe
hacerlo, con sus reintentos y su registro idempotente). Sin dependencias nuevas:
el cálculo de fechas es puro y testeable, y el bucle usa la cola que ya existe.
Se descartó rq-scheduler (dependencia extra para lo mismo) y el cron del sistema
(invisible para compose y sin registro en los logs del stack).

La primera versión solo encolaba el día en curso, y eso perdía boletines de
tres maneras: Redis caído a las 06:00 (el encolado fallaba y no se reintentaba
hasta el día siguiente, para *otro* día), el contenedor reiniciado a la hora
justa (la ejecución se saltaba sin más) y un job que fallaba en el worker (nadie
volvía sobre él). Ahora cada ciclo mira los últimos ``backfill_days`` en la
tabla ``ingest_runs`` del registro y encola **todos** los que no consten como
ingeridos; el worker anota el resultado de cada día; y los jobs van con
``Retry`` de RQ. Un día sin boletín (domingos) queda ingerido con cero
documentos, así que no se reencola. Al arrancar se hace un ciclo de recuperación
inmediato, y con el planificador deshabilitado el proceso queda en espera en vez
de salir (``restart: unless-stopped`` lo relanzaba en bucle).

Arranque: ``python -m normarag.ingestion.scheduler`` (servicio ``scheduler`` en
compose, perfil por defecto).
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

from normarag import privacy
from normarag.ingestion.registry import RUN_ENQUEUED, RUN_PROCESSED, RUN_RUNNING, RunState

logger = logging.getLogger("normarag.ingestion.scheduler")

SOURCE = "boe"


class RunStore(Protocol):
    """Lo que el planificador necesita del registro (``IngestionRegistry`` lo cumple)."""

    def run_statuses(self, source: str, dates: Sequence[dt.date]) -> Mapping[dt.date, RunState]:
        """Estado y antigüedad de los días dados; los desconocidos no aparecen."""
        ...

    def record_run(
        self, source: str, run_date: dt.date, status: str, *, job_id: str | None = None
    ) -> None:
        """Anota el estado de la ingesta de un día."""
        ...


# --- cálculo de fechas (puro) ------------------------------------------------


def next_run(now: dt.datetime, hour: int, minute: int = 0) -> dt.datetime:
    """Próxima ejecución: hoy a las ``hour:minute``, o mañana si ya pasó.

    Puro y sin reloj propio para que los tests no dependan de la hora real.
    """
    candidate = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate <= now:
        candidate += dt.timedelta(days=1)
    return candidate


def last_due(now: dt.datetime, hour: int, minute: int = 0) -> dt.datetime:
    """Última ejecución que ya debería haber ocurrido: hoy a la hora, o ayer.

    Es lo que el ciclo de arranque toma como referencia: si el proceso arranca
    a las 10:00, el boletín de hoy ya tocaba; si arranca a las 03:00, el último
    que tocaba es el de ayer.
    """
    candidate = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate > now:
        candidate -= dt.timedelta(days=1)
    return candidate


def ingest_date_for(run_at: dt.datetime) -> dt.date:
    """Fecha del sumario a ingerir en una ejecución dada.

    Se ingiere el boletín **del propio día**: el BOE publica de madrugada y el
    planificador corre después (por defecto a las 06:00).
    """
    return run_at.date()


def backfill_window(until: dt.date, days: int) -> list[dt.date]:
    """Los ``days`` días que terminan en ``until`` (inclusive), en orden cronológico."""
    days = max(1, days)
    return [until - dt.timedelta(days=offset) for offset in range(days - 1, -1, -1)]


def dates_to_enqueue(
    window: Sequence[dt.date],
    statuses: Mapping[dt.date, RunState],
    *,
    requeue_after_seconds: float,
) -> list[dt.date]:
    """Días de la ventana que hay que encolar.

    * Sin registro: nunca se intentó => se encola.
    * ``processed``: terminal => no.
    * ``enqueued``/``running`` recientes: el worker aún está en ello => no.
      Pasado ``requeue_after_seconds`` se considera perdido (job caducado,
      worker muerto a medias) y se reencola: la ingesta es idempotente, así
      que reencolar de más solo cuesta trabajo, nunca datos.
    * ``error``: se reencola; solo rehará los documentos que fallaron.
    """
    pendientes: list[dt.date] = []
    for fecha in window:
        estado = statuses.get(fecha)
        if estado is None:
            pendientes.append(fecha)
            continue
        if estado.status == RUN_PROCESSED:
            continue
        if (
            estado.status in (RUN_ENQUEUED, RUN_RUNNING)
            and estado.age_seconds < requeue_after_seconds
        ):
            continue
        pendientes.append(fecha)
    return pendientes


# --- ciclo y bucle -----------------------------------------------------------


def run_cycle(
    *,
    store: RunStore,
    enqueue: Callable[[str], str],
    until: dt.date,
    backfill_days: int,
    requeue_after_seconds: float,
    source: str = SOURCE,
) -> list[dt.date]:
    """Encola los días pendientes de la ventana que termina en ``until``.

    Un fallo al encolar un día (Redis caído en ese momento) no interrumpe los
    demás ni tumba el planificador: se registra y el día sigue pendiente para
    el siguiente ciclo. Devuelve los días que sí se encolaron.
    """
    window = backfill_window(until, backfill_days)
    pendientes = dates_to_enqueue(
        window, store.run_statuses(source, window), requeue_after_seconds=requeue_after_seconds
    )
    if not pendientes:
        logger.info("Nada que encolar: los últimos %d días constan como ingeridos", len(window))
        return []
    encoladas: list[dt.date] = []
    for fecha in pendientes:
        try:
            job_id = enqueue(fecha.isoformat())
        except Exception as exc:  # noqa: BLE001 - un día no interrumpe los demás
            privacy.log_exception(
                logger,
                f"No se pudo encolar la ingesta del {fecha.isoformat()}; queda pendiente para "
                "el siguiente ciclo (la ingesta es idempotente: no se pierde nada)",
                exc,
            )
            continue
        logger.info("Ingesta del %s encolada (job %s)", fecha.isoformat(), job_id)
        try:
            store.record_run(source, fecha, RUN_ENQUEUED, job_id=str(job_id))
        except Exception as exc:  # noqa: BLE001
            # El job ya está en la cola; sin la anotación, el siguiente ciclo
            # podría reencolarlo. Coste: trabajo repetido, no datos perdidos.
            privacy.log_exception(
                logger, f"No se pudo anotar el encolado del {fecha.isoformat()}", exc
            )
        encoladas.append(fecha)
    return encoladas


def run_forever(
    *,
    hour: int,
    minute: int = 0,
    store: RunStore,
    enqueue: Callable[[str], str] | None = None,
    sleep: Callable[[float], object] = time.sleep,
    clock: Callable[[], dt.datetime] | None = None,
    backfill_days: int = 7,
    requeue_after_seconds: float = 6 * 3600,
    catch_up_on_start: bool = True,
    max_iterations: int | None = None,
) -> None:
    """Bucle del planificador: ciclo de recuperación al arrancar y uno por día.

    Args:
        store: registro donde consultar y anotar el estado de cada día.
        enqueue: función que encola la ingesta de una fecha ISO y devuelve el
            id del job (inyectable en tests). Por defecto,
            :func:`normarag.ingestion.worker.enqueue_ingest`.
        sleep/clock: inyectables para testear el bucle sin esperar de verdad.
        catch_up_on_start: ejecuta un ciclo inmediato con la última hora que
            ya tocaba, para recuperar lo perdido mientras el proceso no estaba.
        max_iterations: tope de ciclos programados (tests; producción, None).

    Un fallo del ciclo entero (el registro no responde) tampoco tumba el
    proceso: se registra y se vuelve a intentar en el siguiente.
    """
    if enqueue is None:
        from normarag.ingestion.worker import enqueue_ingest

        enqueue = lambda date_iso: enqueue_ingest(SOURCE, date_iso=date_iso)  # noqa: E731

    clock = clock or dt.datetime.now

    def _ciclo(until: dt.date) -> None:
        try:
            run_cycle(
                store=store,
                enqueue=enqueue,
                until=until,
                backfill_days=backfill_days,
                requeue_after_seconds=requeue_after_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - el planificador no se cae por un ciclo
            privacy.log_exception(
                logger,
                f"El ciclo hasta el {until.isoformat()} falló (¿registro inaccesible?); se "
                "reintenta en el siguiente",
                exc,
            )

    if catch_up_on_start:
        ahora = clock()
        vencida = last_due(ahora, hour, minute)
        logger.info("Ciclo de recuperación al arrancar (última hora vencida: %s)", vencida)
        _ciclo(ingest_date_for(vencida))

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
        _ciclo(ingest_date_for(objetivo))


def idle_forever(
    *,
    sleep: Callable[[float], object] = time.sleep,
    interval_seconds: float = 3600.0,
    max_iterations: int | None = None,
) -> None:
    """Espera indefinida con el planificador deshabilitado.

    Salir del proceso parecía lo natural, pero el servicio de compose lleva
    ``restart: unless-stopped``: un proceso que termina se relanza sin parar,
    y el log se llena del mismo aviso cada pocos segundos.
    """
    logger.warning(
        "Planificador deshabilitado (NORMARAG_INGEST_SCHEDULE_ENABLED=false); el proceso "
        "queda en espera para que compose no lo reinicie en bucle"
    )
    iteraciones = 0
    while max_iterations is None or iteraciones < max_iterations:
        iteraciones += 1
        sleep(interval_seconds)


def main() -> None:
    """Punto de entrada del servicio de planificación."""
    from normarag.config import get_settings
    from normarag.observability import configure_logging, configure_privacy

    configure_logging()
    settings = get_settings()
    # La misma política que el resto de procesos (captura, logs de terceros).
    configure_privacy(settings)
    if not settings.ingest_schedule_enabled:
        idle_forever()
        return

    from normarag.ingestion.registry import IngestionRegistry

    logger.info(
        "Planificador activo: ingesta diaria del BOE a las %02d:%02d, con backfill de %d días",
        settings.ingest_schedule_hour,
        settings.ingest_schedule_minute,
        settings.ingest_backfill_days,
    )
    run_forever(
        hour=settings.ingest_schedule_hour,
        minute=settings.ingest_schedule_minute,
        store=IngestionRegistry(settings.postgres_dsn),
        backfill_days=settings.ingest_backfill_days,
        requeue_after_seconds=settings.ingest_requeue_after_hours * 3600.0,
    )


if __name__ == "__main__":
    main()
