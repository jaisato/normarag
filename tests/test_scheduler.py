"""Tests del planificador de ingesta diaria (sin reloj real, sin Redis, sin BD)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from pathlib import Path

import pytest

from normarag.ingestion.registry import (
    RUN_ENQUEUED,
    RUN_ERROR,
    RUN_PROCESSED,
    RUN_RUNNING,
    RunState,
)
from normarag.ingestion.scheduler import (
    backfill_window,
    dates_to_enqueue,
    idle_forever,
    ingest_date_for,
    last_due,
    next_run,
    run_cycle,
    run_forever,
)

D = dt.date
HORA = 6


class FakeRunStore:
    """Registro en memoria: estado por día y antigüedad controlada por el test."""

    def __init__(self, estados: dict[dt.date, RunState] | None = None) -> None:
        self.estados = dict(estados or {})
        self.anotaciones: list[tuple[dt.date, str, str | None]] = []
        self.fallar_lectura = False

    def run_statuses(self, source: str, dates: Sequence[dt.date]) -> dict[dt.date, RunState]:
        if self.fallar_lectura:
            raise ConnectionError("postgres no responde")
        return {d: self.estados[d] for d in dates if d in self.estados}

    def record_run(
        self, source: str, run_date: dt.date, status: str, *, job_id: str | None = None
    ) -> None:
        self.anotaciones.append((run_date, status, job_id))
        self.estados[run_date] = RunState(status=status, age_seconds=0.0)


def _encolador(encoladas: list[str]):
    def _enqueue(date_iso: str) -> str:
        encoladas.append(date_iso)
        return f"job-{date_iso}"

    return _enqueue


# --- cálculo de fechas -------------------------------------------------------


def test_proxima_ejecucion_hoy_si_no_ha_pasado() -> None:
    ahora = dt.datetime(2026, 8, 20, 5, 30)
    assert next_run(ahora, hour=6) == dt.datetime(2026, 8, 20, 6, 0)


def test_proxima_ejecucion_manana_si_ya_paso() -> None:
    ahora = dt.datetime(2026, 8, 20, 6, 0, 1)
    assert next_run(ahora, hour=6) == dt.datetime(2026, 8, 21, 6, 0)


def test_justo_a_la_hora_va_al_dia_siguiente() -> None:
    """En el instante exacto se considera pasada: evita encolar dos veces."""
    ahora = dt.datetime(2026, 8, 20, 6, 0, 0)
    assert next_run(ahora, hour=6) == dt.datetime(2026, 8, 21, 6, 0)


def test_ultima_hora_vencida_es_hoy_o_ayer() -> None:
    assert last_due(dt.datetime(2026, 8, 20, 10, 0), hour=6) == dt.datetime(2026, 8, 20, 6, 0)
    assert last_due(dt.datetime(2026, 8, 20, 3, 0), hour=6) == dt.datetime(2026, 8, 19, 6, 0)
    # En el instante exacto ya ha vencido (simétrico con next_run).
    assert last_due(dt.datetime(2026, 8, 20, 6, 0), hour=6) == dt.datetime(2026, 8, 20, 6, 0)


def test_se_ingiere_el_boletin_del_propio_dia() -> None:
    assert ingest_date_for(dt.datetime(2026, 8, 21, 6, 0)) == D(2026, 8, 21)


def test_la_ventana_termina_en_la_fecha_y_va_en_orden() -> None:
    assert backfill_window(D(2026, 8, 20), 3) == [D(2026, 8, 18), D(2026, 8, 19), D(2026, 8, 20)]
    assert backfill_window(D(2026, 8, 20), 0) == [D(2026, 8, 20)], "mínimo, el propio día"


def test_que_dias_se_encolan() -> None:
    ventana = backfill_window(D(2026, 8, 20), 6)
    estados = {
        D(2026, 8, 15): RunState(RUN_PROCESSED, 5 * 86400),  # hecho: no
        D(2026, 8, 16): RunState(RUN_ERROR, 4 * 86400),  # falló: sí
        D(2026, 8, 17): RunState(RUN_ENQUEUED, 8 * 3600),  # encolado hace 8 h: perdido, sí
        D(2026, 8, 18): RunState(RUN_ENQUEUED, 600),  # encolado hace 10 min: no
        D(2026, 8, 19): RunState(RUN_RUNNING, 1200),  # en curso: no
        # 2026-08-20 no consta: sí
    }
    pendientes = dates_to_enqueue(ventana, estados, requeue_after_seconds=6 * 3600)
    assert pendientes == [D(2026, 8, 16), D(2026, 8, 17), D(2026, 8, 20)]


# --- ciclo -------------------------------------------------------------------


def test_el_ciclo_encola_los_pendientes_y_los_anota() -> None:
    store = FakeRunStore({D(2026, 8, 19): RunState(RUN_PROCESSED, 86400)})
    encoladas: list[str] = []
    hechas = run_cycle(
        store=store,
        enqueue=_encolador(encoladas),
        until=D(2026, 8, 20),
        backfill_days=3,
        requeue_after_seconds=3600,
    )
    assert hechas == [D(2026, 8, 18), D(2026, 8, 20)]
    assert encoladas == ["2026-08-18", "2026-08-20"]
    assert store.anotaciones == [
        (D(2026, 8, 18), RUN_ENQUEUED, "job-2026-08-18"),
        (D(2026, 8, 20), RUN_ENQUEUED, "job-2026-08-20"),
    ]


def test_un_fallo_al_encolar_un_dia_no_interrumpe_los_demas() -> None:
    """Redis caído un rato no puede parar la ingesta; el día queda pendiente."""
    store = FakeRunStore()
    intentos: list[str] = []

    def _falla_el_primero(date_iso: str) -> str:
        intentos.append(date_iso)
        if len(intentos) == 1:
            raise ConnectionError("Redis no responde")
        return "job"

    hechas = run_cycle(
        store=store,
        enqueue=_falla_el_primero,
        until=D(2026, 8, 20),
        backfill_days=2,
        requeue_after_seconds=3600,
    )
    assert intentos == ["2026-08-19", "2026-08-20"]
    assert hechas == [D(2026, 8, 20)]
    assert D(2026, 8, 19) not in store.estados, "sin anotar: se reintenta en el siguiente ciclo"


def test_un_dia_ya_encolado_no_se_repite_en_el_siguiente_ciclo() -> None:
    """Regresión del propio backfill: no debe duplicar jobs de un día en curso."""
    store = FakeRunStore()
    encoladas: list[str] = []
    for _ in range(2):
        run_cycle(
            store=store,
            enqueue=_encolador(encoladas),
            until=D(2026, 8, 20),
            backfill_days=2,
            requeue_after_seconds=3600,
        )
    assert encoladas == ["2026-08-19", "2026-08-20"]


# --- bucle -------------------------------------------------------------------


def test_al_arrancar_recupera_lo_perdido_y_luego_encola_cada_dia() -> None:
    """Arranca a las 05:00 del 20: la última hora vencida es el 19 a las 06:00.

    El ciclo de arranque cubre hasta el 19 (ventana de 2 días: 18 y 19); el
    primer ciclo programado, a las 06:00 del 20, encola el 20; el segundo, el 21.
    """
    store = FakeRunStore({D(2026, 8, 18): RunState(RUN_PROCESSED, 86400)})
    encoladas: list[str] = []
    esperas: list[float] = []
    reloj = iter(
        [
            dt.datetime(2026, 8, 20, 5, 0),  # arranque (recuperación)
            dt.datetime(2026, 8, 20, 5, 0),  # ciclo 1
            dt.datetime(2026, 8, 21, 5, 0),  # ciclo 2
        ]
    )
    run_forever(
        hour=HORA,
        store=store,
        enqueue=_encolador(encoladas),
        sleep=esperas.append,
        clock=lambda: next(reloj),
        backfill_days=2,
        requeue_after_seconds=3600,
        max_iterations=2,
    )
    assert encoladas == ["2026-08-19", "2026-08-20", "2026-08-21"]
    assert esperas == [3600.0, 3600.0]  # de 05:00 a 06:00, dos veces


def test_un_reinicio_a_media_manana_no_pierde_el_boletin_del_dia() -> None:
    """Regresión: antes, arrancar a las 10:00 esperaba a mañana y hoy se perdía."""
    store = FakeRunStore()
    encoladas: list[str] = []
    run_forever(
        hour=HORA,
        store=store,
        enqueue=_encolador(encoladas),
        sleep=lambda s: None,
        clock=lambda: dt.datetime(2026, 8, 20, 10, 0),
        backfill_days=1,
        requeue_after_seconds=3600,
        max_iterations=0,
    )
    assert encoladas == ["2026-08-20"]


def test_un_registro_inaccesible_no_tumba_el_planificador() -> None:
    store = FakeRunStore()
    store.fallar_lectura = True
    encoladas: list[str] = []
    reloj = iter([dt.datetime(2026, 8, 20, 5, 0)] * 3)
    run_forever(
        hour=HORA,
        store=store,
        enqueue=_encolador(encoladas),
        sleep=lambda s: None,
        clock=lambda: next(reloj),
        max_iterations=2,
    )
    assert encoladas == []  # nunca reventó: consumió los tres ticks del reloj


def test_sin_recuperacion_al_arrancar_solo_encola_lo_programado() -> None:
    store = FakeRunStore()
    encoladas: list[str] = []
    reloj = iter([dt.datetime(2026, 8, 20, 5, 0)])
    run_forever(
        hour=HORA,
        store=store,
        enqueue=_encolador(encoladas),
        sleep=lambda s: None,
        clock=lambda: next(reloj),
        backfill_days=1,
        catch_up_on_start=False,
        max_iterations=1,
    )
    assert encoladas == ["2026-08-20"]


def test_deshabilitado_espera_en_vez_de_salir() -> None:
    """Con restart: unless-stopped, salir era reiniciarse en bucle."""
    esperas: list[float] = []
    idle_forever(sleep=esperas.append, interval_seconds=3600.0, max_iterations=3)
    assert esperas == [3600.0] * 3


def test_el_planificador_aplica_la_politica_de_privacidad(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """La misma política que el resto de procesos: clave de las huellas y captura."""
    from normarag import privacy
    from normarag.config import get_settings
    from normarag.ingestion import scheduler

    estado: list[tuple[bool, bool]] = []
    monkeypatch.chdir(tmp_path)  # sin un .env del desarrollador
    monkeypatch.setenv("NORMARAG_TELEMETRY_HASH_KEY", "clave-del-despliegue-de-prueba")
    monkeypatch.setenv("NORMARAG_TELEMETRY_CAPTURE_CONTENT", "true")
    monkeypatch.setenv("NORMARAG_INGEST_SCHEDULE_ENABLED", "false")
    monkeypatch.setattr(
        scheduler,
        "idle_forever",
        lambda **kwargs: estado.append(
            (privacy.hash_key_configured(), privacy.capture_content_enabled())
        ),
    )
    get_settings.cache_clear()

    scheduler.main()

    assert estado == [(True, True)]
