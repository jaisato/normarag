"""Tests del planificador de ingesta diaria (sin reloj real, sin Redis)."""

from __future__ import annotations

import datetime as dt

from normarag.ingestion.scheduler import ingest_date_for, next_run, run_forever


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


def test_se_ingiere_el_boletin_del_propio_dia() -> None:
    assert ingest_date_for(dt.datetime(2026, 8, 21, 6, 0)) == dt.date(2026, 8, 21)


def test_el_bucle_encola_la_fecha_correcta() -> None:
    encoladas: list[str] = []
    esperas: list[float] = []
    reloj = iter([dt.datetime(2026, 8, 20, 5, 0), dt.datetime(2026, 8, 21, 5, 0)])

    run_forever(
        hour=6,
        enqueue=lambda date_iso: encoladas.append(date_iso) or "job-1",
        sleep=esperas.append,
        clock=lambda: next(reloj),
        max_iterations=2,
    )
    assert encoladas == ["2026-08-20", "2026-08-21"]
    assert esperas == [3600.0, 3600.0]  # de 05:00 a 06:00


def test_un_fallo_al_encolar_no_tumba_el_planificador() -> None:
    """Redis caído un día no puede parar la ingesta de los siguientes.

    La ingesta es idempotente: el boletín no encolado lo recoge cualquier
    ejecución posterior, así que el fallo se registra y se sigue.
    """
    intentos: list[str] = []

    def _encola_fallando(date_iso: str) -> str:
        intentos.append(date_iso)
        raise ConnectionError("Redis no responde")

    reloj = iter([dt.datetime(2026, 8, 20, 5, 0), dt.datetime(2026, 8, 21, 5, 0)])
    run_forever(
        hour=6,
        enqueue=_encola_fallando,
        sleep=lambda s: None,
        clock=lambda: next(reloj),
        max_iterations=2,
    )
    assert intentos == ["2026-08-20", "2026-08-21"], "debe seguir intentándolo"
