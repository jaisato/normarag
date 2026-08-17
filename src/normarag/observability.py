"""Observabilidad: métricas Prometheus opcionales sobre hooks estables.

Los hooks (:func:`trace_event`, :func:`observe_span`) son puntos de enganche que
el resto del código usa sin saber qué hay detrás. Con el grupo opcional ``obs``
instalado alimentan métricas Prometheus expuestas en ``/metrics``; sin él siguen
siendo no-op y solo escriben en el log de DEBUG.

Lo que se mide está elegido para responder a las preguntas que importan en un
RAG jurídico y que antes no tenían respuesta en producción:

* ¿cuánto tarda cada etapa (recuperación, generación) y dónde está el cuello?
* ¿con qué frecuencia el sistema se abstiene por falta de evidencia?
* ¿cuántas de las citas que emite el modelo resisten la verificación?

Esa última es la métrica de calidad del producto: una subida de citas no
verificadas significa que el modelo está alucinando fuentes.

TODO(jairo): exportar los mismos eventos a Langfuse para trazas por consulta.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger("normarag.observability")

_metrics: dict[str, Any] = {}
_enabled = False


def setup_metrics() -> bool:
    """Inicializa las métricas si el grupo ``obs`` está instalado.

    Returns:
        ``True`` si las métricas quedaron activas.
    """
    global _enabled
    if _enabled:
        return True
    try:
        # Import perezoso: grupo opcional "obs".
        from prometheus_client import Counter, Histogram
    except ImportError:
        logger.info(
            "Métricas no disponibles (instala el grupo 'obs'); "
            "los hooks de observabilidad quedan como no-op"
        )
        return False

    _metrics["span_seconds"] = Histogram(
        "normarag_span_seconds",
        "Duración de cada etapa del pipeline de consulta",
        ["span"],
    )
    _metrics["events"] = Counter(
        "normarag_events_total", "Eventos del pipeline por tipo", ["kind"]
    )
    _metrics["citations"] = Counter(
        "normarag_citations_total",
        "Citas emitidas por el modelo, según superen o no la verificación",
        ["estado"],
    )
    _metrics["abstentions"] = Counter(
        "normarag_abstentions_total",
        "Respuestas sin evidencia suficiente (el LLM ni siquiera se invoca)",
    )
    _enabled = True
    logger.info("Métricas Prometheus activas en /metrics")
    return True


def metrics_enabled() -> bool:
    """Indica si las métricas están activas."""
    return _enabled


def trace_event(kind: str, payload: dict[str, Any] | None = None) -> None:
    """Registra un evento de traza.

    Args:
        kind: tipo de evento (p. ej. ``ask``, ``search``, ``ingest``).
        payload: metadatos serializables del evento. **No** debe contener texto
            del usuario: los eventos acaban en logs y métricas.
    """
    logger.debug("trace_event kind=%s payload=%s", kind, payload)
    if not _enabled:
        return
    _metrics["events"].labels(kind=kind).inc()
    data = payload or {}
    if kind == "ask_no_evidence":
        _metrics["abstentions"].inc()
    if kind == "ask":
        total = int(data.get("n_citations", 0))
        verificadas = int(data.get("n_verificadas", 0))
        if verificadas:
            _metrics["citations"].labels(estado="verificada").inc(verificadas)
        if total - verificadas > 0:
            _metrics["citations"].labels(estado="no_verificada").inc(total - verificadas)


@contextmanager
def observe_span(name: str, **attrs: Any) -> Iterator[None]:
    """Mide la duración de una etapa y la publica como histograma."""
    logger.debug("span_start name=%s attrs=%s", name, attrs)
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.debug("span_end name=%s elapsed=%.3fs", name, elapsed)
        if _enabled:
            _metrics["span_seconds"].labels(span=name).observe(elapsed)


def reset() -> None:
    """Descarta las métricas registradas (aislamiento entre tests).

    Hay que darlas de baja del registro global de Prometheus: si solo se
    limpiara el diccionario, el siguiente :func:`setup_metrics` fallaría al
    intentar registrar unas series que ya existen.
    """
    global _enabled
    if _metrics:
        try:
            from prometheus_client import REGISTRY

            for collector in list(_metrics.values()):
                REGISTRY.unregister(collector)
        except (ImportError, KeyError):
            pass
    _metrics.clear()
    _enabled = False
