"""Exportación de trazas por OTLP/HTTP con filtro de privacidad (grupo ``otel``).

Exige ``opentelemetry-sdk`` y ``opentelemetry-exporter-otlp-proto-http``; solo
lo importan :func:`normarag.observability.configure_tracing` y los tests, así
que sin el grupo la API arranca igual (sin trazas).

El destino se configura con las variables estándar de OpenTelemetry, que lee
el propio exportador: ``OTEL_EXPORTER_OTLP_ENDPOINT`` (o
``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT``), ``OTEL_EXPORTER_OTLP_HEADERS``
(credenciales del colector), ``OTEL_SERVICE_NAME``, ``OTEL_RESOURCE_ATTRIBUTES``
y ``OTEL_TRACES_SAMPLER``. OTLP/HTTP y no gRPC: no arrastra ``grpcio`` y es el
único protocolo que aceptan algunos destinos (Langfuse, por ejemplo).

:class:`PrivacySpanExporter` es la segunda barrera. La primera son los propios
spans, que nacen sin contenido (:mod:`normarag.observability`); esta filtra lo
que añadan otras instrumentaciones antes de que salga del proceso. En
boe-rag-observability-starter ese papel lo hacían los procesadores
``attributes/privacy`` y ``transform/privacy_events`` del OpenTelemetry
Collector; aquí no hay Collector, así que el filtro va dentro.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Status, StatusCode

from normarag import __version__, privacy

#: Atributos que nunca salen: URL con su query, cuerpos, SQL, la IP y el
#: navegador del cliente e identificadores de usuario o sesión.
_DROPPED_KEYS = frozenset(
    {
        "url.full",
        "url.query",
        "http.url",
        "http.target",
        "http.request.body",
        "http.response.body",
        "db.statement",
        "db.query.text",
        "client.address",
        "client.port",
        "net.peer.ip",
        "net.peer.port",
        "net.sock.peer.addr",
        "net.sock.peer.port",
        "http.client_ip",
        "user_agent.original",
        "http.user_agent",
        "enduser.id",
        "user.id",
        "session.id",
    }
)
#: Cabeceras HTTP y prompts/completions de instrumentaciones de LLM.
_DROPPED_PATTERN = re.compile(
    r"^(?:http\.(?:request|response)\.header\."
    r"|gen_ai\.(?:prompt|completion|input|output|system_instructions)"
    r"|llm\.(?:prompt|completion|input|output|messages|content))"
)
#: Atributos de contenido de normarag: solo existen con la captura activa.
_CONTENT_PATTERN = re.compile(r"^normarag\..+\.(?:text|previews)$")
#: Mensaje y traza de una excepción: pueden llevar la consulta, una ruta o la
#: respuesta de un proveedor. ``exception.type`` sí sale.
_EXCEPTION_TEXT_KEYS = frozenset({"exception.message", "exception.stacktrace"})
#: Descripción de estado aceptable: un nombre de tipo (``RuntimeError``).
_TYPE_NAME = re.compile(r"^[A-Za-z_][\w.]*$")


def _redacted(value: object) -> object:
    if isinstance(value, str):
        return privacy.redact_pii(value)
    if isinstance(value, Sequence) and not isinstance(value, bytes):
        return [privacy.redact_pii(v) if isinstance(v, str) else v for v in value]
    return value


def clean_attributes(attributes: Mapping[str, object] | None) -> dict[str, object]:
    """Los atributos que pueden salir, con la política vigente de captura."""
    capture = privacy.capture_content_enabled()
    clean: dict[str, object] = {}
    for key, value in (attributes or {}).items():
        if key in _DROPPED_KEYS or _DROPPED_PATTERN.match(key):
            continue
        if _CONTENT_PATTERN.match(key) or key in _EXCEPTION_TEXT_KEYS:
            if not capture:
                continue
            value = _redacted(value)
        clean[key] = value
    return clean


def _clean_status(status: Status) -> Status:
    if status.status_code is not StatusCode.ERROR or not status.description:
        return status
    description = status.description
    if privacy.capture_content_enabled():
        return Status(StatusCode.ERROR, privacy.redact_pii(description))
    # El SDK pone "Tipo: mensaje" al cerrar un span con una excepción.
    head = description.split(":", 1)[0].strip()
    return Status(StatusCode.ERROR, head if _TYPE_NAME.match(head) else None)


def sanitize_span(span: ReadableSpan) -> ReadableSpan:
    """Copia de ``span`` sin lo que no puede salir del proceso."""
    events = [
        Event(event.name, clean_attributes(event.attributes), event.timestamp)
        for event in span.events
    ]
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=clean_attributes(span.attributes),  # type: ignore[arg-type]
        events=events,
        links=span.links,
        kind=span.kind,
        status=_clean_status(span.status),
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


class PrivacySpanExporter(SpanExporter):
    """Envuelve un exportador y le entrega los spans ya saneados."""

    def __init__(self, inner: SpanExporter) -> None:
        self._inner = inner

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self._inner.export([sanitize_span(span) for span in spans])

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self._inner.force_flush(timeout_millis)


def build_tracer_provider(
    *,
    service_name: str,
    exporter: SpanExporter | None = None,
    batch: bool = True,
) -> TracerProvider:
    """Proveedor de trazas con el filtro de privacidad delante del exportador.

    Args:
        service_name: ``service.name`` por defecto; ``OTEL_SERVICE_NAME`` manda.
        exporter: destino de los spans. Por defecto, OTLP/HTTP configurado por
            las variables ``OTEL_EXPORTER_OTLP_*``. Los tests pasan uno en memoria.
        batch: exportación en segundo plano por lotes (producción) o síncrona
            span a span (tests: lo exportado se puede leer nada más terminar).

    El muestreo es el del SDK (``parentbased_always_on``, ajustable con
    ``OTEL_TRACES_SAMPLER``): un colector con muestreo de cola necesita recibir
    todas las trazas para decidir cuáles guarda.
    """
    if exporter is None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter()
    resource = Resource.create(
        {
            "service.name": os.getenv("OTEL_SERVICE_NAME") or service_name,
            "service.namespace": "normarag",
            "service.version": __version__,
        }
    )
    provider = TracerProvider(resource=resource)
    target = PrivacySpanExporter(exporter)
    provider.add_span_processor(
        BatchSpanProcessor(target) if batch else SimpleSpanProcessor(target)
    )
    return provider
