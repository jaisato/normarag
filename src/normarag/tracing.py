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
que añadan otras instrumentaciones antes de que salga del proceso, con una
lista blanca: de lo que no es ``normarag.*`` solo sale un conjunto explícito de
atributos (:data:`ALLOWED_KEYS`). En boe-rag-observability-starter ese papel lo
hacían los procesadores ``attributes/privacy`` y ``transform/privacy_events``
del OpenTelemetry Collector; aquí no hay Collector, así que el filtro va dentro.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from opentelemetry.sdk.resources import OTELResourceDetector, Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Link, SpanContext, Status, StatusCode, TraceState

from normarag import __version__, privacy

#: Atributos de otras instrumentaciones (la telemetría nativa de FastAPI, sobre
#: todo) que pueden salir: la plantilla de la ruta, el método normalizado, el
#: estado, el tipo de error y los nombres de función. Nada más: ni la ruta real
#: (``url.path``) ni la query, ni el host (``server.address``, lo escribe el
#: cliente), ni el método tal como llegó, cabeceras, cuerpos, IP o navegador
#: del cliente, SQL, ni el contenido de instrumentaciones de LLM (``gen_ai.*``,
#: ``input.value``/``output.value``, ``traceloop.*``, ``langfuse.*``...).
ALLOWED_KEYS = frozenset(
    {
        "http.route",
        "http.request.method",
        "http.response.status_code",
        "url.scheme",
        "network.protocol.version",
        "error.type",
        "exception.type",
        "exception.escaped",
        "code.function.name",
    }
)
#: Prefijos de atributos que también salen (configuración del servicio).
ALLOWED_PREFIXES = ("service.",)
#: Atributos propios: la primera barrera (``observe_span``) ya decidió qué llevan.
_OWN_PREFIX = "normarag."
#: Atributos de contenido de normarag: solo existen con la captura activa.
_CONTENT_PATTERN = re.compile(r"^normarag\..+\.(?:text|previews)$")
#: Mensaje y traza de una excepción: pueden llevar la consulta, una ruta o la
#: respuesta de un proveedor. ``exception.type`` sí sale.
_EXCEPTION_TEXT_KEYS = frozenset({"exception.message", "exception.stacktrace"})
#: Eventos que salen: los del pipeline (``trace_event``) y el de una excepción.
#: Ninguno más (los de instrumentaciones de LLM llevan prompts y respuestas).
_ALLOWED_EVENT = re.compile(r"^(?:normarag\..+|exception)$")
#: Descripción de estado aceptable: un nombre de tipo (``RuntimeError``).
_TYPE_NAME = re.compile(r"^[A-Za-z_][\w.]*$")


def _redacted(value: object) -> object:
    if isinstance(value, str):
        return privacy.redact_pii(value)
    if isinstance(value, Sequence) and not isinstance(value, bytes):
        return [privacy.redact_pii(v) if isinstance(v, str) else v for v in value]
    return value


def _allowed(key: str) -> bool:
    return key.startswith(_OWN_PREFIX) or key in ALLOWED_KEYS or key.startswith(ALLOWED_PREFIXES)


def clean_attributes(attributes: Mapping[str, object] | None) -> dict[str, object]:
    """Los atributos que pueden salir, con la política vigente de captura."""
    capture = privacy.capture_content_enabled()
    clean: dict[str, object] = {}
    for key, value in (attributes or {}).items():
        if _CONTENT_PATTERN.match(key) or key in _EXCEPTION_TEXT_KEYS:
            if capture:
                clean[key] = _redacted(value)
        elif _allowed(key):
            clean[key] = value
    return clean


def _clean_context(context: SpanContext | None) -> SpanContext | None:
    """El contexto sin ``tracestate``: lo puede escribir el cliente (o cualquier
    servicio por el que pase la traza) y viaja con cada span."""
    if context is None:
        return None
    return SpanContext(
        trace_id=context.trace_id,
        span_id=context.span_id,
        is_remote=context.is_remote,
        trace_flags=context.trace_flags,
        trace_state=TraceState(),
    )


def _clean_links(links: Sequence[Link]) -> list[Link]:
    return [
        Link(_clean_context(link.context), clean_attributes(link.attributes))  # type: ignore[arg-type]
        for link in links
    ]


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
    """Copia de ``span`` sin lo que no puede salir del proceso.

    El resource (``service.*`` y ``OTEL_RESOURCE_ATTRIBUTES``) es configuración
    del operador y sale tal cual.
    """
    events = [
        Event(event.name, clean_attributes(event.attributes), event.timestamp)
        for event in span.events
        if _ALLOWED_EVENT.match(event.name)
    ]
    return ReadableSpan(
        name=span.name,
        context=_clean_context(span.context),
        parent=_clean_context(span.parent),
        resource=span.resource,
        attributes=clean_attributes(span.attributes),  # type: ignore[arg-type]
        events=events,
        links=_clean_links(span.links),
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
        service_name: ``service.name`` por defecto.
        exporter: destino de los spans. Por defecto, OTLP/HTTP configurado por
            las variables ``OTEL_EXPORTER_OTLP_*``. Los tests pasan uno en memoria.
        batch: exportación en segundo plano por lotes (producción) o síncrona
            span a span (tests: lo exportado se puede leer nada más terminar).

    ``service.name``, ``service.namespace`` (``normarag``) y ``service.version``
    son valores por defecto: ``OTEL_SERVICE_NAME`` y ``OTEL_RESOURCE_ATTRIBUTES``
    mandan sobre ellos, como en cualquier otro servicio.

    El muestreo es el del SDK (``parentbased_always_on``, ajustable con
    ``OTEL_TRACES_SAMPLER``): un colector con muestreo de cola necesita recibir
    todas las trazas para decidir cuáles guarda. La API descarta el contexto de
    traza que manda el cliente (``normarag.api.app``), así que cada petición es
    una traza raíz con un ``trace_id`` del proceso.
    """
    if exporter is None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter()
    defaults = {
        "service.name": service_name,
        "service.namespace": "normarag",
        "service.version": __version__,
    }
    # Resource.create pone sus atributos por encima de los del entorno: se le
    # pasan los de normarag con los del entorno ya encima.
    from_environment = dict(OTELResourceDetector().detect().attributes)
    resource = Resource.create({**defaults, **from_environment})
    provider = TracerProvider(resource=resource)
    target = PrivacySpanExporter(exporter)
    provider.add_span_processor(
        BatchSpanProcessor(target) if batch else SimpleSpanProcessor(target)
    )
    return provider
