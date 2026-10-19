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
atributos (:data:`ALLOWED_KEYS`) y, con la captura apagada, de lo que sí lo es,
solo los atributos y eventos que emite el código (:data:`OWN_ATTRIBUTES`,
:data:`OWN_EVENTS`) con un valor del tipo esperado: cualquiera puede poner un
atributo ``normarag.*`` en un span. En boe-rag-observability-starter ese papel lo
hacían los procesadores ``attributes/privacy`` y ``transform/privacy_events``
del OpenTelemetry Collector; aquí no hay Collector, así que el filtro va dentro.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from opentelemetry.sdk.resources import OTELResourceDetector, Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Link, SpanContext, Status, StatusCode, TraceState
from opentelemetry.util.types import Attributes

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
#: Eventos que salen con la captura activa: los del pipeline y el de una
#: excepción (los de instrumentaciones de LLM llevan prompts y respuestas).
_ALLOWED_EVENT = re.compile(r"^(?:normarag\..+|exception)$")


# --- Atributos propios: lista explícita y tipo esperado ---------------------
def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_bool(value: object) -> bool:
    return isinstance(value, bool)


def _is_list(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, str | bytes)


def _numbers(value: object) -> bool:
    return _is_list(value) and all(_is_number(item) for item in value)  # type: ignore[attr-defined]


def _text(pattern: str) -> Callable[[object], bool]:
    compiled = re.compile(pattern)
    return lambda value: isinstance(value, str) and compiled.fullmatch(value) is not None


def _texts(pattern: str) -> Callable[[object], bool]:
    single = _text(pattern)
    return lambda value: _is_list(value) and all(single(item) for item in value)  # type: ignore[attr-defined]


#: Huella de un texto (:func:`normarag.privacy.fingerprint`).
_FINGERPRINT = rf"[0-9a-f]{{{privacy.FINGERPRINT_CHARS}}}"
#: Un id tal como lo deja :func:`normarag.privacy.safe_id`: del BOE o de arXiv
#: (públicos), el seudónimo de un documento local o el UUID de un punto de
#: Qdrant, con el sufijo de artículo y fragmento (``#art-14#c0``, slugs del
#: rótulo); o vacío (un payload sin el campo).
_SAFE_ID = (
    r"(?:(?:BOE-[A-Z]-\d{4}-\d{1,7}"
    r"|arxiv:(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?"
    rf"|local:[0-9a-f]{{{privacy.PSEUDONYM_CHARS}}}"
    r"|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
    r"(?:#[a-z0-9-]+)*)?"
)
#: Los atributos ``normarag.*`` que emite el código (``observe_span``,
#: ``SpanRecorder.set`` y ``trace_event``) y lo que puede llevar cada uno. Con
#: la captura apagada, la segunda barrera solo deja salir estos, y solo con un
#: valor del tipo esperado; el resto (otra clave, otro tipo, un texto que no es
#: una huella ni un id) se descarta, también en los eventos.
OWN_ATTRIBUTES: Mapping[str, Callable[[object], bool]] = {
    # Spans normarag.search y normarag.retrieval (api/app.py).
    "normarag.query.length": _is_int,
    "normarag.query.hash": _text(_FINGERPRINT),
    "normarag.top_k": _is_int,
    "normarag.filters": _text(r"[a-z_]+(?:,[a-z_]+)*"),
    "normarag.results": _is_int,
    "normarag.reranked": _is_bool,
    "normarag.top_score": _is_number,
    "normarag.scores": _numbers,
    "normarag.point_ids": _texts(_SAFE_ID),
    "normarag.doc_ids": _texts(_SAFE_ID),
    "normarag.parent_ids": _texts(_SAFE_ID),
    "normarag.chunks.count": _is_int,
    "normarag.chunks.lengths": _numbers,
    "normarag.evidence": _is_bool,
    # Span normarag.generation: el modelo es configuración (Label).
    "normarag.model": _text(r"[\w.:/@+-]{1,120}"),
    "normarag.streaming": _is_bool,
    "normarag.answer.length": _is_int,
    "normarag.answer.hash": _text(_FINGERPRINT),
    "normarag.empty": _is_bool,
    # Etapas del retriever (retrieval/hybrid.py).
    "normarag.decomposition": _is_bool,
    "normarag.multi_query": _is_bool,
    "normarag.candidates": _is_int,
    "normarag.fragments": _is_int,
    "normarag.expanded": _is_int,
    # Eventos del pipeline (trace_event).
    "normarag.n_results": _is_int,
    "normarag.n_citations": _is_int,
    "normarag.n_verificadas": _is_int,
    "normarag.grounded": _is_bool,
    "normarag.source": _text(r"boe|arxiv|local"),
    "normarag.enqueue": _is_bool,
}
#: Los eventos que emite el código (``trace_event``); con la captura apagada,
#: solo salen estos y el de una excepción.
OWN_EVENTS = frozenset(
    {
        "normarag.search",
        "normarag.ask",
        "normarag.ask_no_evidence",
        "normarag.ask_cache_hit",
        "normarag.ask_empty_generation",
        "normarag.admin_ingest",
        "exception",
    }
)


def _redacted(value: object) -> object:
    if isinstance(value, str):
        return privacy.redact_pii(value)
    if isinstance(value, Sequence) and not isinstance(value, bytes):
        return [privacy.redact_pii(v) if isinstance(v, str) else v for v in value]
    return value


def _own_value_allowed(key: str, value: object, *, capture: bool) -> bool:
    """Un atributo ``normarag.*``: con la captura, cualquiera (el contenido ya va
    redactado); sin ella, solo los de :data:`OWN_ATTRIBUTES` con su tipo."""
    if capture:
        return True
    check = OWN_ATTRIBUTES.get(key)
    return check is not None and check(value)


def clean_attributes(attributes: Attributes) -> Attributes:
    """Los atributos que pueden salir, con la política vigente de captura."""
    capture = privacy.capture_content_enabled()
    # Cada valor sale de ``attributes`` tal cual o redactado (texto o lista), así
    # que sigue siendo un valor de atributo de OpenTelemetry. ``Any`` y no el
    # ``AnyValue`` de opentelemetry.util.types: en la 1.45.0 no es un alias que
    # mypy acepte como tipo, y pyproject admite desde la 1.44.
    clean: dict[str, Any] = {}
    for key, value in (attributes or {}).items():
        if _CONTENT_PATTERN.match(key) or key in _EXCEPTION_TEXT_KEYS:
            if capture:
                clean[key] = _redacted(value)
        elif key.startswith(_OWN_PREFIX):
            if _own_value_allowed(key, value, capture=capture):
                clean[key] = value
        elif key in ALLOWED_KEYS or key.startswith(ALLOWED_PREFIXES):
            clean[key] = value
    return clean


def _event_allowed(name: str) -> bool:
    if privacy.capture_content_enabled():
        return _ALLOWED_EVENT.match(name) is not None
    return name in OWN_EVENTS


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


def _clean_status(status: Status, error_type: object) -> Status:
    """La descripción de un estado de error: el texto que ponga la
    instrumentación, así que solo se conserva si es el ``error.type`` del span.

    El SDK pone ``Tipo: mensaje`` al cerrar un span con una excepción; sale el
    tipo. Una descripción de una palabra que no es ese tipo (el nombre de un
    fichero, p. ej.) no sale.
    """
    if status.status_code is not StatusCode.ERROR or not status.description:
        return status
    description = status.description
    if privacy.capture_content_enabled():
        return Status(StatusCode.ERROR, privacy.redact_pii(description))
    head = description.split(":", 1)[0].strip()
    return Status(StatusCode.ERROR, head if head and head == error_type else None)


def sanitize_span(span: ReadableSpan) -> ReadableSpan:
    """Copia de ``span`` sin lo que no puede salir del proceso.

    El resource (``service.*`` y ``OTEL_RESOURCE_ATTRIBUTES``) es configuración
    del operador y sale tal cual.
    """
    events = [
        # Mismo caso que ``attributes`` abajo: clean_attributes solo filtra
        # claves de un mapeo que ya cumplía el tipo de atributos de OTel.
        Event(event.name, clean_attributes(event.attributes), event.timestamp)  # type: ignore[arg-type]
        for event in span.events
        if _event_allowed(event.name)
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
        status=_clean_status(span.status, (span.attributes or {}).get("error.type")),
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
