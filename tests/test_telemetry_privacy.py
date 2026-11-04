"""Privacidad de la telemetría: lo que sale en spans, logs y métricas.

Porta la idea de ``tests/test_telemetry_privacy.py`` de
boe-rag-observability-starter: exportadores en memoria y centinelas en la
consulta, los fragmentos, la respuesta y las rutas de los ficheros locales.

* Modo por defecto: ningún centinela ni dato personal aparece en nada de lo
  exportado; sí la longitud y la huella, los ids, las puntuaciones.
* Con ``NORMARAG_TELEMETRY_CAPTURE_CONTENT``: el texto aparece, con la PII
  básica redactada.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import textwrap
import traceback
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("opentelemetry.sdk")

from fastapi.testclient import TestClient  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)
from opentelemetry.trace import (  # noqa: E402
    Link,
    NonRecordingSpan,
    SpanContext,
    StatusCode,
    TraceFlags,
    TraceState,
    set_span_in_context,
)

import normarag  # noqa: E402
from normarag import observability, privacy  # noqa: E402
from normarag.api import app as app_module  # noqa: E402
from normarag.api.app import create_app  # noqa: E402
from normarag.api.deps import get_generator, get_retriever  # noqa: E402
from normarag.config import Settings, get_settings  # noqa: E402
from normarag.ingestion import pipeline  # noqa: E402
from normarag.ingestion.local import local_doc_id  # noqa: E402
from normarag.observability import Content, observe_span  # noqa: E402
from normarag.retrieval.hybrid import RetrievedChunk  # noqa: E402
from normarag.tracing import PrivacySpanExporter, build_tracer_provider  # noqa: E402

CONSULTA = "CENTINELA_CONSULTA"
FRAGMENTO = "CENTINELA_FRAGMENTO"
RESPUESTA = "CENTINELA_RESPUESTA"
PII = {
    "[EMAIL]": "ana.garcia@example.com",
    "[DNI]": "12345678Z",
    "[TELEFONO]": "612 345 678",
    "[IBAN]": "ES91 2100 0418 4502 0005 1332",
}
PREGUNTA = (
    f"{CONSULTA}: me han despedido. Mi DNI es {PII['[DNI]']}, escribidme a "
    f"{PII['[EMAIL]']} o llamad al {PII['[TELEFONO]']}. ¿Me devolverán lo "
    f"cobrado en {PII['[IBAN]']}?"
)
#: Un documento local cuyo nombre es un dato personal: el id lleva su slug.
DOC_LOCAL = local_doc_id("clientes/Nomina Ana Garcia.pdf")
SLUG = "nomina-ana-garcia"
TEXTO_FRAGMENTO = f"{FRAGMENTO} Artículo 56. Despido improcedente. Contacto: {PII['[EMAIL]']}"
TEXTO_RESPUESTA = f"{RESPUESTA} Corresponde una indemnización [{DOC_LOCAL}, art. 56]."
#: Nada de esto puede aparecer con la captura apagada.
PROHIBIDO = [CONSULTA, FRAGMENTO, RESPUESTA, SLUG, *PII.values()]


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        id="11111111-1111-5111-8111-111111111111",
        score=0.87,
        payload={
            "texto": TEXTO_FRAGMENTO,
            "doc_id": DOC_LOCAL,
            "parent_id": f"{DOC_LOCAL}#art-56",
            "articulo": "Artículo 56",
            "titulo_norma": "Nomina Ana Garcia",
            "fuente": "local",
        },
    )


class FakeRetriever:
    def search(self, query, *, top_k=None, filters=None, expand_parents=False):
        return [_chunk()], True


class FakeGenerator:
    def __init__(self, fallo: BaseException | None = None) -> None:
        self.fallo = fallo

    def answer(self, question, chunks) -> str:
        if self.fallo is not None:
            raise self.fallo
        return TEXTO_RESPUESTA

    async def stream_answer(self, question, chunks) -> AsyncIterator[str]:
        yield TEXTO_RESPUESTA[:20]
        if self.fallo is not None:
            raise self.fallo
        yield TEXTO_RESPUESTA[20:]


class InMemoryLogExporter(logging.Handler):
    """Exportador de logs en memoria: cada registro tal como saldría formateado
    (mensaje y, si la hay, la traza de la excepción)."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.setFormatter(logging.Formatter("%(levelname)s %(name)s :: %(message)s"))
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))

    def text(self) -> str:
        return "\n".join(self.lines)


@pytest.fixture()
def spans() -> Iterator[InMemorySpanExporter]:
    """Spans de normarag (y de FastAPI) exportados a memoria por el filtro de privacidad."""
    exporter = InMemorySpanExporter()
    provider = build_tracer_provider(service_name="normarag-test", exporter=exporter, batch=False)
    observability.use_tracer_provider(provider)
    yield exporter
    provider.shutdown()


@pytest.fixture()
def spans_sin_filtro() -> Iterator[InMemorySpanExporter]:
    """Los spans tal como los crea normarag, sin la segunda barrera: lo que decide
    la primera (``observe_span``) por sí sola."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    observability.use_tracer_provider(provider)
    yield exporter
    provider.shutdown()


@pytest.fixture()
def logs() -> Iterator[InMemoryLogExporter]:
    """Todos los logs del proceso, desde DEBUG."""
    exporter = InMemoryLogExporter()
    root = logging.getLogger()
    nivel = root.level
    root.addHandler(exporter)
    root.setLevel(logging.DEBUG)
    yield exporter
    root.removeHandler(exporter)
    root.setLevel(nivel)


def _exportado(spans: InMemorySpanExporter) -> str:
    return "\n".join(span.to_json() for span in spans.get_finished_spans())


def _metricas() -> str:
    from prometheus_client import REGISTRY, generate_latest

    return generate_latest(REGISTRY).decode()


def _spans(spans: InMemorySpanExporter, nombre: str) -> list:
    encontrados = [s for s in spans.get_finished_spans() if s.name == nombre]
    assert encontrados, f"no se exportó {nombre}: {[s.name for s in spans.get_finished_spans()]}"
    return encontrados


def _span(spans: InMemorySpanExporter, nombre: str):
    return _spans(spans, nombre)[-1]


def _cliente(*, captura: bool, generador: FakeGenerator | None = None) -> TestClient:
    settings = Settings(
        _env_file=None,
        min_score_threshold=0.0,
        answer_cache_enabled=False,
        rate_limit_enabled=False,
        telemetry_capture_content=captura,
    )
    app = create_app(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever] = lambda: FakeRetriever()
    app.dependency_overrides[get_generator] = lambda: generador or FakeGenerator()
    return TestClient(app, raise_server_exceptions=False)


def _consultar_todo(client: TestClient) -> None:
    with client:
        assert client.post("/search", json={"query": PREGUNTA, "top_k": 5}).status_code == 200
        respuesta = client.post("/ask", json={"question": PREGUNTA, "filters": {"fuente": "local"}})
        assert respuesta.status_code == 200
        stream = client.post("/ask/stream", json={"question": PREGUNTA})
        assert '"event": "done"' in stream.text


def test_por_defecto_ni_spans_ni_logs_ni_metricas_llevan_contenido(
    spans: InMemorySpanExporter, logs: InMemoryLogExporter
) -> None:
    _consultar_todo(_cliente(captura=False))

    exportado = _exportado(spans)
    for prohibido in PROHIBIDO:
        assert prohibido not in exportado, f"{prohibido!r} en los spans"
        assert prohibido not in logs.text(), f"{prohibido!r} en los logs"
        assert prohibido not in _metricas(), f"{prohibido!r} en /metrics"

    # Lo que sí sale: longitud, huella, ids (el local sin su nombre) y puntuaciones.
    ask, stream = _spans(spans, "normarag.retrieval")
    for recuperacion in (ask, stream):
        attrs = recuperacion.attributes
        assert attrs["normarag.query.length"] == len(PREGUNTA)
        assert attrs["normarag.query.hash"] == privacy.fingerprint(PREGUNTA)
        assert attrs["normarag.doc_ids"] == (privacy.safe_id(DOC_LOCAL),)
        assert re.fullmatch(r"local:[0-9a-f]{12}", attrs["normarag.doc_ids"][0])
        assert attrs["normarag.parent_ids"] == (privacy.safe_id(DOC_LOCAL) + "#art-56",)
        assert attrs["normarag.scores"] == (0.87,)
        assert attrs["normarag.chunks.lengths"] == (len(TEXTO_FRAGMENTO),)
        assert attrs["normarag.evidence"] is True
    assert ask.attributes["normarag.filters"] == "fuente", "el nombre del filtro, no su valor"
    assert "normarag.filters" not in stream.attributes
    for generacion in _spans(spans, "normarag.generation"):
        assert generacion.attributes["normarag.answer.length"] == len(TEXTO_RESPUESTA)
    assert _span(spans, "normarag.search").attributes["normarag.top_k"] == 5
    assert not [
        clave
        for span in spans.get_finished_spans()
        for clave in span.attributes
        if clave.endswith((".text", ".previews"))
    ]
    # La telemetría nativa de FastAPI traza la petición con el proveedor de normarag.
    assert _span(spans, "POST /ask").attributes["http.route"] == "/ask"


def test_con_captura_el_contenido_aparece_redactado(
    spans: InMemorySpanExporter, logs: InMemoryLogExporter
) -> None:
    _consultar_todo(_cliente(captura=True))

    exportado = _exportado(spans)
    # Es contenido de verdad: la consulta, el fragmento y la respuesta...
    for centinela in (CONSULTA, FRAGMENTO, RESPUESTA):
        assert centinela in exportado
    # ...pero con la PII básica sustituida por su marcador.
    for marcador, dato in PII.items():
        assert dato not in exportado, f"{dato!r} sin redactar"
        assert marcador in exportado
    texto = _span(spans, "normarag.retrieval").attributes["normarag.query.text"]
    assert texto.startswith(f"{CONSULTA}: me han despedido. Mi DNI es [DNI]")
    assert "NORMARAG_TELEMETRY_CAPTURE_CONTENT=true" in logs.text()
    assert "no es apto para producción" in logs.text()


@pytest.mark.parametrize("current", [True, False])
@pytest.mark.parametrize("captura", [False, True])
def test_un_error_sale_como_su_tipo_sin_mensaje_ni_traza(
    spans: InMemorySpanExporter, current: bool, captura: bool
) -> None:
    """El test del proyecto origen: ni el mensaje ni la traza entran en el span."""
    privacy.set_capture_content(captura)
    with pytest.raises(RuntimeError), observe_span("generation", current=current):
        raise RuntimeError(f"CONFIDENTIAL_PROMPT_SENTINEL {PREGUNTA}")
    [span] = spans.get_finished_spans()
    assert span.attributes["error.type"] == "RuntimeError"
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == "RuntimeError"
    assert not span.events
    assert "CONFIDENTIAL_PROMPT_SENTINEL" not in span.to_json()


def test_el_error_type_de_normarag_y_el_de_fastapi_casan(spans: InMemorySpanExporter) -> None:
    """El mismo formato en los dos: el nombre a secas en las excepciones de Python
    y con su módulo en el resto (``json.decoder.JSONDecodeError``)."""
    from fastapi.telemetry._api import _exception_type

    fallo = json.JSONDecodeError("CENTINELA", "", 0)
    with pytest.raises(json.JSONDecodeError), observe_span("generation"):
        raise fallo
    [span] = spans.get_finished_spans()
    assert span.attributes["error.type"] == _exception_type(fallo)
    assert span.attributes["error.type"] == "json.decoder.JSONDecodeError"
    assert span.status.description == "json.decoder.JSONDecodeError"


def test_configure_tracing_avisa_si_ya_hay_un_proveedor_global(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Con opentelemetry-instrument, el proveedor global es el suyo: lo que otras
    instrumentaciones exporten por él no pasa por el filtro de privacidad."""
    from opentelemetry import trace

    ajeno = TracerProvider()
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: ajeno)
    with caplog.at_level(logging.WARNING, logger="normarag.observability"):
        propio = observability.configure_tracing(Settings(_env_file=None, tracing_enabled=True))
    assert propio is not None and propio is not ajeno
    assert observability.active_tracer_provider() is propio
    assert "Ya hay un proveedor de trazas global" in caplog.text
    assert "opentelemetry.sdk.trace.TracerProvider" in caplog.text
    propio.shutdown()
    ajeno.shutdown()


def test_un_str_sin_marcar_sale_como_contenido(spans_sin_filtro: InMemorySpanExporter) -> None:
    """Fallar del lado seguro: quien pase un texto sin Content no lo filtra (la
    primera barrera, sin la segunda)."""
    with observe_span("search", query=PREGUNTA, top_k=3) as span:
        span.set(
            respuesta=TEXTO_RESPUESTA,
            lista=["no", "sale"],
            objeto=object(),
            crudo=CONSULTA.encode(),  # unos bytes también son "números"
            numeros=(1, 2.5),
            mixto=Content([CONSULTA, None, 7]),
        )
    [exportado] = spans_sin_filtro.get_finished_spans()
    assert exportado.attributes["normarag.query.length"] == len(PREGUNTA)
    assert exportado.attributes["normarag.respuesta.length"] == len(TEXTO_RESPUESTA)
    assert exportado.attributes["normarag.numeros"] == (1, 2.5)
    assert exportado.attributes["normarag.mixto.lengths"] == (len(CONSULTA), 4, 1)
    for descartado in ("lista", "objeto", "crudo"):
        assert f"normarag.{descartado}" not in exportado.attributes
    for prohibido in PROHIBIDO:
        assert prohibido not in exportado.to_json()


def test_la_segunda_barrera_solo_deja_los_atributos_propios_que_emite_el_codigo(
    spans: InMemorySpanExporter,
) -> None:
    """De lo que lleva ``normarag.``, solo la lista explícita y con el tipo esperado:
    cualquier instrumentación puede poner un atributo con ese prefijo."""
    proveedor = observability.active_tracer_provider()
    assert proveedor is not None
    tracer = proveedor.get_tracer("otra.instrumentacion")
    with tracer.start_as_current_span("cliente") as span:
        span.set_attributes(
            {
                "normarag.campo": PREGUNTA,  # clave que el código no emite
                "normarag.respuesta.length": 7,  # tampoco (aunque sea un número)
                "normarag.query.hash": CONSULTA,  # no es una huella
                "normarag.query.length": "42",  # no es un entero
                "normarag.doc_ids": [privacy.safe_id(DOC_LOCAL), "nomina_ana_garcia.pdf"],
                "normarag.filters": "fuente,fecha_desde",
                "normarag.parent_ids": [privacy.safe_id(DOC_LOCAL) + "#art-56", "BOE-A-2015-10565"],
                "normarag.top_k": 5,
            }
        )
        span.add_event("normarag.ask", {"normarag.n_citations": 1, "normarag.campo": PREGUNTA})
        span.add_event("normarag.evento_ajeno", {"normarag.n_citations": 1})
    [limpio] = spans.get_finished_spans()
    assert dict(limpio.attributes) == {
        "normarag.filters": "fuente,fecha_desde",
        "normarag.parent_ids": (privacy.safe_id(DOC_LOCAL) + "#art-56", "BOE-A-2015-10565"),
        "normarag.top_k": 5,
    }
    assert [e.name for e in limpio.events] == ["normarag.ask"]
    assert dict(limpio.events[0].attributes) == {"normarag.n_citations": 1}
    assert CONSULTA not in limpio.to_json() and "nomina" not in limpio.to_json()


def test_la_lista_de_atributos_propios_cubre_todo_lo_que_emite_el_codigo(
    spans_sin_filtro: InMemorySpanExporter,
) -> None:
    """Sin la segunda barrera, todo lo ``normarag.*`` de las consultas (con las
    etapas del retriever y los eventos) está en la lista y pasa su comprobación:
    un atributo nuevo que no se añada a la lista se perdería en silencio."""
    from normarag.tracing import OWN_ATTRIBUTES, OWN_EVENTS

    _consultar_todo(_cliente(captura=False))
    with observe_span("retrieval", query=Content(PREGUNTA)):
        _retriever_con_etapas().search(PREGUNTA, expand_parents=True)
    with observe_span("retrieval"):
        for kind, payload in (
            ("ask_no_evidence", {"n_results": 0}),
            ("ask_cache_hit", {}),
            ("ask_empty_generation", {}),
            ("admin_ingest", {"source": observability.Label("arxiv"), "enqueue": True}),
        ):
            observability.trace_event(kind, payload)
    claves: dict[str, object] = {}
    eventos: set[str] = set()
    for span in spans_sin_filtro.get_finished_spans():
        for fuente in (span.attributes, *(e.attributes for e in span.events)):
            claves.update({k: v for k, v in fuente.items() if k.startswith("normarag.")})
        eventos.update(e.name for e in span.events)
    assert len(claves) >= 25, sorted(claves)
    fuera = sorted(k for k in claves if k not in OWN_ATTRIBUTES)
    assert not fuera, f"atributos que la segunda barrera descartaría: {fuera}"
    invalidos = sorted(k for k, v in claves.items() if not OWN_ATTRIBUTES[k](v))
    assert not invalidos, f"valores que no pasan su comprobación: {invalidos}"
    assert eventos and eventos <= OWN_EVENTS, eventos - OWN_EVENTS


@pytest.mark.parametrize("captura", [False, True])
def test_el_filtro_limpia_los_spans_de_otras_instrumentaciones(captura: bool) -> None:
    """La segunda barrera: lo que añada otra instrumentación (o un span abierto
    con los valores por defecto del SDK, que sí registran la excepción)."""
    privacy.set_capture_content(captura)
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(PrivacySpanExporter(exporter)))
    tracer = provider.get_tracer("otra.instrumentacion")
    # Contexto con tracestate (lo puede escribir el cliente) y un enlace a otra traza.
    remoto = SpanContext(
        trace_id=0x0AF7651916CD43DD8448EB211C80319C,
        span_id=0xB7AD6B7169203331,
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
        trace_state=TraceState([("dni", PII["[DNI]"].lower())]),
    )
    padre = set_span_in_context(NonRecordingSpan(remoto))
    enlace = Link(remoto, {"url.path": f"/x/{CONSULTA}", "http.route": "/x"})
    with (
        pytest.raises(RuntimeError),
        tracer.start_as_current_span("POST /ask", context=padre, links=[enlace]) as span,
    ):
        span.set_attributes(
            {
                "url.query": f"q={CONSULTA}",
                "url.full": f"http://api/ask?q={CONSULTA}",
                "url.path": f"/consulta/{CONSULTA}",
                "server.address": f"{CONSULTA.lower()}.example.com",
                "http.request.method_original": CONSULTA,
                "client.address": "203.0.113.7",
                "user_agent.original": "Mozilla/5.0",
                "http.request.header.authorization": "Bearer secreto",
                "gen_ai.prompt.0.content": PREGUNTA,
                "input.value": PREGUNTA,
                "output.value": TEXTO_RESPUESTA,
                "traceloop.entity.input": PREGUNTA,
                "langfuse.observation.input": PREGUNTA,
                "baggage.user.email": PII["[EMAIL]"],
                "normarag.query.text": PREGUNTA,
                "http.route": "/ask",
                "http.request.method": "POST",
                "http.response.status_code": 500,
                "error.type": "RuntimeError",
            }
        )
        span.add_event("gen_ai.content.prompt", {"gen_ai.prompt": PREGUNTA})
        span.add_event("normarag.ask", {"normarag.n_citations": 1, "input.value": PREGUNTA})
        raise RuntimeError(f"{CONSULTA} {PII['[DNI]']}")
    [limpio] = exporter.get_finished_spans()
    attrs = dict(limpio.attributes)
    texto_capturado = attrs.pop("normarag.query.text", None)
    assert attrs == {
        "http.route": "/ask",
        "http.request.method": "POST",
        "http.response.status_code": 500,
        "error.type": "RuntimeError",
    }, "lista blanca: el resto no sale nunca"
    assert len(limpio.context.trace_state) == 0 and len(limpio.parent.trace_state) == 0
    [enlace_limpio] = limpio.links
    assert len(enlace_limpio.context.trace_state) == 0
    assert dict(enlace_limpio.attributes) == {"http.route": "/x"}
    assert [e.name for e in limpio.events] == ["normarag.ask", "exception"], "sin eventos GenAI"
    assert dict(limpio.events[0].attributes) == {"normarag.n_citations": 1}
    evento = limpio.events[1]
    assert evento.attributes["exception.type"] == "RuntimeError"
    if captura:
        assert texto_capturado is not None and PII["[DNI]"] not in texto_capturado
        assert "[DNI]" in evento.attributes["exception.message"]
        assert limpio.status.description == f"RuntimeError: {CONSULTA} [DNI]"
    else:
        assert texto_capturado is None
        assert "exception.message" not in evento.attributes
        assert "exception.stacktrace" not in evento.attributes
        assert limpio.status.description == "RuntimeError"
        assert CONSULTA not in limpio.to_json()
    provider.shutdown()


def test_un_fallo_del_llm_en_streaming_no_lleva_el_prompt_al_log(
    spans: InMemorySpanExporter, logs: InMemoryLogExporter
) -> None:
    """El mensaje de un error del proveedor puede repetir el prompt."""
    fallo = RuntimeError(f"proveedor caído; prompt: {PREGUNTA} || {TEXTO_FRAGMENTO}")
    with _cliente(captura=False, generador=FakeGenerator(fallo)) as client:
        stream = client.post("/ask/stream", json={"question": PREGUNTA})
    assert '"event": "error"' in stream.text
    assert "Fallo durante el streaming de la respuesta" in logs.text()
    assert "RuntimeError: <mensaje omitido>" in logs.text(), "la traza se conserva, sin mensaje"
    assert "in stream_answer" in logs.text(), "con sus marcos"
    for prohibido in PROHIBIDO:
        assert prohibido not in logs.text()
        assert prohibido not in _exportado(spans)
    assert _span(spans, "normarag.generation").attributes["error.type"] == "RuntimeError"


def _eco_repr(prompt: str) -> RuntimeError:
    """Como ``openai.APIStatusError``: ``f"Error code: {status} - {body}"`` con el
    cuerpo como dict, así que el prompt sale con ``repr`` (``\\n``, ``\\'``...)."""
    return RuntimeError(f"Error code: 400 - {({'error': {'message': 'x', 'prompt': prompt}})}")


def _eco_json(prompt: str) -> RuntimeError:
    """El cuerpo del error en JSON (``ensure_ascii``), como lo repiten otros SDK."""
    return RuntimeError("400 Bad Request: " + json.dumps({"messages": [{"content": prompt}]}))


#: Texto de varias líneas, con comillas y tildes: escapado no casa con el literal.
PREGUNTA_MULTILINEA = f"{CONSULTA}: me han despedido.\n¿Qué indemnización me corresponde? O'Neil"
FRAGMENTO_MULTILINEA = f"{FRAGMENTO} Nómina \"de enero\".\nSalario base: 2.100 euros."


@pytest.mark.parametrize("eco", [_eco_repr, _eco_json])
def test_un_error_que_repite_el_prompt_escapado_no_llega_al_log_del_streaming(
    eco, logs: InMemoryLogExporter
) -> None:
    class Generador(FakeGenerator):
        async def stream_answer(self, question, chunks) -> AsyncIterator[str]:
            yield "Según"
            contexto = chunks[0].payload["texto"]
            raise eco(f"Contexto:\n{contexto}\n\nPregunta: {question}")

    class Recuperador:
        def search(self, query, *, top_k=None, filters=None, expand_parents=False):
            chunk = _chunk()
            chunk.payload["texto"] = FRAGMENTO_MULTILINEA
            return [chunk], True

    settings = Settings(
        _env_file=None,
        min_score_threshold=0.0,
        answer_cache_enabled=False,
        rate_limit_enabled=False,
    )
    app = create_app(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever] = lambda: Recuperador()
    app.dependency_overrides[get_generator] = lambda: Generador()
    with TestClient(app) as client:
        stream = client.post("/ask/stream", json={"question": PREGUNTA_MULTILINEA})
    assert '"event": "error"' in stream.text
    assert "RuntimeError: <mensaje omitido>" in logs.text()
    for prohibido in (CONSULTA, FRAGMENTO, "Neil", "de enero"):
        assert prohibido not in logs.text(), f"{prohibido!r} en el log"


@pytest.mark.parametrize("eco", [_eco_repr, _eco_json])
def test_un_error_que_repite_el_prompt_escapado_no_llega_al_log_de_la_reformulacion(
    eco, logs: InMemoryLogExporter
) -> None:
    from normarag.retrieval.expansion_query import generate_variants

    def complete(messages: list[dict[str, str]]) -> str:
        raise eco(messages[-1]["content"])

    variantes = generate_variants(
        PREGUNTA_MULTILINEA, Settings(_env_file=None, multi_query_variants=3), complete
    )
    assert variantes == [PREGUNTA_MULTILINEA], "degrada a la consulta original"
    assert "No se pudieron generar reformulaciones" in logs.text()
    assert "RuntimeError: <mensaje omitido>" in logs.text()
    for prohibido in (CONSULTA, "Neil"):
        assert prohibido not in logs.text(), f"{prohibido!r} en el log"


@contextmanager
def _uvicorn(app) -> Iterator[str]:
    """La aplicación servida por un uvicorn de verdad, en un hilo: lo que registra
    el servidor (``uvicorn.error``, ``uvicorn.access``) no lo ve un TestClient."""
    import socket
    import threading
    import time

    import uvicorn

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    # Sin log_config: uvicorn no toca la configuración de logging del proceso y
    # sus loggers propagan al raíz, donde escucha el fixture ``logs``.
    config = uvicorn.Config(app, log_config=None, http="h11", ws="none", lifespan="on")
    server = uvicorn.Server(config)
    hilo = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    hilo.start()
    limite = time.monotonic() + 20
    while not server.started:
        assert hilo.is_alive() and time.monotonic() < limite, "uvicorn no arrancó"
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        hilo.join(20)
        sock.close()


def test_un_fallo_no_controlado_no_llega_al_log_de_uvicorn(
    spans: InMemorySpanExporter, logs: InMemoryLogExporter
) -> None:
    """uvicorn escribía la traza original (mensaje incluido) de una excepción que
    saliera de la aplicación: un fallo del proveedor LLM en ``/ask`` (que repite el
    prompt) o cualquier otro, como Qdrant caído en ``/search``. Y el access log,
    la ruta con su query."""
    import httpx

    class RecuperadorQueFalla:
        def search(self, query, *, top_k=None, filters=None, expand_parents=False):
            raise RuntimeError(f"Qdrant no responde; filtro: {query}")

    fallo = RuntimeError(f"proveedor caído; prompt: {PREGUNTA} || {TEXTO_FRAGMENTO}")
    cliente = _cliente(captura=False, generador=FakeGenerator(fallo))
    with _uvicorn(cliente.app) as url:
        # Una conexión por petición: el servidor cierra la de una petición que falla.
        ask = httpx.post(f"{url}/ask", json={"question": PREGUNTA}, timeout=30)
        cliente.app.dependency_overrides[get_retriever] = lambda: RecuperadorQueFalla()
        search = httpx.post(f"{url}/search", json={"query": PREGUNTA}, timeout=30)
        httpx.get(f"{url}/health?q={CONSULTA}", timeout=30)

    texto = logs.text()
    assert "Exception in ASGI application" not in texto, "nada sale de la aplicación"
    assert (ask.status_code, search.status_code) == (500, 500)
    assert ask.json() == {"detail": "No se pudo generar la respuesta; reintenta la consulta."}
    assert search.text == "Internal Server Error", "la misma respuesta que la de Starlette"
    assert "Fallo al generar la respuesta" in texto
    assert "Excepción no controlada en POST /search" in texto
    assert texto.count("RuntimeError: <mensaje omitido>") == 2, "las dos trazas, saneadas"
    assert re.search(r'"GET /health HTTP/1\.1" 200', texto), "el access log, sin la query"
    for prohibido in PROHIBIDO:
        assert prohibido not in texto, f"{prohibido!r} en los logs"
        assert prohibido not in _exportado(spans), f"{prohibido!r} en los spans"
    assert _span(spans, "normarag.generation").attributes["error.type"] == "RuntimeError"
    assert _span(spans, "POST /ask").status.status_code is StatusCode.ERROR
    assert _span(spans, "normarag.search").attributes["error.type"] == "RuntimeError"


def test_la_telemetria_nativa_de_fastapi_queda_bajo_control() -> None:
    """Sin auto_configure ni logs: FastAPI no puede montar exportadores propios
    (que se saltarían el filtro) ni exportar excepciones con su mensaje."""
    apagada = app_module._telemetry_config(None)
    assert apagada["tracing"] is False
    proveedor = TracerProvider()
    for config in (apagada, app_module._telemetry_config(proveedor)):
        assert config["auto_configure"] is False
        assert config["logs"] is False
        assert config["metrics"] is False
        assert config["exclude"] is not None
        assert config["exclude"]({"type": "http", "path": "/health"})
        assert not config["exclude"]({"type": "http", "path": "/ask"})
    assert app_module._telemetry_config(proveedor)["tracer_provider"] is proveedor


def test_la_telemetria_nativa_de_fastapi_no_saca_la_ruta_la_query_ni_el_host(
    spans: InMemorySpanExporter,
) -> None:
    """``url.path`` (una ruta inexistente la escribe el cliente), ``url.query``,
    ``server.address`` (la cabecera Host) y el método tal como llegó: la lista
    blanca solo deja la plantilla de la ruta, el método normalizado y el estado."""
    with _cliente(captura=False) as client:
        client.get(f"/consulta/{CONSULTA} {PII['[DNI]']}?q={CONSULTA}")
        client.request("PROPFIND", f"/search?q={CONSULTA}")
        client.post(
            f"/search?q={CONSULTA}",
            json={"query": PREGUNTA},
            headers={"host": f"{CONSULTA.lower()}.example.com"},
        )
    exportado = _exportado(spans)
    for prohibido in (CONSULTA, CONSULTA.lower(), PII["[DNI]"]):
        assert prohibido not in exportado
    claves = {clave for span in spans.get_finished_spans() for clave in span.attributes}
    for clave in ("url.path", "url.query", "server.address", "http.request.method_original"):
        assert clave not in claves
    assert _span(spans, "POST /search").attributes["http.route"] == "/search"


@pytest.mark.parametrize("muestreo", ["01", "00"])
def test_la_api_ignora_el_contexto_de_traza_del_cliente(
    spans: InMemorySpanExporter, muestreo: str
) -> None:
    """Con ``traceparent`` el cliente elegía el trace_id y, con ``-00``, suprimía
    todos los spans de la petición; ``tracestate`` y ``baggage`` viajaban con ellos."""
    trace_id = "0af7651916cd43dd8448eb211c80319c"
    with _cliente(captura=False) as client:
        respuesta = client.post(
            "/search",
            json={"query": "plazo para recurrir"},
            headers={
                "traceparent": f"00-{trace_id}-b7ad6b7169203331-{muestreo}",
                "tracestate": f"dni={PII['[DNI]'].lower()}",
                "baggage": f"user.email={PII['[EMAIL]']}",
            },
        )
    assert respuesta.status_code == 200
    servidor = _span(spans, "POST /search")
    assert servidor.parent is None, "una traza raíz, no hija del cliente"
    assert format(servidor.context.trace_id, "032x") != trace_id
    assert _span(spans, "normarag.search").context.trace_id == servidor.context.trace_id
    assert all(len(s.context.trace_state) == 0 for s in spans.get_finished_spans())
    exportado = _exportado(spans)
    assert PII["[DNI]"].lower() not in exportado and PII["[EMAIL]"] not in exportado


def test_el_resource_respeta_las_variables_otel_del_entorno(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OTEL_SERVICE_NAME", raising=False)
    monkeypatch.setenv(
        "OTEL_RESOURCE_ATTRIBUTES", "service.namespace=juridico,deployment.environment=pre"
    )
    provider = build_tracer_provider(
        service_name="normarag-api", exporter=InMemorySpanExporter(), batch=False
    )
    attrs = provider.resource.attributes
    assert attrs["service.namespace"] == "juridico", "el entorno manda"
    assert attrs["deployment.environment"] == "pre"
    assert attrs["service.name"] == "normarag-api", "lo demás, por defecto"
    assert attrs["service.version"] == normarag.__version__
    provider.shutdown()

    monkeypatch.setenv("OTEL_SERVICE_NAME", "normarag-vps")
    monkeypatch.delenv("OTEL_RESOURCE_ATTRIBUTES")
    provider = build_tracer_provider(
        service_name="normarag-api", exporter=InMemorySpanExporter(), batch=False
    )
    assert provider.resource.attributes["service.name"] == "normarag-vps"
    assert provider.resource.attributes["service.namespace"] == "normarag"
    provider.shutdown()


def test_sin_el_grupo_otel_las_trazas_quedan_apagadas_con_un_aviso(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "normarag.tracing", None)
    settings = Settings(_env_file=None, tracing_enabled=True)
    with caplog.at_level(logging.WARNING, logger="normarag.observability"):
        assert observability.configure_tracing(settings) is None
    assert "instala el grupo 'otel'" in caplog.text
    assert observability.active_tracer_provider() is None


def test_otel_sdk_disabled_manda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    assert observability.configure_tracing(Settings(_env_file=None, tracing_enabled=True)) is None


# --- Ingesta local -----------------------------------------------------------
RUTA = "CENTINELA_RUTA"
DOCUMENTO = "CENTINELA_DOCUMENTO"
NOMBRES = {
    "valido": f"Nomina Ana Garcia {PII['[DNI]']}.pdf",
    "corrupto": f"Despido {PII['[EMAIL]']}.pdf",
    "ilegible": f"Contrato {PII['[TELEFONO]']}.pdf",
}


def _buzon(tmp_path: Path, pdf_builder) -> Path:
    raiz = tmp_path / f"Expedientes {RUTA}"
    raiz.mkdir()
    lineas = [
        "Artículo 1.- Objeto",
        f"{DOCUMENTO}: nómina de Ana García, DNI {PII['[DNI]']}, IBAN {PII['[IBAN]']}.",
        "Artículo 2.- Salario",
        "El salario base mensual es el que figura en la tabla del anexo.",
    ]
    (raiz / NOMBRES["valido"]).write_bytes(pdf_builder([lineas]))
    (raiz / NOMBRES["corrupto"]).write_bytes(b"%PDF-1.4 esto no es un PDF")
    (raiz / NOMBRES["ilegible"]).write_bytes(pdf_builder([lineas]))
    fuera = tmp_path / f"fuera {RUTA}.pdf"
    fuera.write_bytes(pdf_builder([lineas]))
    (raiz / f"enlace {RUTA}.pdf").symlink_to(fuera)
    return raiz


def _ingerir(tmp_path: Path, raiz: Path, monkeypatch: pytest.MonkeyPatch, *, captura: bool):
    settings = Settings(
        _env_file=None,
        postgres_dsn=f"sqlite:///{tmp_path / 'registro.db'}",
        data_dir=tmp_path / "data",
        telemetry_capture_content=captura,
    )
    observability.configure_privacy(settings)
    leer = pipeline.read_local_file

    def read_local_file(path: Path, *, max_bytes: int) -> bytes:
        # Un fichero del buzón sin permisos: el OSError lleva la ruta completa.
        if path.name == NOMBRES["ilegible"]:
            raise PermissionError(13, "Permission denied", str(path))
        return leer(path, max_bytes=max_bytes)

    monkeypatch.setattr(pipeline, "read_local_file", read_local_file)
    return pipeline.ingest_local_files([raiz], settings, skip_index=True)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="requiere enlaces simbólicos")
def test_ingesta_local_sin_rutas_nombres_ni_contenido_en_los_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_builder, logs: InMemoryLogExporter
) -> None:
    pytest.importorskip("pypdfium2")
    raiz = _buzon(tmp_path, pdf_builder)

    informe = _ingerir(tmp_path, raiz, monkeypatch, captura=False)

    assert (informe.processed, informe.errors) == (1, 2), "válido; corrupto y sin permisos"
    texto = logs.text()
    prohibidos = [RUTA, DOCUMENTO, "Nomina", "Despido", "Contrato", str(tmp_path), SLUG]
    for prohibido in [*prohibidos, *PII.values()]:
        assert prohibido not in texto, f"{prohibido!r} en los logs"
    # Cada fichero aparece como su id corto, que lo localiza en el registro.
    ids = set(re.findall(r"local:[0-9a-f]{12}\b", texto))
    assert len(ids) == 3
    assert "rechazado: PDF ilegible" in texto
    assert "Error procesando local:" in texto and "PermissionError" in texto
    assert "fuera de ruta:" in texto, "el enlace que sale del buzón se avisa sin rutas"
    # El informe que imprime el CLI es la salida del comando, no un log: lleva
    # los ids completos, que es lo que el operador necesita para actuar.
    assert any(i.startswith("local:despido-") for i in informe.error_ids)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="requiere enlaces simbólicos")
def test_ingesta_local_con_captura_rutas_redactadas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pdf_builder, logs: InMemoryLogExporter
) -> None:
    pytest.importorskip("pypdfium2")
    raiz = _buzon(tmp_path, pdf_builder)

    _ingerir(tmp_path, raiz, monkeypatch, captura=True)

    texto = logs.text()
    assert RUTA in texto and "Nomina Ana Garcia [DNI].pdf" in texto
    # El patrón de email se lleva también la extensión ("example.com.pdf").
    assert "Despido [EMAIL]" in texto and "Contrato [TELEFONO].pdf" in texto
    for dato in PII.values():
        assert dato not in texto


def _ingesta_local(tmp_path: Path, raiz: Path) -> pipeline.IngestReport:
    settings = Settings(
        _env_file=None,
        postgres_dsn=f"sqlite:///{tmp_path / 'registro.db'}",
        data_dir=tmp_path / "data",
    )
    observability.configure_privacy(settings)
    return pipeline.ingest_local_files([raiz], settings, skip_index=True)


def test_un_fallo_al_guardar_el_crudo_no_saca_su_nombre(
    tmp_path: Path, logs: InMemoryLogExporter
) -> None:
    """El crudo se guarda en ``raw/local/<raw_id>.pdf`` y ``raw_id`` es el slug del
    nombre: un OSError del almacén (o un error del S3 con la clave) lo llevaba."""
    pytest.importorskip("pypdfium2")
    raiz = tmp_path / "buzon"
    raiz.mkdir()
    nombre = "Nomina CENTINELA_CRUDO.pdf"
    (raiz / nombre).write_bytes(b"%PDF-1.4 cualquier cosa")
    raw_id = local_doc_id(nombre).removeprefix("local:")
    # El destino del crudo es un directorio: falla igual con cualquier usuario (root incluido).
    (tmp_path / "data" / "raw" / "local" / f"{raw_id}.pdf").mkdir(parents=True)

    informe = _ingesta_local(tmp_path, raiz)

    assert informe.errors == 1
    texto = logs.text()
    assert "Error procesando local:" in texto and "IsADirectoryError: [Errno 21]" in texto
    assert "centinela" not in texto.lower() and raw_id not in texto


@pytest.mark.parametrize(
    "nombre",
    [
        pytest.param("Nomina \"CENTINELA_A\" O'CENTINELA_B.pdf", id="comillas"),
        pytest.param(os.fsdecode(b"N\xf3mina CENTINELA_LATIN1 P\xe9rez.pdf"), id="no-utf8"),
    ],
)
def test_un_fichero_ilegible_con_un_nombre_que_repr_escapa_no_sale_en_el_log(
    nombre: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, logs: InMemoryLogExporter
) -> None:
    """``OSError.__str__`` escribe ``repr(filename)``: con comillas o bytes que no
    son UTF-8, la ruta sale escapada y no casa con el texto que se retira."""
    pytest.importorskip("pypdfium2")
    raiz = tmp_path / "Expedientes CENTINELA_DIR"
    raiz.mkdir()
    try:
        (raiz / nombre).write_bytes(b"%PDF-1.4")
    except (OSError, UnicodeEncodeError):
        pytest.skip("el sistema de ficheros no admite ese nombre")

    def read_local_file(path: Path, *, max_bytes: int) -> bytes:
        # Sin permisos de lectura (con chmod no valdría para root).
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(pipeline, "read_local_file", read_local_file)
    informe = _ingesta_local(tmp_path, raiz)

    assert informe.errors == 1
    texto = logs.text()
    assert "PermissionError: [Errno 13] Permission denied" in texto
    assert "centinela" not in texto.lower(), "ni el nombre ni la carpeta, escapados o no"
    assert str(tmp_path) not in texto


# --- Worker de RQ e ingesta de arXiv -----------------------------------------
class RegistrosDelWorker(logging.Handler):
    """Cada registro entero, con los atributos de ``extra``: lo que vería un
    formateador JSON o un handler que exporte los atributos del registro."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.setFormatter(logging.Formatter("%(levelname)s %(name)s :: %(message)s"))
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def text(self) -> str:
        return "\n".join(self.format(record) for record in self.records)

    def attributes(self) -> str:
        return json.dumps([{k: repr(v) for k, v in vars(r).items()} for r in self.records])


@pytest.fixture()
def log_del_worker() -> Iterator[RegistrosDelWorker]:
    """La configuración de logs de ``worker.main`` (raíz en INFO) en un proceso
    nuevo: httpx y RQ como vienen de fábrica, sin la política de normarag."""
    import httpcore  # noqa: F401 - registra su logger

    tocados = (*observability._QUIET_LOGGERS, *observability._RQ_LOGGERS)
    antes = {n: (logging.getLogger(n).level, list(logging.getLogger(n).filters)) for n in tocados}
    for nombre in tocados:
        logging.getLogger(nombre).setLevel(logging.NOTSET)
        logging.getLogger(nombre).filters.clear()
    handler = RegistrosDelWorker()
    root = logging.getLogger()
    nivel = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    yield handler
    root.removeHandler(handler)
    root.setLevel(nivel)
    for nombre, (level, filtros) in antes.items():
        logging.getLogger(nombre).setLevel(level)
        logging.getLogger(nombre).filters[:] = filtros


def test_configure_privacy_fija_la_politica_de_logs_de_terceros(
    log_del_worker: RegistrosDelWorker,
) -> None:
    """httpx, httpcore y LiteLLM (que en DEBUG escribe el prompt) nunca por debajo
    de WARNING; los filtros de RQ y del access log de uvicorn, una sola vez."""
    for _ in range(2):
        observability.configure_privacy(Settings(_env_file=None))
    for nombre in observability._QUIET_LOGGERS:
        assert logging.getLogger(nombre).level == logging.WARNING, nombre
        filtros = logging.getLogger(nombre).filters
        assert [type(f) for f in filtros].count(observability.ThirdPartyLogFilter) == 1, nombre
    # También sin configure_logging (quien configura el raíz por su cuenta).
    assert [type(f) for f in log_del_worker.filters] == [observability.ThirdPartyLogFilter]
    for nombre in observability._RQ_LOGGERS:
        filtros = logging.getLogger(nombre).filters
        assert [type(f) for f in filtros].count(observability.RqJobArgumentsFilter) == 1
    acceso = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("203.0.113.7:5000", "GET", f"/health?q={CONSULTA}", "1.1", 200),
        None,
    )
    assert logging.getLogger("uvicorn.access").filter(acceso)
    assert acceso.getMessage() == '203.0.113.7:5000 - "GET /health HTTP/1.1" 200'


def test_la_consulta_de_arxiv_no_sale_en_los_logs_del_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log_del_worker: RegistrosDelWorker
) -> None:
    """httpx registraba en INFO cada petición con su URL (y la consulta iba en la
    query); un 4xx salía del job como HTTPStatusError, con la URL en el mensaje, y
    RQ lo escribía con los argumentos del job en ``extra`` y lo guardaba en Redis."""
    import httpx
    import respx
    from rq.worker import Worker

    from normarag.ingestion import worker

    monkeypatch.setenv("NORMARAG_POSTGRES_DSN", f"sqlite:///{tmp_path / 'registro.db'}")
    monkeypatch.setenv("NORMARAG_DATA_DIR", str(tmp_path / "data"))
    settings = Settings(_env_file=None)
    observability.configure_privacy(settings)  # como worker.main
    consulta = f"{CONSULTA} despido DNI {PII['[DNI]']}"
    argumentos = ("arxiv", None, consulta, None, 25, True)
    feed = b'<feed xmlns="http://www.w3.org/2005/Atom"></feed>'

    with respx.mock:
        respx.post(settings.arxiv_base_url).mock(return_value=httpx.Response(200, content=feed))
        assert worker.ingest_job(*argumentos)["processed"] == 0
    with respx.mock:
        respx.post(settings.arxiv_base_url).mock(return_value=httpx.Response(400, text="mal"))
        with pytest.raises(worker.IngestJobError) as fallo:
            worker.ingest_job(*argumentos)

    # Lo que hace RQ con un job que revienta (rq/worker/base.py, handle_exception),
    # con el logger que usa RQ de verdad: el del módulo de handle_exception (el
    # que el worker asigna a self.log), no uno escrito a mano que podría no ser
    # el suyo.
    job = SimpleNamespace(
        id="job-1",
        origin=worker.QUEUE_NAME,
        func_name="normarag.ingestion.worker.ingest_job",
        args=argumentos,
        kwargs={},
    )
    log_de_rq = sys.modules[Worker.handle_exception.__module__].logger
    assert isinstance(log_de_rq, logging.Logger)
    assert log_de_rq.name in observability._RQ_LOGGERS, "la política filtra el logger de RQ"
    rq_worker = SimpleNamespace(name="w1", log=log_de_rq, _exc_handlers=[])
    exc_info = (type(fallo.value), fallo.value, fallo.value.__traceback__)
    Worker.handle_exception(rq_worker, job, *exc_info)  # type: ignore[arg-type]
    guardado = "".join(traceback.format_exception(*exc_info))  # lo que RQ guarda en Redis

    texto = log_del_worker.text()
    assert "exception raised while executing" in texto, "RQ registró el fallo"
    assert "IngestJobError: normarag.ingestion.arxiv.ArxivError" in texto
    assert "ArxivError: arXiv respondió 400" in texto, "la traza saneada de normarag"
    assert not [r for r in log_del_worker.records if r.name.startswith(("httpx", "httpcore"))]
    for prohibido in (CONSULTA, PII["[DNI]"]):
        assert prohibido not in texto, f"{prohibido!r} en el log"
        assert prohibido not in log_del_worker.attributes(), f"{prohibido!r} en el extra"
        assert prohibido not in guardado, f"{prohibido!r} en lo que RQ guarda"


def test_configure_tracing_exporta_por_el_filtro_y_cierra_al_apagar() -> None:
    """Como test_configure_telemetry.py del origen: en un intérprete nuevo, porque
    fija el proveedor global de OpenTelemetry, que no se puede deshacer."""
    script = textwrap.dedent(
        """
        from opentelemetry import trace
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        import opentelemetry.exporter.otlp.proto.http.trace_exporter as otlp

        spans = InMemorySpanExporter()
        otlp.OTLPSpanExporter = lambda **_: spans  # sin red: el colector no existe

        from fastapi.testclient import TestClient
        from normarag import observability
        from normarag.api import app as app_module
        from normarag.api.deps import get_retriever
        from normarag.retrieval.hybrid import RetrievedChunk

        class Retriever:
            def search(self, query, *, top_k=None, filters=None, expand_parents=False):
                return [RetrievedChunk(id="p1", score=0.5, payload={"texto": "x"})], False

        app = app_module.app  # creada al importar, con NORMARAG_TRACING_ENABLED=true
        provider = observability.active_tracer_provider()
        assert provider is not None, "configure_tracing no creó el proveedor"
        assert trace.get_tracer_provider() is provider, "no quedó como global"
        app.dependency_overrides[get_retriever] = lambda: Retriever()
        with TestClient(app) as client:
            assert client.post("/search", json={"query": "CONSULTA_SECRETA"}).status_code == 200
            assert client.get("/health").status_code == 200
        # Salir del TestClient ejecuta el apagado: el lote pendiente se exporta.
        nombres = [s.name for s in spans.get_finished_spans()]
        assert "POST /search" in nombres and "normarag.search" in nombres, nombres
        assert not any("health" in n for n in nombres), nombres
        assert all("CONSULTA_SECRETA" not in s.to_json() for s in spans.get_finished_spans())
        print("OK")
        """
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NORMARAG_", "OTEL_"))}
    env.update(
        NORMARAG_TRACING_ENABLED="true",
        NORMARAG_ANSWER_CACHE_ENABLED="false",
        NORMARAG_RATE_LIMIT_ENABLED="false",
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().endswith("OK")


def _retriever_con_etapas():
    """El retriever híbrido de verdad, con Qdrant, embebedor y reranker dobles."""
    from normarag.retrieval.hybrid import HybridRetriever

    payloads = [
        {"texto": f"{FRAGMENTO} apartado {i}", "doc_id": DOC_LOCAL, "orden": i,
         "parent_id": f"{DOC_LOCAL}#art-56"}
        for i in range(2)
    ]

    class Embedder:
        def embed_query(self, query):
            return [0.0] * 4, SimpleNamespace(indices=[1], values=[1.0])

    ids = [f"{i}" * 8 + "-1111-5111-8111-111111111111" for i in range(len(payloads))]

    class Client:
        def query_points(self, **kwargs):
            puntos = [
                SimpleNamespace(id=pid, score=0.5 - i / 10, payload=p)
                for i, (pid, p) in enumerate(zip(ids, payloads, strict=True))
            ]
            return SimpleNamespace(points=puntos)

        def scroll(self, **kwargs):
            # Como los puntos de Qdrant: con su id, que es parte de la clave de orden.
            hermanos = zip(ids, payloads, strict=True)
            return [SimpleNamespace(id=pid, payload=p) for pid, p in hermanos], None

    class Reranker:
        def rerank(self, query, chunks, top_k):
            return list(chunks[:top_k]), True

    return HybridRetriever(
        Settings(_env_file=None, top_k=2),
        client=Client(),
        embedder=Embedder(),
        reranker=Reranker(),  # type: ignore[arg-type]
    )


def test_las_etapas_del_retriever_son_spans_hijos_sin_texto(
    spans: InMemorySpanExporter,
) -> None:
    """Candidatos (embeddings + Qdrant), reranking y expansión a artículos: dónde
    se va el tiempo de una recuperación, con recuentos y sin texto."""
    with observe_span("retrieval", query=Content(PREGUNTA)):
        chunks, reranked = _retriever_con_etapas().search(PREGUNTA, expand_parents=True)

    assert reranked and len(chunks) == 1, "dos fragmentos del mismo artículo, expandidos"
    padre = _span(spans, "normarag.retrieval")
    candidatos = _span(spans, "normarag.candidates")
    rerank = _span(spans, "normarag.rerank")
    expansion = _span(spans, "normarag.parent_expansion")
    assert candidatos.attributes["normarag.candidates"] == 2
    assert candidatos.attributes["normarag.multi_query"] is False
    assert dict(rerank.attributes) == {
        "normarag.candidates": 2,
        "normarag.reranked": True,
        "normarag.results": 2,
    }
    assert expansion.attributes["normarag.fragments"] == 2
    assert expansion.attributes["normarag.expanded"] == 1
    for hijo in (candidatos, rerank, expansion):
        assert hijo.parent is not None and hijo.parent.span_id == padre.context.span_id
    for prohibido in PROHIBIDO:
        assert prohibido not in _exportado(spans)


def test_los_eventos_del_pipeline_van_al_span_en_curso(
    spans_sin_filtro: InMemorySpanExporter,
) -> None:
    with observe_span("retrieval"):
        observability.trace_event("ask", {"n_citations": 2, "texto": PREGUNTA})
    [span] = spans_sin_filtro.get_finished_spans()
    [evento] = span.events
    assert evento.name == "normarag.ask"
    assert evento.attributes["normarag.n_citations"] == 2
    assert evento.attributes["normarag.texto.length"] == len(PREGUNTA)
    assert CONSULTA not in json.dumps(dict(evento.attributes))


def test_content_de_una_lista_de_fragmentos(spans: InMemorySpanExporter) -> None:
    privacy.set_capture_content(True)
    with observe_span("retrieval", chunks=Content([TEXTO_FRAGMENTO, "otro"])):
        pass
    [span] = spans.get_finished_spans()
    assert span.attributes["normarag.chunks.count"] == 2
    [vista, _] = span.attributes["normarag.chunks.previews"]
    assert vista.startswith(FRAGMENTO) and "[EMAIL]" in vista


# --- Bibliotecas de terceros en DEBUG (SDK de OpenAI, botocore) -------------
@contextmanager
def _servidor_local(responder) -> Iterator[str]:
    """Un servidor HTTP en 127.0.0.1 (sin red): ``responder(método, ruta, cuerpo)``
    devuelve ``(estado, tipo, cuerpo)``."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Manejador(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _responder(self) -> None:
            largo = int(self.headers.get("content-length") or 0)
            cuerpo = self.rfile.read(largo) if largo else b""
            estado, tipo, salida = responder(self.command, self.path, cuerpo)
            self.send_response(estado)
            self.send_header("content-type", tipo)
            self.send_header("content-length", str(len(salida)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(salida)

        do_GET = do_POST = do_PUT = do_HEAD = _responder

        def log_message(self, *args) -> None:
            pass

    servidor = ThreadingHTTPServer(("127.0.0.1", 0), Manejador)
    hilo = threading.Thread(target=servidor.serve_forever, daemon=True)
    hilo.start()
    try:
        yield f"http://127.0.0.1:{servidor.server_port}"
    finally:
        servidor.shutdown()
        servidor.server_close()


@pytest.fixture()
def bibliotecas_en_debug() -> Iterator[None]:
    """Deja como estaban los niveles y filtros de los loggers de terceros que el
    test pone en DEBUG (como hacen el SDK de OpenAI y LiteLLM al importarse)."""
    nombres = (*observability._QUIET_LOGGERS, "httpcore.http11", "openai._base_client")
    antes = {n: (logging.getLogger(n).level, list(logging.getLogger(n).filters)) for n in nombres}
    yield
    for nombre, (nivel, filtros) in antes.items():
        logging.getLogger(nombre).setLevel(nivel)
        logging.getLogger(nombre).filters[:] = filtros


def _en_debug_tras_importar(*nombres: str) -> None:
    """Lo que hace el SDK de OpenAI al importarse con ``OPENAI_LOG=debug`` (y
    LiteLLM con ``LITELLM_LOG``) después de que normarag haya fijado los niveles."""
    for nombre in nombres:
        logging.getLogger(nombre).setLevel(logging.DEBUG)


@contextmanager
def _testigo(*loggers: str) -> Iterator[InMemoryLogExporter]:
    """Un handler sin filtros en los loggers de la biblioteca: lo que escribiría sin
    la política de normarag (que el test no sea vacuo)."""
    testigo = InMemoryLogExporter()
    for nombre in loggers:
        logging.getLogger(nombre).addHandler(testigo)
    try:
        yield testigo
    finally:
        for nombre in loggers:
            logging.getLogger(nombre).removeHandler(testigo)


@pytest.mark.usefixtures("bibliotecas_en_debug")
def test_en_debug_el_sdk_de_openai_no_escribe_el_prompt(logs: InMemoryLogExporter) -> None:
    """``--verbose`` pone el raíz en DEBUG y el SDK de OpenAI reajusta su nivel al
    importarse (``OPENAI_LOG=debug``), después de ``configure_privacy``: escribía
    cada petición con el prompt (consulta y fragmentos)."""
    openai = pytest.importorskip("openai")
    respuesta = json.dumps(
        {
            "id": "x",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "ok"},
                 "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    ).encode()
    observability.configure_logging(logging.DEBUG)  # como run.py --verbose
    observability.configure_privacy(Settings(_env_file=None))
    _en_debug_tras_importar("openai", "httpx", "httpcore")

    with (
        _servidor_local(lambda *_: (200, "application/json", respuesta)) as url,
        _testigo("openai", "httpx", "httpcore") as testigo,
    ):
        cliente = openai.OpenAI(api_key="sk-prueba", base_url=f"{url}/v1", max_retries=0)
        completado = cliente.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": f"{TEXTO_FRAGMENTO}\n\n{PREGUNTA}"}],
        )
        cliente.close()

    assert completado.choices[0].message.content == "ok"
    # La premisa, para que el test no sea vacuo: sin la política, el SDK escribe
    # en DEBUG. Hasta openai 2.x, con el cuerpo de la petición (el prompt:
    # consulta y fragmentos); openai 3 (que litellm >= 1.108 ya instala) escribe
    # la petición sin su cuerpo. En los dos casos, nada de eso llega al log.
    assert "openai._base_client" in testigo.text(), "sin la política, el SDK escribe en DEBUG"
    if CONSULTA not in testigo.text():
        assert int(openai.__version__.split(".")[0]) >= 3, "openai 2.x escribe el prompt"
    texto = logs.text()
    for prohibido in PROHIBIDO:
        assert prohibido not in texto, f"{prohibido!r} en los logs"
    assert not [linea for linea in logs.lines if " openai" in linea or " httpx" in linea]


@pytest.mark.parametrize(
    ("backend", "prefijo"),
    [("s3", "NORMARAG_S3_"), ("minio", "NORMARAG_MINIO_")],
    ids=["nombres-nuevos", "nombres-antiguos"],
)
@pytest.mark.usefixtures("bibliotecas_en_debug")
def test_en_debug_botocore_y_urllib3_no_escriben_la_clave_del_crudo(
    tmp_path: Path,
    logs: InMemoryLogExporter,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    prefijo: str,
) -> None:
    """Con el almacén de crudos en un S3 compatible, la clave del objeto es
    ``raw/local/<slug del nombre>.pdf``: botocore y urllib3 la escriben en DEBUG.
    Igual con la configuración de antes (``NORMARAG_MINIO_*`` y backend ``minio``):
    llega al mismo cliente y la clave secreta tampoco sale en los logs."""
    pytest.importorskip("boto3")
    from normarag.ingestion.storage import build_raw_store

    raw_id = local_doc_id("Nomina CENTINELA_S3 Ana.pdf").removeprefix("local:")
    secreto = "-".join(["testigo", uuid.uuid4().hex])
    observability.configure_logging(logging.DEBUG)
    with _servidor_local(lambda *_: (200, "application/xml", b"")) as url:
        monkeypatch.setenv("NORMARAG_RAW_STORE_BACKEND", backend)
        monkeypatch.setenv(f"{prefijo}ENDPOINT", url)
        monkeypatch.setenv(f"{prefijo}ACCESS_KEY", "clave")
        monkeypatch.setenv(f"{prefijo}SECRET_KEY", secreto)
        settings = Settings(_env_file=None, data_dir=tmp_path)
        assert (settings.s3_endpoint, settings.s3_secret_key) == (url, secreto)
        observability.configure_privacy(settings)
        _en_debug_tras_importar("botocore", "boto3", "s3transfer", "urllib3")
        with _testigo("botocore", "urllib3") as testigo:
            build_raw_store(settings).save("local", raw_id, b"%PDF-1.4", suffix=".pdf")

    assert raw_id in testigo.text(), "sin la política, botocore escribe la clave en DEBUG"
    assert raw_id not in logs.text() and "centinela" not in logs.text().lower()
    assert secreto not in logs.text() and secreto not in repr(settings)
    assert not [linea for linea in logs.lines if "botocore" in linea or "urllib3" in linea]


def test_la_politica_de_terceros_va_en_los_handlers_y_deja_pasar_los_avisos(
    logs: InMemoryLogExporter,
) -> None:
    """El filtro decide por el logger y el nivel, no por el nivel que tenga el logger:
    descarta lo de las bibliotecas por debajo de WARNING (también de sus loggers
    hijos) y deja sus avisos y todo lo de normarag."""
    observability.configure_logging()
    raiz = logging.getLogger()
    assert all(
        any(isinstance(f, observability.ThirdPartyLogFilter) for f in h.filters)
        for h in raiz.handlers
    ), "en todos los handlers del raíz"
    filtro = observability.ThirdPartyLogFilter()

    def pasa(nombre: str, nivel: int) -> bool:
        return filtro.filter(logging.LogRecord(nombre, nivel, __file__, 1, "x", None, None))

    for nombre in ("openai._base_client", "botocore.endpoint", "urllib3.connectionpool",
                   "httpcore.http11", "LiteLLM", "anthropic._base_client", "s3transfer.tasks"):
        assert not pasa(nombre, logging.DEBUG) and not pasa(nombre, logging.INFO), nombre
        assert pasa(nombre, logging.WARNING), nombre
    for nombre in ("normarag.api", "openaix", "rq.worker", "uvicorn.error"):
        assert pasa(nombre, logging.DEBUG), nombre


# --- Avisos, hilos, asyncio y arranque ----------------------------------------
@contextmanager
def _sin_filtros(*nombres: str) -> Iterator[None]:
    """Los loggers sin los filtros que les hayan puesto tests anteriores: el
    test comprueba que los pone la configuración que llama, no otra."""
    antes = {n: list(logging.getLogger(n).filters) for n in nombres}
    for nombre in nombres:
        logging.getLogger(nombre).filters.clear()
    try:
        yield
    finally:
        for nombre, filtros in antes.items():
            logging.getLogger(nombre).filters[:] = filtros


def test_los_avisos_de_python_van_al_log_sin_su_mensaje(logs: InMemoryLogExporter) -> None:
    """Un aviso lo escribe quien avisa, y una biblioteca puede incluir la consulta."""
    import warnings

    with _sin_filtros("py.warnings"), warnings.catch_warnings():
        observability.configure_logging()
        warnings.simplefilter("always")
        warnings.warn(f"aviso de la biblioteca con {PREGUNTA}", UserWarning, stacklevel=1)
    texto = logs.text()
    assert re.search(r"WARNING py\.warnings :: .+test_telemetry_privacy\.py:\d+: UserWarning: "
                     r"<mensaje omitido>", texto), texto
    for prohibido in PROHIBIDO:
        assert prohibido not in texto


def test_con_captura_los_avisos_salen_redactados(logs: InMemoryLogExporter) -> None:
    import warnings

    privacy.set_capture_content(True)
    observability.configure_logging()
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn(f"aviso con {PREGUNTA}", UserWarning, stacklevel=1)
    assert CONSULTA in logs.text() and PII["[DNI]"] not in logs.text()


def test_un_hilo_que_revienta_sale_saneado(logs: InMemoryLogExporter) -> None:
    import threading

    observability.configure_logging()

    def revienta() -> None:
        raise RuntimeError(f"hilo con {PREGUNTA}")

    hilo = threading.Thread(target=revienta, name="hilo-de-prueba")
    hilo.start()
    hilo.join()
    texto = logs.text()
    assert "Excepción no controlada en el hilo hilo-de-prueba" in texto
    assert "RuntimeError: <mensaje omitido>" in texto and "in revienta" in texto
    for prohibido in PROHIBIDO:
        assert prohibido not in texto


def test_una_excepcion_que_termina_el_proceso_sale_saneada(logs: InMemoryLogExporter) -> None:
    """``sys.excepthook``: lo que Python escribiría en stderr al salir."""
    observability.configure_logging()
    try:
        raise PermissionError(13, "Permission denied", f"/buzon/{CONSULTA}.pdf")
    except PermissionError as exc:
        sys.excepthook(type(exc), exc, exc.__traceback__)
    texto = logs.text()
    assert "Excepción no controlada; el proceso termina" in texto
    assert "PermissionError: [Errno 13] Permission denied" in texto
    assert CONSULTA not in texto


def test_el_cli_que_aborta_no_saca_el_mensaje(tmp_path: Path) -> None:
    """En un proceso de verdad: una excepción que aborta la ingesta llegaba a stderr
    con su mensaje (la ruta de un OSError, por ejemplo)."""
    script = textwrap.dedent(
        """
        import sys
        from normarag.ingestion import pipeline, run

        def revienta(*args, **kwargs):
            raise OSError(5, f"fallo leyendo {sys.argv[1]}")

        pipeline.run_ingest_sync = revienta
        sys.exit(run.main(["--source", "local", "--path", sys.argv[1]]))
        """
    )
    ruta = str(tmp_path / f"{CONSULTA} Nomina Ana.pdf")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NORMARAG_", "OTEL_"))}
    env["NORMARAG_POSTGRES_DSN"] = f"sqlite:///{tmp_path / 'r.db'}"
    result = subprocess.run(
        [sys.executable, "-c", script, ruta],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 1
    assert "Excepción no controlada; el proceso termina" in result.stderr
    assert "OSError: [Errno 5]" in result.stderr
    assert CONSULTA not in result.stderr + result.stdout and "Nomina" not in result.stderr


def test_el_lifespan_sanea_los_errores_del_bucle_de_eventos(logs: InMemoryLogExporter) -> None:
    """El manejador de asyncio escribe el repr de la tarea o del futuro que falla
    sin que nadie recoja su excepción, mensaje incluido."""
    import asyncio

    cliente = _cliente(captura=False)
    instalados: list[object] = []

    async def tarea_perdida() -> dict[str, bool]:
        bucle = asyncio.get_running_loop()
        instalados.append(bucle.get_exception_handler())
        fallo = RuntimeError(f"tarea con {PREGUNTA}")
        futuro = bucle.create_future()
        futuro.set_exception(fallo)
        futuro.exception()  # recogida: el aviso es el que se fuerza aquí
        bucle.call_exception_handler(
            {"message": "Task exception was never retrieved", "exception": fallo,
             "future": futuro}
        )
        bucle.call_exception_handler({"message": f"Exception in callback f({CONSULTA!r})"})
        return {"ok": True}

    cliente.app.add_api_route("/tarea-perdida", tarea_perdida)
    with cliente:
        assert cliente.get("/tarea-perdida").json() == {"ok": True}
    assert instalados == [observability.asyncio_exception_handler]
    texto = logs.text()
    assert "asyncio: Task exception was never retrieved" in texto
    assert "RuntimeError: <mensaje omitido>" in texto
    assert "asyncio: error en el bucle de eventos" in texto, "el callback con su repr, no"
    for prohibido in PROHIBIDO:
        assert prohibido not in texto


def test_un_fallo_al_arrancar_llega_a_uvicorn_sin_su_mensaje(
    monkeypatch: pytest.MonkeyPatch, logs: InMemoryLogExporter
) -> None:
    """uvicorn registra la traza de lo que sale del lifespan: la ruta de un modelo
    que no se puede leer, p. ej."""
    from normarag.api import deps

    ruta = f"/modelos/{CONSULTA}/modelo.bin"

    def revienta(settings: Settings) -> None:
        raise OSError(2, "No such file or directory", ruta)

    monkeypatch.setattr(deps, "preload_models", revienta)
    app = create_app(Settings(_env_file=None, preload_models=True, rate_limit_enabled=False))
    with pytest.raises(RuntimeError) as fallo, TestClient(app):
        pass
    assert str(fallo.value) == "fallo al arrancar: FileNotFoundError"
    assert fallo.value.__cause__ is None and fallo.value.__suppress_context__
    assert CONSULTA not in "".join(traceback.format_exception(fallo.value))
    texto = logs.text()
    assert "Fallo al arrancar la API" in texto
    assert "FileNotFoundError: [Errno 2] No such file or directory" in texto
    assert CONSULTA not in texto


def test_el_handshake_websocket_no_saca_la_query(logs: InMemoryLogExporter) -> None:
    """``uvicorn.error`` escribe ``IP - "WebSocket RUTA?QUERY" 403``. La imagen
    arranca uvicorn con ``--ws none``; el filtro cubre un uvicorn sin la opción."""
    registro = logging.LogRecord(
        "uvicorn.error",
        logging.INFO,
        __file__,
        1,
        '%s - "WebSocket %s" %d',
        ("203.0.113.7:5000", f"/ws?q={CONSULTA}", 403),
        None,
    )
    with _sin_filtros("uvicorn.error"):
        observability.configure_privacy(Settings(_env_file=None))
        assert logging.getLogger("uvicorn.error").filter(registro)
    assert registro.getMessage() == '203.0.113.7:5000 - "WebSocket /ws" 403'


def test_la_imagen_y_compose_arrancan_uvicorn_sin_websocket() -> None:
    raiz = Path(__file__).resolve().parent.parent
    cmd = (raiz / "Dockerfile").read_text(encoding="utf-8").split("\nCMD ", 1)[1]
    assert '"--ws", "none"' in cmd
    assert re.search(r"^\s+UVICORN_WS: none$", (raiz / "compose.yaml").read_text(), re.M)


def test_el_span_de_servidor_lleva_el_tipo_del_fallo_no_controlado(
    spans: InMemorySpanExporter,
) -> None:
    """Con SanitizedErrorsMiddleware la excepción no llega a la telemetría de
    FastAPI, que ponía ``error.type="500"``."""

    class RecuperadorQueFalla:
        def search(self, query, *, top_k=None, filters=None, expand_parents=False):
            raise json.JSONDecodeError(f"Qdrant: {query}", "", 0)

    cliente = _cliente(captura=False)
    cliente.app.dependency_overrides[get_retriever] = lambda: RecuperadorQueFalla()
    with cliente:
        assert cliente.post("/search", json={"query": PREGUNTA}).status_code == 500
    servidor = _span(spans, "POST /search")
    assert servidor.attributes["error.type"] == "json.decoder.JSONDecodeError"
    assert servidor.status.status_code is StatusCode.ERROR
    assert _span(spans, "normarag.search").attributes["error.type"] == (
        "json.decoder.JSONDecodeError"
    )
    assert CONSULTA not in _exportado(spans)


def test_la_api_quita_las_cabeceras_de_cualquier_propagador_configurado(
    spans: InMemorySpanExporter,
) -> None:
    """Con ``OTEL_PROPAGATORS=b3`` (o cualquier otro), el contexto llega en otras
    cabeceras: se quitan las que declare el propagador global."""
    from opentelemetry import context as otel_context
    from opentelemetry import propagate
    from opentelemetry.propagators.textmap import TextMapPropagator

    class PropagadorPropio(TextMapPropagator):
        vistas: list[str] = []

        def extract(self, carrier, context=None, getter=None):
            contexto = context if context is not None else otel_context.get_current()
            valor = (getter.get(carrier, "x-cliente-traza") if getter else None) or []
            if valor:
                self.vistas.append(valor[0])
                remoto = SpanContext(
                    trace_id=int(valor[0], 16), span_id=1, is_remote=True,
                    trace_flags=TraceFlags(TraceFlags.SAMPLED),
                )
                return set_span_in_context(NonRecordingSpan(remoto), contexto)
            return contexto

        def inject(self, carrier, context=None, setter=None) -> None:
            pass

        @property
        def fields(self) -> set[str]:
            return {"X-Cliente-Traza"}

    anterior = propagate.get_global_textmap()
    propagate.set_global_textmap(PropagadorPropio())
    try:
        with _cliente(captura=False) as client:
            respuesta = client.post(
                "/search",
                json={"query": "plazo para recurrir"},
                headers={"x-cliente-traza": "0af7651916cd43dd8448eb211c80319c"},
            )
    finally:
        propagate.set_global_textmap(anterior)
    assert respuesta.status_code == 200
    assert PropagadorPropio.vistas == [], "la cabecera no llega a la telemetría"
    servidor = _span(spans, "POST /search")
    assert servidor.parent is None
    assert format(servidor.context.trace_id, "032x") != "0af7651916cd43dd8448eb211c80319c"


# --- Lo que no puede salir de la ruta de consulta ----------------------------
def test_los_avisos_de_la_ruta_de_consulta_no_llevan_el_mensaje_ajeno(
    logs: InMemoryLogExporter,
) -> None:
    """Reranker, expansión a artículos y caché: el error de un backend puede
    repetir la entrada (consulta, pasajes, ids locales, la respuesta cacheada)."""
    from normarag.generation.cache import AnswerCache
    from normarag.retrieval import expansion
    from normarag.retrieval.rerank import CrossEncoderReranker

    padre = f"{DOC_LOCAL}#art-1"
    chunks = [
        RetrievedChunk(
            id=f"p{i}", score=0.5, payload={"texto": TEXTO_FRAGMENTO, "parent_id": padre}
        )
        for i in range(2)
    ]
    reranker = CrossEncoderReranker(Settings(_env_file=None, rerank_enabled=True))

    def predict(pares):
        raise RuntimeError(f"backend rechaza {pares[0]!r}")

    reranker._predict = predict
    _, reordenado = reranker.rerank(PREGUNTA, chunks, 2)
    assert reordenado is False

    def scroll(client, coleccion, padres, limite):
        raise RuntimeError(f"Unexpected Response: 400 filtro {padres}")

    original = expansion._fetch_siblings
    expansion._fetch_siblings = scroll
    try:
        expansion.expand_to_parents(chunks, client=None, settings=Settings(_env_file=None))
    finally:
        expansion._fetch_siblings = original

    class RedisQueFalla:
        def get(self, clave):
            raise RuntimeError(f"Command GET {clave} {PREGUNTA} failed")

        def setex(self, clave, ttl, valor):
            raise RuntimeError(f"Command SETEX {clave} {valor} failed")

    cache = AnswerCache(Settings(_env_file=None, answer_cache_enabled=True))
    cache._redis = lambda: RedisQueFalla()  # type: ignore[method-assign]
    assert cache.get(PREGUNTA) is None
    cache.set(PREGUNTA, {"answer": TEXTO_RESPUESTA, "chunks": [{"texto": TEXTO_FRAGMENTO}]})

    texto = logs.text()
    for mensaje in ("Fallo al puntuar con el reranker", "No se pudieron recuperar los artículos",
                    "Fallo leyendo la caché", "Fallo escribiendo la caché"):
        assert mensaje in texto
    assert texto.count("RuntimeError: <mensaje omitido>") == 4
    for prohibido in PROHIBIDO:
        assert prohibido not in texto, f"{prohibido!r} en los logs"


@pytest.mark.parametrize(
    ("error_type", "descripcion", "sale"),
    [
        (None, "nomina_CENTINELA_ana.pdf", None),  # una palabra que no es el tipo
        ("RuntimeError", "nomina_CENTINELA_ana.pdf", None),
        ("RuntimeError", "RuntimeError", "RuntimeError"),
        ("RuntimeError", f"RuntimeError: {CONSULTA}", "RuntimeError"),  # como el SDK
        ("ValueError", f"RuntimeError: {CONSULTA}", None),
        (None, "RuntimeError", None),
    ],
)
def test_la_descripcion_de_estado_solo_sale_si_es_el_error_type_del_span(
    spans: InMemorySpanExporter, error_type: str | None, descripcion: str, sale: str | None
) -> None:
    """La descripción la escribe la instrumentación: una sola palabra podía ser el
    nombre de un fichero (``Status(ERROR, "nomina_CENTINELA.pdf")``)."""
    from opentelemetry.trace import Status

    proveedor = observability.active_tracer_provider()
    assert proveedor is not None
    with proveedor.get_tracer("otra").start_as_current_span("cliente") as span:
        if error_type:
            span.set_attribute("error.type", error_type)
        span.set_status(Status(StatusCode.ERROR, descripcion))
    [limpio] = spans.get_finished_spans()
    assert limpio.status.status_code is StatusCode.ERROR
    assert limpio.status.description == sale
    assert "CENTINELA" not in limpio.to_json()
