"""Aplicación FastAPI de NormaRAG.

Endpoints:

* ``GET  /health``        — liveness/readiness básica.
* ``POST /search``        — búsqueda híbrida: chunks + scores.
* ``POST /ask``           — respuesta fundamentada con citas (no streaming).
* ``POST /ask/stream``    — ídem en streaming SSE.
* ``POST /admin/ingest``  — dispara/encola una ingesta (protegido por API key).

Arranque local: ``uvicorn normarag.api.app:app --port 8010 --ws none`` (la API no
usa WebSocket: sin ``--ws none``, uvicorn acepta el handshake y lo registra).
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, MutableMapping, Sequence
from contextlib import asynccontextmanager
from functools import partial
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse, Response, StreamingResponse
from fastapi.telemetry import TelemetryConfig
from opentelemetry import propagate, trace
from pydantic import ValidationError
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from normarag import __version__, observability, privacy
from normarag.api import deps, ratelimit
from normarag.api.deps import (
    GeneratorLike,
    IngestRunnerLike,
    RetrieverLike,
    get_generator,
    get_ingest_runner,
    get_retriever,
    require_admin_key,
)
from normarag.api.extras import ensure_extras
from normarag.api.readiness import ReadinessProbe, describe_check_error
from normarag.api.schemas import (
    AskRequest,
    AskResponse,
    ChunkResult,
    CitationModel,
    DocumentChunksResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    ReadyResponse,
    SearchRequest,
    SearchResponse,
)
from normarag.config import Settings, get_settings
from normarag.generation.cache import AnswerCache
from normarag.generation.citations import extract_and_verify
from normarag.generation.context import context_chunks
from normarag.generation.grounding import answer_is_abstention, is_grounded
from normarag.generation.prompts import NO_EVIDENCE_ANSWER
from normarag.observability import Content, Ids, Label, observe_span, setup_metrics, trace_event
from normarag.retrieval.hybrid import RetrievedChunk

if TYPE_CHECKING:
    from opentelemetry.trace import TracerProvider

logger = logging.getLogger("normarag.api")

#: Rutas sin trazas: sondas, métricas y documentación (en boe-rag-observability-
#: starter, OTEL_PYTHON_FASTAPI_EXCLUDED_URLS). Un HEALTHCHECK cada 30 s no es
#: tráfico que interese ver, y ahogaría las trazas de verdad.
_UNTRACED_PATHS = frozenset(
    {"/health", "/ready", "/metrics", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}
)


def _untraced(scope: MutableMapping[str, Any]) -> bool:
    return scope.get("path") in _UNTRACED_PATHS


#: Cabeceras de contexto de traza (W3C Trace Context y Baggage).
_TRACE_CONTEXT_HEADERS = frozenset({b"traceparent", b"tracestate", b"baggage"})


def _trace_context_headers() -> frozenset[bytes]:
    """Las cabeceras de las que se extrae el contexto de traza: las W3C y las de
    cualquier propagador configurado (``OTEL_PROPAGATORS=b3,jaeger``...), que es
    con lo que lee la petición la telemetría de FastAPI."""
    try:
        fields = propagate.get_global_textmap().fields
    except Exception:  # noqa: BLE001 - un propagador roto no puede tumbar la petición
        fields = set()
    return _TRACE_CONTEXT_HEADERS | {field.lower().encode("latin-1") for field in fields}


class NormaRagApi(FastAPI):
    """La aplicación FastAPI, que descarta el contexto de traza que manda el cliente.

    La telemetría nativa de FastAPI lo extrae de las cabeceras antes de
    cualquier middleware, así que se quita aquí, al entrar: con ``traceparent``
    el cliente elegía el ``trace_id`` de la petición y, con el indicador de
    muestreo a ``00``, suprimía todos sus spans; ``tracestate`` y ``baggage``
    viajaban con ellos. Lo mismo con las de los propagadores que se configuren
    (B3, Jaeger...). Cada petición es una traza raíz con un ``trace_id`` del
    proceso. Para no reenviarlas tampoco a otros servicios, el proxy puede
    quitarlas antes (README > Observabilidad y privacidad).
    """

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket"):
            headers = scope.get("headers") or []
            trace_headers = _trace_context_headers()
            if any(name.lower() in trace_headers for name, _ in headers):
                scope = {
                    **scope,
                    "headers": [
                        (name, value)
                        for name, value in headers
                        if name.lower() not in trace_headers
                    ],
                }
        await super().__call__(scope, receive, send)


def _record_server_error(scope: Scope, exc: Exception) -> None:
    """El tipo de ``exc`` en el span de servidor, en lugar de ``error.type="500"``.

    La telemetría nativa de FastAPI calcula ``error.type`` al terminar la
    respuesta con las excepciones que ha visto pasar, y esta no llega a verla
    (no sale de :class:`SanitizedErrorsMiddleware`): se le entrega con su
    propio registro de excepciones, que solo guarda la excepción (los logs de
    esa telemetría están apagados, ver ``_telemetry_config``). El atributo se
    pone además en el span en curso, para otras instrumentaciones.
    """
    trace.get_current_span().set_attribute("error.type", privacy.error_type(exc))
    try:
        from fastapi.telemetry._asgi import _exception as register_exception

        register_exception(scope=scope, exc=exc)
    except Exception:  # noqa: BLE001 # pragma: no cover - otra versión de FastAPI
        # Es una función interna: si cambia, el span vuelve a decir "500", pero
        # la respuesta de error no puede romperse por la telemetría.
        pass


class SanitizedErrorsMiddleware:
    """Registra saneada una excepción no controlada y responde 500, sin propagarla.

    Starlette la vuelve a lanzar después de responder para que la registre el
    servidor, y uvicorn escribía entonces la traza original, mensaje incluido:
    el de un proveedor LLM puede repetir el prompt y el de Qdrant, un filtro de
    la petición. Aquí se registra con :func:`normarag.privacy.log_exception` y
    no sale de la aplicación. La respuesta es la misma que la de Starlette
    (``500 Internal Server Error``); si ya había empezado, se corta. El span de
    servidor lleva el tipo de la excepción en ``error.type``, no ``"500"``.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception as exc:  # noqa: BLE001 - es justo lo que no puede llegar a uvicorn
            route = getattr(scope.get("route"), "path", None)
            privacy.log_exception(
                logger,
                f"Excepción no controlada en {scope.get('method', '?')} {route or '(sin ruta)'}",
                exc,
            )
            _record_server_error(scope, exc)
            if not started:
                await PlainTextResponse("Internal Server Error", status_code=500)(
                    scope, receive, send
                )


def _telemetry_config(provider: TracerProvider | None) -> TelemetryConfig:
    """Telemetría nativa de FastAPI (>= 0.142), siempre explícita.

    Por defecto viene activa: traza, mide y registra en cuanto hay un proveedor
    global de OpenTelemetry y, con ``OTEL_EXPORTER_OTLP_ENDPOINT`` definido y el
    SDK instalado, se autoconfigura al arrancar: añade sus propios exportadores
    (que se saltarían el filtro de privacidad de normarag.tracing) y exporta un
    log por cada excepción no controlada con su mensaje y su traza. Aquí solo
    traza, con el proveedor de normarag y cuando las trazas están activas: sin
    ``auto_configure``, sin sus logs y sin métricas OTel (las de la API son las
    de Prometheus en /metrics). Sus spans no llevan cuerpos, cabeceras ni la IP
    del cliente.
    """
    return TelemetryConfig(
        tracing=provider is not None,
        tracer_provider=provider,
        metrics=False,
        logs=False,
        auto_configure=False,
        exclude=_untraced,
    )


def _filter_names(filters: Any) -> Label | None:
    """Qué filtros trae la petición (sus nombres, no sus valores: los escribe el usuario)."""
    if filters is None:
        return None
    usados = sorted(k for k, v in filters.model_dump().items() if v is not None)
    return Label(",".join(usados)) if usados else None


def _retrieval_attributes(chunks: Sequence[RetrievedChunk], reranked: bool) -> dict[str, Any]:
    """Atributos de una recuperación: ids, puntuaciones y tamaños, nunca el texto."""
    return {
        "results": len(chunks),
        "reranked": reranked,
        "top_score": max((c.score for c in chunks), default=None),
        "scores": [round(c.score, 4) for c in chunks],
        "point_ids": Ids(c.id for c in chunks),
        "doc_ids": Ids(str(c.payload.get("doc_id", "")) for c in chunks),
        "parent_ids": Ids(str(c.payload.get("parent_id", "")) for c in chunks),
        "chunks": Content([str(c.payload.get("texto", "")) for c in chunks]),
    }


def _content_of(question: str, chunks: Sequence[RetrievedChunk]) -> list[str]:
    """Textos que no pueden aparecer en un log de error (ver privacy.log_exception)."""
    return [question, *(str(c.payload.get("texto", "")) for c in chunks)]


def _to_chunk_result(chunk: RetrievedChunk) -> ChunkResult:
    payload = chunk.payload
    return ChunkResult(
        id=chunk.id,
        score=chunk.score,
        texto=str(payload.get("texto", "")),
        doc_id=str(payload.get("doc_id", "")),
        parent_id=str(payload.get("parent_id", "")),
        articulo=str(payload.get("articulo", "")),
        titulo_norma=str(payload.get("titulo_norma", "")),
        url_oficial=str(payload.get("url_oficial", "")),
        fecha_publicacion=str(payload.get("fecha_publicacion_iso", "")),
        fuente=str(payload.get("fuente", "")),
    )


def _answer_is_grounded(answer: str, citations: list[CitationModel]) -> bool:
    """Decide si una respuesta ya generada está realmente fundamentada.

    Antes ``grounded`` se devolvía como ``True`` sin comprobar nada en cuanto se
    llamaba al modelo — incluso si este contestaba literalmente la frase de
    abstención o no citaba nada. Es la señal de confianza que consume el cliente,
    así que tiene que reflejar la respuesta real:

    * abstención explícita del modelo => no fundamentada;
    * ninguna cita verificada contra los fragmentos recuperados => no
      fundamentada (el modelo se inventó sus fuentes).
    """
    if answer_is_abstention(answer):
        return False
    return any(c.verificada for c in citations)


#: Reexportado desde readiness.py (los tests y el resto del código lo importan de aquí).
_describe_check_error = describe_check_error


def create_app(settings: Settings | None = None) -> FastAPI:
    """Crea la aplicación (factory: facilita tests con dependency_overrides)."""
    # uvicorn configura sus loggers, no el raíz: sin esto, los de normarag solo
    # salían desde WARNING y sin nivel ni logger (el handler de último recurso).
    observability.configure_logging()
    settings = settings or get_settings()
    # Antes de construir nada: en producción, un grupo opcional ausente es un
    # fallo de arranque (ver api/extras.py), no un aviso enterrado en el log.
    ensure_extras(settings)
    # Antes de emitir nada: qué puede llevar la telemetría (normarag.privacy) y,
    # si están activas, adónde van las trazas. El proveedor que se cree aquí es
    # de la app y se cierra (vaciando lo pendiente) en el apagado.
    observability.configure_privacy(settings)
    owned_tracer_provider = observability.configure_tracing(settings)
    # Sonda de /ready: motor y cliente compartidos, cerrados en el apagado.
    readiness = ReadinessProbe(settings, ttl_seconds=settings.ready_cache_ttl_seconds)

    async def startup() -> None:
        if settings.preload_models:
            # En un hilo: la carga es síncrona y larga, y aunque aún no hay
            # tráfico, no conviene bloquear el bucle de eventos del arranque.
            logger.info("Precargando modelos de embeddings y reranker...")
            with observe_span("preload_models"):
                await run_in_threadpool(deps.preload_models, settings)
            logger.info("Modelos precargados")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # El manejador por defecto de asyncio escribe el repr de la tarea que
        # falla sin que nadie recoja su excepción, mensaje incluido.
        loop = asyncio.get_running_loop()
        previous_handler = loop.get_exception_handler()
        loop.set_exception_handler(observability.asyncio_exception_handler)
        try:
            await startup()
        except Exception as exc:
            # uvicorn registra la traza de lo que salga de aquí, mensaje incluido
            # (la ruta de un modelo que no se puede leer, p. ej.): sale saneada
            # y uvicorn solo ve el tipo.
            privacy.log_exception(logger, "Fallo al arrancar la API", exc)
            loop.set_exception_handler(previous_handler)
            raise RuntimeError(f"fallo al arrancar: {privacy.error_type(exc)}") from None
        try:
            yield
        finally:
            probe = getattr(app.state, "readiness", readiness)
            await run_in_threadpool(probe.close)
            if owned_tracer_provider is not None:
                await run_in_threadpool(owned_tracer_provider.shutdown)
            loop.set_exception_handler(previous_handler)

    app = NormaRagApi(
        title="NormaRAG API",
        version=__version__,
        description="RAG normativo con búsqueda híbrida (Qdrant), reranking y citas verificables",
        lifespan=lifespan,
        # La documentación interactiva describe la superficie completa de la API,
        # /admin incluido: conviene poder apagarla en un despliegue público.
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
        telemetry=_telemetry_config(observability.active_tracer_provider()),
    )
    app.state.readiness = readiness
    # Cuota por IP para los endpoints anónimos que disparan inferencia.
    ratelimit.install(app, settings)
    # El último añadido envuelve a los demás middlewares de la aplicación.
    app.add_middleware(SanitizedErrorsMiddleware)
    # Caché exacta de respuestas de /ask (no aplica al streaming).
    answer_cache = AnswerCache(settings)

    if settings.metrics_enabled and setup_metrics():

        @app.get("/metrics", include_in_schema=False)
        def metrics() -> Response:
            """Métricas en formato Prometheus (solo con el grupo 'obs')."""
            from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

            return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

        ratelimit.exempt(metrics)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Liveness: el proceso responde. No comprueba dependencias."""
        return HealthResponse(version=__version__)

    @app.get(
        "/ready",
        response_model=ReadyResponse,
        responses={
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": ReadyResponse,
                "description": "Alguna dependencia no está disponible",
            }
        },
    )
    def ready(request: Request, response: Response) -> ReadyResponse:
        """Readiness: comprueba de verdad que el servicio puede atender.

        ``/health`` devolvía "ok" sin mirar nada, así que el smoke test del
        despliegue daba verde contra un servicio incapaz de responder (Qdrant
        caído, colección inexistente, registro inaccesible).

        Si no está listo responde 503 con el mismo cuerpo: el HEALTHCHECK de la
        imagen y el smoke test usan ``curl -f``, que con un 200 daba por sano un
        servicio con ``ready: false``.

        La comprobación la hace la sonda de ``app.state`` (ver readiness.py):
        motor y cliente compartidos, ``SELECT 1`` contra el registro y una caché
        de pocos segundos para que los sondeos no cuesten un viaje cada uno.
        """
        probe: ReadinessProbe = request.app.state.readiness
        listo, checks = probe.check()
        if not listo:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadyResponse(ready=listo, version=__version__, checks=checks)

    # Las sondas no disparan inferencia: fuera de la cuota por IP (ver ratelimit.exempt).
    ratelimit.exempt(health, ready)

    @app.post("/search", response_model=SearchResponse)
    def search(
        body: SearchRequest,
        retriever: Annotated[RetrieverLike, Depends(get_retriever)],
    ) -> SearchResponse:
        """Búsqueda híbrida: devuelve los chunks más relevantes con sus scores."""
        filters = body.filters.to_retrieval_filters() if body.filters else None
        # La consulta no sale tal cual en ninguna señal: es contenido del usuario
        # y puede ser sensible (un ciudadano preguntando por su propia situación
        # jurídica). Solo su longitud y su huella (ver normarag.privacy).
        with observe_span(
            "search",
            query=Content(body.query),
            top_k=body.top_k,
            filters=_filter_names(body.filters),
        ) as span:
            chunks, reranked = retriever.search(body.query, top_k=body.top_k, filters=filters)
            span.set(**_retrieval_attributes(chunks, reranked))
        trace_event("search", {"n_results": len(chunks), "reranked": reranked})
        return SearchResponse(
            query=body.query, reranked=reranked, chunks=[_to_chunk_result(c) for c in chunks]
        )

    @app.get("/documents/{doc_id}", response_model=DocumentChunksResponse)
    def get_document(
        doc_id: str,
        retriever: Annotated[RetrieverLike, Depends(get_retriever)],
        limit: int = 100,
        offset: int = 0,
    ) -> DocumentChunksResponse:
        """Recupera los fragmentos y metadatos indexados de una disposición por ``doc_id``.

        Paginado con ``limit``/``offset`` sobre la disposición entera: ``total`` es
        su número de fragmentos y cada página cuesta lo mismo esté donde esté.
        ``truncated`` solo aparece con un ``orden`` anómalo que supera el tope
        de seguridad del barrido de respaldo (ver ``get_document_page``).
        """
        bounded_limit = max(1, min(limit, 500))
        bounded_offset = max(0, offset)
        getter = getattr(retriever, "get_document_page", None)
        if not callable(getter):
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="El retriever activo no soporta consulta directa por doc_id",
            )
        with observe_span(
            "document_lookup",
            doc_ids=Ids([doc_id]),
            limit=bounded_limit,
            offset=bounded_offset,
        ) as span:
            pagina = getter(doc_id, limit=bounded_limit, offset=bounded_offset)
            span.set(results=len(pagina.chunks), truncated=pagina.truncated)
        # La cabecera solo falta si ningún fragmento lleva ese doc_id. Una página
        # vacía más allá del final (``offset`` igual o mayor que el número de
        # fragmentos) es un 200 con ``chunks: []``, no un 404: el documento existe.
        if pagina.cabecera is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Documento no encontrado en el índice",
            )
        first_payload = pagina.cabecera
        return DocumentChunksResponse(
            doc_id=str(first_payload.get("doc_id", doc_id)),
            titulo_norma=str(first_payload.get("titulo_norma", "")),
            url_oficial=str(first_payload.get("url_oficial", "")),
            fecha_publicacion=str(first_payload.get("fecha_publicacion_iso", "")),
            fuente=str(first_payload.get("fuente", "")),
            chunks=[_to_chunk_result(c) for c in pagina.chunks],
            total=pagina.total,
            truncated=pagina.truncated,
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(
        body: AskRequest,
        retriever: Annotated[RetrieverLike, Depends(get_retriever)],
        generator: Annotated[GeneratorLike, Depends(get_generator)],
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> AskResponse:
        """Respuesta fundamentada con citas [BOE-A-AAAA-NNNNN, art. N]."""
        filters = body.filters.to_retrieval_filters() if body.filters else None
        # La clave incluye los filtros y el top_k: cambian la respuesta.
        cache_extras = json.dumps(
            [body.top_k, body.filters.model_dump() if body.filters else None],
            ensure_ascii=False,
            sort_keys=True,
        )
        cacheada = answer_cache.get(body.question, cache_extras)
        if cacheada is not None:
            try:
                respuesta_cacheada = AskResponse.model_validate(cacheada)
            except ValidationError:
                # Una entrada que ya no encaja en AskResponse (la escribió otra
                # versión del esquema, que no forma parte de la clave, o está
                # dañada) es un fallo de caché, no un 500 durante todo su TTL: se
                # genera de nuevo y, si se cachea, la nueva respuesta la sustituye.
                logger.warning("Entrada de la caché de /ask con formato no válido; se regenera")
            else:
                trace_event("ask_cache_hit", {})
                return respuesta_cacheada
        with observe_span(
            "retrieval",
            query=Content(body.question),
            top_k=body.top_k,
            filters=_filter_names(body.filters),
        ) as span:
            chunks, reranked = retriever.search(
                body.question, top_k=body.top_k, filters=filters, expand_parents=True
            )
            hay_evidencia = is_grounded(chunks, settings, reranked=reranked)
            span.set(**_retrieval_attributes(chunks, reranked), evidence=hay_evidencia)
        if not hay_evidencia:
            trace_event("ask_no_evidence", {"n_results": len(chunks)})
            return AskResponse(
                answer=NO_EVIDENCE_ANSWER,
                grounded=False,
                citations=[],
                chunks=[_to_chunk_result(c) for c in chunks],
                model=settings.llm_model,
            )
        fallo: Exception | None = None
        with observe_span("generation", model=Label(settings.llm_model), streaming=False) as span:
            try:
                answer = generator.answer(body.question, chunks)
            except Exception as exc:  # noqa: BLE001 - se registra saneado y es un 500
                # El mensaje lo escribe el proveedor y puede repetir el prompt:
                # sin capturarla aquí, uvicorn registraba la traza original.
                span.fail(exc)
                privacy.log_exception(
                    logger,
                    "Fallo al generar la respuesta",
                    exc,
                    secrets=_content_of(body.question, chunks),
                )
                fallo = exc
            else:
                span.set(
                    answer=Content(answer, limit=privacy.ANSWER_PREVIEW_CHARS),
                    empty=not answer.strip(),
                )
        if fallo is not None:
            # Fuera del span, que ya lleva el tipo del fallo (no el de la HTTPException).
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="No se pudo generar la respuesta; reintenta la consulta.",
            ) from None
        if not answer.strip():
            # Un modelo que devuelve vacío (presupuesto agotado en razonamiento
            # interno, backend degradado) es un fallo de generación, no una
            # respuesta: servirlo como tal —y peor, cachearlo— convierte un
            # incidente transitorio en 24 horas de respuestas vacías.
            trace_event("ask_empty_generation", {})
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="El modelo no devolvió contenido; reintenta la consulta.",
            )
        # Se verifica contra lo que el modelo ha visto (ver context_chunks).
        visibles = context_chunks(chunks, settings.context_token_budget)
        citations = [
            CitationModel(
                doc_id=c.doc_id,
                articulo=c.articulo,
                url_oficial=c.url_oficial,
                verificada=c.verificada,
            )
            for c in extract_and_verify(answer, visibles)
        ]
        grounded = _answer_is_grounded(answer, citations)
        trace_event(
            "ask",
            {
                "n_citations": len(citations),
                "n_verificadas": sum(1 for c in citations if c.verificada),
                "grounded": grounded,
            },
        )
        respuesta = AskResponse(
            answer=answer,
            grounded=grounded,
            citations=citations,
            chunks=[_to_chunk_result(c) for c in chunks],
            model=settings.llm_model,
        )
        # Solo se cachea lo fundamentado: una abstención del modelo puede ser
        # transitoria (una mala generación) y congelarla 24 h la convertiría en
        # la respuesta oficial del sistema durante un día entero.
        if grounded:
            answer_cache.set(body.question, respuesta.model_dump(), cache_extras)
        return respuesta

    @app.post("/ask/stream")
    async def ask_stream(
        body: AskRequest,
        retriever: Annotated[RetrieverLike, Depends(get_retriever)],
        generator: Annotated[GeneratorLike, Depends(get_generator)],
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> StreamingResponse:
        """Respuesta en streaming SSE: eventos ``delta`` y evento final ``done``.

        El stream **siempre** termina con un evento terminal (``done`` o
        ``error``): un corte silencioso es indistinguible de una respuesta
        completa, y una respuesta jurídica truncada a media frase es peor que un
        error explícito.
        """
        filters = body.filters.to_retrieval_filters() if body.filters else None
        # La recuperación es síncrona y cara (embeddings + Qdrant + cross-encoder
        # sobre 50 candidatos). Ejecutarla aquí, en una corrutina, congelaba el
        # bucle de eventos y con él todo el proceso: ninguna otra petición
        # progresaba mientras tanto.
        with observe_span(
            "retrieval",
            query=Content(body.question),
            top_k=body.top_k,
            filters=_filter_names(body.filters),
        ) as span:
            chunks, reranked = await run_in_threadpool(
                partial(
                    retriever.search,
                    body.question,
                    top_k=body.top_k,
                    filters=filters,
                    expand_parents=True,
                )
            )
            hay_evidencia = is_grounded(chunks, settings, reranked=reranked)
            span.set(**_retrieval_attributes(chunks, reranked), evidence=hay_evidencia)

        async def event_stream() -> AsyncIterator[str]:
            if not hay_evidencia:
                yield _sse({"delta": NO_EVIDENCE_ANSWER})
                yield _sse({"event": "done", "grounded": False, "citations": []})
                return
            collected: list[str] = []
            # current=False: el span vive dentro de un generador asíncrono, que
            # Starlette puede cerrar desde otra tarea si el cliente se desconecta.
            with observe_span(
                "generation", current=False, model=Label(settings.llm_model), streaming=True
            ) as span:
                try:
                    async for token in generator.stream_answer(body.question, chunks):
                        collected.append(token)
                        yield _sse({"delta": token})
                except Exception as exc:
                    # La respuesta ya salió con 200 y las cabeceras están
                    # enviadas: no se puede cambiar el código de estado, solo
                    # avisar en banda. El mensaje de la excepción lo escribe el
                    # proveedor y puede repetir el prompt: la traza va saneada.
                    span.fail(exc)
                    privacy.log_exception(
                        logger,
                        "Fallo durante el streaming de la respuesta",
                        exc,
                        secrets=[*_content_of(body.question, chunks), "".join(collected)],
                    )
                    yield _sse(
                        {
                            "event": "error",
                            "detail": "La generación se interrumpió; la respuesta está incompleta.",
                        }
                    )
                    return
                span.set(
                    answer=Content("".join(collected), limit=privacy.ANSWER_PREVIEW_CHARS),
                    empty=not "".join(collected).strip(),
                )
            if not "".join(collected).strip():
                # Como en /ask (502): una generación vacía es un fallo transitorio,
                # no una respuesta. Cerrarla con "done" la presentaba como completa
                # (una respuesta en blanco, grounded false) en vez de pedir reintento.
                trace_event("ask_empty_generation", {})
                yield _sse(
                    {
                        "event": "error",
                        "detail": "El modelo no devolvió contenido; reintenta la consulta.",
                    }
                )
                return
            citations = [
                {
                    "doc_id": c.doc_id,
                    "articulo": c.articulo,
                    "url_oficial": c.url_oficial,
                    "verificada": c.verificada,
                }
                for c in extract_and_verify(
                    "".join(collected), context_chunks(chunks, settings.context_token_budget)
                )
            ]
            answer = "".join(collected)
            grounded = not answer_is_abstention(answer) and any(
                c["verificada"] for c in citations
            )
            yield _sse({"event": "done", "grounded": grounded, "citations": citations})

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post(
        "/admin/ingest",
        response_model=IngestResponse,
        status_code=202,
        dependencies=[Depends(require_admin_key)],
    )
    def admin_ingest(
        body: IngestRequest,
        background_tasks: BackgroundTasks,
        runner: Annotated[IngestRunnerLike, Depends(get_ingest_runner)],
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> IngestResponse:
        """Dispara una ingesta: encolada en RQ o en segundo plano del proceso API.

        La vía en proceso ejecuta un pipeline de minutos (descargas + embeddings)
        dentro de un hilo del threadpool de la API, así que queda restringida a
        desarrollo: en un despliegue con cola disponible hay que usar ``enqueue``.
        """
        # La fuente es de un conjunto cerrado (boe|arxiv, validado en el esquema);
        # la consulta de arXiv, en cambio, la escribe quien llama y no sale.
        trace_event("admin_ingest", {"source": Label(body.source), "enqueue": body.enqueue})
        if body.enqueue:
            job_id = runner.enqueue(body.source, body.date, body.query, body.max_docs)
            return IngestResponse(status="enqueued", job_id=job_id)
        if not settings.allow_inline_ingest:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "La ingesta en proceso está desactivada: usa enqueue=true (cola RQ). "
                    "Para permitirla en desarrollo, NORMARAG_ALLOW_INLINE_INGEST=true."
                ),
            )
        background_tasks.add_task(runner.run, body.source, body.date, body.query, body.max_docs)
        return IngestResponse(status="accepted", job_id=None)

    return app


def _sse(data: dict[str, object]) -> str:
    """Serializa un evento SSE (una línea ``data:`` por evento)."""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


#: Instancia para uvicorn: ``uvicorn normarag.api.app:app``.
app = create_app()
