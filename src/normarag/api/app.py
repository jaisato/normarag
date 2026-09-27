"""Aplicación FastAPI de NormaRAG.

Endpoints:

* ``GET  /health``        — liveness/readiness básica.
* ``POST /search``        — búsqueda híbrida: chunks + scores.
* ``POST /ask``           — respuesta fundamentada con citas (no streaming).
* ``POST /ask/stream``    — ídem en streaming SSE.
* ``POST /admin/ingest``  — dispara/encola una ingesta (protegido por API key).

Arranque local: ``uvicorn normarag.api.app:app --port 8010``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response, StreamingResponse

from normarag import __version__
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
from normarag.api.schemas import (
    AskRequest,
    AskResponse,
    ChunkResult,
    CitationModel,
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
from normarag.generation.grounding import answer_is_abstention, is_grounded
from normarag.generation.prompts import NO_EVIDENCE_ANSWER
from normarag.observability import observe_span, setup_metrics, trace_event
from normarag.retrieval.hybrid import RetrievedChunk

logger = logging.getLogger("normarag.api")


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


#: Fallos de dependencia con causa reconocible y su pista accionable. El nombre
#: de la excepción por sí solo ("OperationalError") no dice nada: el caso más
#: probable en este proyecto es haber rotado las credenciales sobre un volumen
#: de Postgres ya inicializado, porque POSTGRES_PASSWORD solo se aplica al crear
#: el directorio de datos, nunca a un clúster existente.
_PISTAS_DE_ERROR: tuple[tuple[str, str], ...] = (
    (
        "password authentication failed",
        "credenciales rechazadas: si has rotado la contraseña, el volumen "
        "existente conserva la anterior (usa 'make rotate-secrets')",
    ),
    ("could not translate host name", "el host de la base de datos no resuelve"),
    ("connection refused", "la dependencia no acepta conexiones"),
    ("does not exist", "la base de datos o el rol no existen"),
    ("timeout", "la dependencia no respondió a tiempo"),
)


def _describe_check_error(exc: Exception) -> str:
    """Describe un fallo de dependencia sin filtrar datos de conexión.

    ``/ready`` es un endpoint sin autenticar, así que no puede devolver el DSN
    ni el mensaje crudo del driver (que incluye host y puerto). Pero devolver
    solo el tipo de excepción convierte cada incidencia en una sesión de
    depuración a ciegas, así que se añade una pista de la causa reconocida.
    """
    mensaje = str(exc).lower()
    for patron, pista in _PISTAS_DE_ERROR:
        if patron in mensaje:
            return f"error: {type(exc).__name__} ({pista})"
    return f"error: {type(exc).__name__}"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Crea la aplicación (factory: facilita tests con dependency_overrides)."""
    settings = settings or get_settings()
    # Antes de construir nada: en producción, un grupo opcional ausente es un
    # fallo de arranque (ver api/extras.py), no un aviso enterrado en el log.
    ensure_extras(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if settings.preload_models:
            # En un hilo: la carga es síncrona y larga, y aunque aún no hay
            # tráfico, no conviene bloquear el bucle de eventos del arranque.
            logger.info("Precargando modelos de embeddings y reranker...")
            with observe_span("preload_models"):
                await run_in_threadpool(deps.preload_models, settings)
            logger.info("Modelos precargados")
        yield

    app = FastAPI(
        title="NormaRAG API",
        version=__version__,
        description="RAG normativo con búsqueda híbrida (Qdrant), reranking y citas verificables",
        lifespan=lifespan,
        # La documentación interactiva describe la superficie completa de la API,
        # /admin incluido: conviene poder apagarla en un despliegue público.
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    # Cuota por IP para los endpoints anónimos que disparan inferencia.
    ratelimit.install(app, settings)
    # Caché exacta de respuestas de /ask (no aplica al streaming).
    answer_cache = AnswerCache(settings)

    if settings.metrics_enabled and setup_metrics():

        @app.get("/metrics", include_in_schema=False)
        def metrics() -> Response:
            """Métricas en formato Prometheus (solo con el grupo 'obs')."""
            from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

            return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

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
    def ready(
        response: Response,
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> ReadyResponse:
        """Readiness: comprueba de verdad que el servicio puede atender.

        ``/health`` devolvía "ok" sin mirar nada, así que el smoke test del
        despliegue daba verde contra un servicio incapaz de responder (Qdrant
        caído, colección inexistente, registro inaccesible).

        Si no está listo responde 503 con el mismo cuerpo: el HEALTHCHECK de la
        imagen y el smoke test usan ``curl -f``, que con un 200 daba por sano un
        servicio con ``ready: false``.
        """
        checks: dict[str, str] = {}

        try:
            from normarag.indexing.collection import get_client

            client = get_client(settings)
            exists = client.collection_exists(settings.qdrant_collection)
            checks["qdrant"] = "ok" if exists else "colección ausente"
        except Exception as exc:  # noqa: BLE001 - el detalle va al cuerpo
            checks["qdrant"] = _describe_check_error(exc)

        try:
            from normarag.ingestion.registry import IngestionRegistry

            IngestionRegistry(settings.postgres_dsn).counts_by_status()
            checks["registro"] = "ok"
        except Exception as exc:  # noqa: BLE001
            checks["registro"] = _describe_check_error(exc)

        listo = all(v == "ok" for v in checks.values())
        if not listo:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadyResponse(ready=listo, version=__version__, checks=checks)

    @app.post("/search", response_model=SearchResponse)
    def search(
        body: SearchRequest,
        retriever: Annotated[RetrieverLike, Depends(get_retriever)],
    ) -> SearchResponse:
        """Búsqueda híbrida: devuelve los chunks más relevantes con sus scores."""
        filters = body.filters.to_retrieval_filters() if body.filters else None
        chunks, reranked = retriever.search(body.query, top_k=body.top_k, filters=filters)
        # No se registra la consulta: es contenido del usuario y puede ser
        # sensible (un ciudadano preguntando por su propia situación jurídica).
        trace_event("search", {"n_results": len(chunks), "reranked": reranked})
        return SearchResponse(
            query=body.query, reranked=reranked, chunks=[_to_chunk_result(c) for c in chunks]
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
            trace_event("ask_cache_hit", {})
            return AskResponse(**cacheada)
        with observe_span("retrieval"):
            chunks, reranked = retriever.search(
                body.question, top_k=body.top_k, filters=filters, expand_parents=True
            )
        if not is_grounded(chunks, settings, reranked=reranked):
            trace_event("ask_no_evidence", {"n_results": len(chunks)})
            return AskResponse(
                answer=NO_EVIDENCE_ANSWER,
                grounded=False,
                citations=[],
                chunks=[_to_chunk_result(c) for c in chunks],
                model=settings.llm_model,
            )
        with observe_span("generation"):
            answer = generator.answer(body.question, chunks)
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
        citations = [
            CitationModel(
                doc_id=c.doc_id,
                articulo=c.articulo,
                url_oficial=c.url_oficial,
                verificada=c.verificada,
            )
            for c in extract_and_verify(answer, chunks)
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
        chunks, reranked = await run_in_threadpool(
            partial(
                retriever.search,
                body.question,
                top_k=body.top_k,
                filters=filters,
                expand_parents=True,
            )
        )

        async def event_stream() -> AsyncIterator[str]:
            if not is_grounded(chunks, settings, reranked=reranked):
                yield _sse({"delta": NO_EVIDENCE_ANSWER})
                yield _sse({"event": "done", "grounded": False, "citations": []})
                return
            collected: list[str] = []
            try:
                async for token in generator.stream_answer(body.question, chunks):
                    collected.append(token)
                    yield _sse({"delta": token})
            except Exception:
                # La respuesta ya salió con 200 y las cabeceras están enviadas:
                # no se puede cambiar el código de estado, solo avisar en banda.
                logger.exception("Fallo durante el streaming de la respuesta")
                yield _sse(
                    {
                        "event": "error",
                        "detail": "La generación se interrumpió; la respuesta está incompleta.",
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
                for c in extract_and_verify("".join(collected), chunks)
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
        trace_event("admin_ingest", {"source": body.source, "enqueue": body.enqueue})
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
