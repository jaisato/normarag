"""Dependencias inyectables de la API (fáciles de sobrescribir en tests).

Los tests usan ``app.dependency_overrides[get_retriever] = ...`` con dobles;
por eso las dependencias devuelven protocolos y no clases concretas, y la
construcción real es perezosa (no exige Qdrant/LLM para importar la app).
"""

from __future__ import annotations

import secrets
import threading
from typing import Annotated, Any, Protocol

from fastapi import Depends, Header, HTTPException, status

from normarag.config import Settings, get_settings
from normarag.retrieval.filters import RetrievalFilters
from normarag.retrieval.hybrid import RetrievedChunk


class RetrieverLike(Protocol):
    """Contrato mínimo del retriever usado por la API."""

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: RetrievalFilters | None = None,
        expand_parents: bool = False,
    ) -> tuple[list[RetrievedChunk], bool]: ...


class GeneratorLike(Protocol):
    """Contrato mínimo del generador usado por la API."""

    def answer(self, question: str, chunks: Any) -> str: ...

    def stream_answer(self, question: str, chunks: Any) -> Any: ...


class IngestRunnerLike(Protocol):
    """Contrato del ejecutor de ingestas (en proceso o encolado en RQ)."""

    def run(
        self, source: str, date_iso: str | None, query: str | None, max_docs: int | None
    ) -> None: ...

    def enqueue(
        self, source: str, date_iso: str | None, query: str | None, max_docs: int | None
    ) -> str: ...


class DefaultIngestRunner:
    """Implementación real: pipeline síncrono o encolado RQ."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def run(
        self, source: str, date_iso: str | None, query: str | None, max_docs: int | None
    ) -> None:
        from normarag.ingestion.pipeline import run_ingest_sync

        run_ingest_sync(
            source, date_iso, query=query, max_docs=max_docs, settings=self._settings
        )

    def enqueue(
        self, source: str, date_iso: str | None, query: str | None, max_docs: int | None
    ) -> str:
        from normarag.ingestion.worker import enqueue_ingest

        return enqueue_ingest(source, date_iso=date_iso, query=query, max_docs=max_docs)


_retriever_singleton: Any = None
_generator_singleton: Any = None
#: Los endpoints síncronos se atienden en el threadpool de AnyIO, así que varios
#: hilos pueden entrar a la vez en la construcción perezosa. Sin cerrojo, dos
#: peticiones simultáneas en frío construían dos retrievers y cargaban los
#: modelos (varios GB) por duplicado.
_singleton_lock = threading.Lock()


def get_retriever(settings: Annotated[Settings, Depends(get_settings)]) -> RetrieverLike:
    """Retriever híbrido real (singleton perezoso a nivel de proceso)."""
    global _retriever_singleton
    if _retriever_singleton is None:
        with _singleton_lock:
            if _retriever_singleton is None:  # doble comprobación bajo cerrojo
                from normarag.retrieval.hybrid import HybridRetriever

                _retriever_singleton = HybridRetriever(settings)
    return _retriever_singleton


def get_generator(settings: Annotated[Settings, Depends(get_settings)]) -> GeneratorLike:
    """Generador de respuestas real (singleton perezoso a nivel de proceso)."""
    global _generator_singleton
    if _generator_singleton is None:
        with _singleton_lock:
            if _generator_singleton is None:
                from normarag.generation.llm import AnswerGenerator

                _generator_singleton = AnswerGenerator(settings)
    return _generator_singleton


def preload_models(settings: Settings) -> None:
    """Construye el retriever singleton y carga sus modelos (arranque).

    Es la misma instancia que servirán después las peticiones: no se carga
    nada dos veces. Un fallo aquí sube y aborta el arranque a propósito: es
    preferible a un proceso que acepta tráfico y responde 500 a la primera
    consulta.
    """
    retriever = get_retriever(settings)
    warm = getattr(retriever, "warmup", None)
    if callable(warm):
        warm()


def reset_singletons() -> None:
    """Descarta los singletons de proceso (aislamiento entre tests)."""
    global _retriever_singleton, _generator_singleton
    with _singleton_lock:
        _retriever_singleton = None
        _generator_singleton = None


def get_ingest_runner(settings: Annotated[Settings, Depends(get_settings)]) -> IngestRunnerLike:
    """Ejecutor de ingestas (nueva instancia; sin estado)."""
    return DefaultIngestRunner(settings)


def _api_key_matches(received: str, expected: str) -> bool:
    """Compara la cabecera recibida con la clave configurada, como bytes.

    ``compare_digest`` con dos ``str`` lanza ``TypeError`` si alguno no es ASCII:
    una cabecera con un byte no ASCII (Starlette las decodifica como latin-1)
    acababa en un 500 en vez de un 401, y una clave configurada con una ñ
    rompía todas las peticiones. Los bytes de la cabecera se recuperan con
    latin-1 y se comparan con la clave en UTF-8, que es como la envían curl,
    httpx y los navegadores.
    """
    try:
        raw = received.encode("latin-1")
    except UnicodeEncodeError:  # pragma: no cover - Starlette solo produce latin-1
        return False
    return secrets.compare_digest(raw, expected.encode("utf-8"))


def require_admin_key(
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    """Protege /admin/*: exige la cabecera X-API-Key igual a la configurada."""
    if not settings.admin_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Endpoint deshabilitado: configura NORMARAG_ADMIN_API_KEY",
        )
    # compare_digest evita filtrar la clave por el tiempo de comparación: `!=`
    # corta en el primer byte distinto y permite adivinarla carácter a carácter.
    if not _api_key_matches(x_api_key or "", settings.admin_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="API key inválida o ausente"
        )
