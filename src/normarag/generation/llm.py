"""Cliente LLM configurable vía LiteLLM (por defecto, Ollama qwen3:8b).

La abstracción de proveedor permite conmutar entre el Ollama del host en dev y
un proveedor API en producción cambiando ``NORMARAG_LLM_MODEL`` y
``NORMARAG_LLM_API_BASE`` (sin tocar código).

TODO(jairo): caché semántica de respuestas frecuentes en Redis (clave por
embedding de la consulta normalizada) delante de este cliente.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Sequence

from normarag.config import Settings
from normarag.generation.context import assemble_context
from normarag.generation.prompts import build_messages
from normarag.retrieval.hybrid import RetrievedChunk

logger = logging.getLogger("normarag.generation.llm")


class LLMClient:
    """Envoltorio fino sobre litellm.completion/acompletion."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def _kwargs(self) -> dict[str, object]:
        """Argumentos comunes de LiteLLM.

        El ``timeout`` explícito es imprescindible: el valor por defecto de
        LiteLLM es del orden de miles de segundos, así que un backend colgado
        —acepta la conexión y deja de responder— retiene la petición
        indefinidamente. En ``/ask`` eso inmoviliza un hilo del threadpool
        (unas decenas en total) y en ``/ask/stream`` acumula tareas del bucle de
        eventos que no terminan nunca: bastan unas pocas para dejar inservible
        toda la API, incluidos los endpoints que no dependen del LLM.

        ``num_retries`` se mantiene bajo a propósito: reintentar contra un
        backend ya saturado multiplica el tiempo de retención por intento.
        """
        kwargs: dict[str, object] = {
            "model": self._settings.llm_model,
            "temperature": self._settings.llm_temperature,
            "max_tokens": self._settings.llm_max_tokens,
            "timeout": self._settings.llm_timeout,
            "num_retries": self._settings.llm_num_retries,
        }
        if self._settings.llm_api_base:
            kwargs["api_base"] = self._settings.llm_api_base
        if self._settings.llm_api_key:
            kwargs["api_key"] = self._settings.llm_api_key
        return kwargs

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Completado síncrono. Import de litellm perezoso (arranque rápido)."""
        import litellm

        response = litellm.completion(messages=messages, **self._kwargs())
        content = response.choices[0].message.content  # type: ignore[union-attr]
        return content or ""

    async def astream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        """Completado en streaming (tokens incrementales).

        ``stream_timeout`` acota el hueco **entre tokens**: un backend que acepta
        la conexión y deja de emitir a mitad de la respuesta cuelga el ``async
        for`` indefinidamente, y el ``timeout`` normal no lo cubre porque la
        petición inicial sí respondió.
        """
        import litellm

        kwargs = self._kwargs()
        kwargs["stream_timeout"] = self._settings.llm_stream_timeout
        response = await litellm.acompletion(messages=messages, stream=True, **kwargs)
        async for part in response:  # type: ignore[union-attr]
            choices = getattr(part, "choices", None)
            if not choices:
                # Algunos proveedores emiten fragmentos de control sin choices.
                continue
            delta = getattr(choices[0].delta, "content", None)
            if delta:
                yield delta


class AnswerGenerator:
    """Genera respuestas fundamentadas a partir de los chunks recuperados."""

    def __init__(self, settings: Settings, llm: LLMClient | None = None) -> None:
        self._settings = settings
        self._llm = llm or LLMClient(settings)

    def _messages(self, question: str, chunks: Sequence[RetrievedChunk]) -> list[dict[str, str]]:
        context = assemble_context(chunks, self._settings.context_token_budget)
        return build_messages(question, context)

    def answer(self, question: str, chunks: Sequence[RetrievedChunk]) -> str:
        """Respuesta completa (no streaming)."""
        return self._llm.complete(self._messages(question, chunks))

    async def stream_answer(
        self, question: str, chunks: Sequence[RetrievedChunk]
    ) -> AsyncIterator[str]:
        """Respuesta en streaming token a token (para SSE)."""
        async for token in self._llm.astream(self._messages(question, chunks)):
            yield token
