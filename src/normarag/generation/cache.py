"""Caché de respuestas de /ask en Redis.

La generación es, con diferencia, la etapa más cara (segundos de LLM por
consulta), y las preguntas de los usuarios se repiten: cachear la respuesta
completa es la mayor reducción de coste y latencia disponible.

Dos decisiones deliberadas:

* **Coincidencia exacta, no semántica.** Una caché semántica (por similitud de
  embeddings) puede servir la respuesta de una pregunta *parecida pero
  distinta* — "¿plazo para recurrir en alzada?" contra "¿plazo para recurrir en
  reposición?" se parecen mucho y tienen respuestas incompatibles. En un
  asistente jurídico ese fallo es inaceptable, así que la clave es el HMAC de
  la pregunta normalizada (más los parámetros que cambian la respuesta). Menos
  aciertos de caché a cambio de cero respuestas equivocadas por colisión.
* **Clave con secreto.** El HMAC usa ``NORMARAG_TELEMETRY_HASH_KEY``, la
  clave de las huellas de la telemetría: con un sha256 sin clave, quien leyera
  las claves de Redis podía confirmar por diccionario qué se había preguntado
  («despido de <nombre>»). Cambiar la clave invalida la caché (las entradas
  anteriores ya no se encuentran y caducan con su TTL); sin clave configurada,
  cada proceso usa una aleatoria y la caché solo vale dentro de él.
* **TTL corto por defecto (24 h).** El corpus cambia a diario con la ingesta
  programada; una respuesta cacheada no debe sobrevivir a la norma que cita.

Redis ya está en el stack (cola RQ), así que no hay dependencia nueva. Si no
responde, la caché degrada a no-op: nunca es motivo para no responder. La
conexión se reintenta pasado ``RECONNECT_COOLDOWN_SECONDS``: un corte de Redis
en la primera consulta no puede dejar la caché apagada hasta el siguiente
reinicio de la API.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from normarag import privacy
from normarag.config import Settings

logger = logging.getLogger("normarag.generation.cache")

#: Segundos sin volver a intentar conectar tras un fallo de conexión. Evita
#: pagar el timeout de conexión (1 s) en cada consulta mientras Redis sigue
#: caído, sin renunciar a la caché para siempre.
RECONNECT_COOLDOWN_SECONDS = 30.0


def cache_key(question: str, settings: Settings, extras: str = "") -> str:
    """Clave estable de la respuesta a una pregunta con la configuración actual.

    Incluye todo lo que cambia la respuesta: el modelo, el top_k y los filtros
    (``extras``). La pregunta se normaliza (espacios, mayúsculas) para que
    variantes triviales compartan entrada. Es un HMAC con la clave de las
    huellas (:func:`normarag.privacy.keyed_digest`): cambiarla invalida la caché.
    """
    normalizada = " ".join(question.split()).lower()
    material = "|".join(
        (normalizada, settings.llm_model, str(settings.top_k), extras)
    )
    return "normarag:ask:" + privacy.keyed_digest(
        material.encode("utf-8", errors="surrogatepass")
    )


def _cached_texts(question: str, respuesta: dict[str, Any]) -> list[str]:
    """Los textos de una respuesta cacheada que no pueden salir en un log."""
    chunks = respuesta.get("chunks") or []
    return [
        question,
        str(respuesta.get("answer", "")),
        *(str(c.get("texto", "")) for c in chunks if isinstance(c, dict)),
    ]


class AnswerCache:
    """Caché exacta de respuestas con degradación a no-op sin Redis."""

    def __init__(
        self, settings: Settings, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._settings = settings
        self._client: Any = None
        self._unavailable = False
        self._retry_at = 0.0
        self._clock = clock
        # Serializa el sondeo de conexión: sin él, varios hilos de /ask podían
        # sondear Redis a la vez, crear clientes que compiten y un fallo tardío
        # podía sobrescribir con ``None`` un cliente ya válido.
        self._connect_lock = threading.Lock()

    def _redis(self) -> Any | None:
        if not self._settings.answer_cache_enabled:
            return None
        client = self._client
        if client is not None:
            return client
        if self._unavailable and self._clock() < self._retry_at:
            return None
        # Single-flight: solo un hilo sondea; el resto trata la caché como no
        # disponible en vez de esperar (la caché nunca debe añadir latencia).
        if not self._connect_lock.acquire(blocking=False):
            return None
        try:
            if self._client is not None:
                return self._client
            if self._unavailable and self._clock() < self._retry_at:
                return None
            try:
                import redis

                candidate = redis.Redis.from_url(
                    self._settings.redis_url,
                    socket_connect_timeout=1,
                    socket_timeout=1,
                )
                candidate.ping()
            except Exception:
                # Redis caído o inaccesible: la caché no puede ser motivo de
                # fallo ni de latencia extra (timeouts de 1 s).
                self._unavailable = True
                self._retry_at = self._clock() + RECONNECT_COOLDOWN_SECONDS
                logger.warning(
                    "Caché de respuestas no disponible (Redis no responde); "
                    "se genera sin caché y se reintenta en %.0f s",
                    RECONNECT_COOLDOWN_SECONDS,
                )
                return None
            self._client = candidate
            self._unavailable = False
            return candidate
        finally:
            self._connect_lock.release()

    def get(self, question: str, extras: str = "") -> dict[str, Any] | None:
        """Respuesta cacheada para la pregunta, o ``None``."""
        client = self._redis()
        if client is None:
            return None
        try:
            raw = client.get(cache_key(question, self._settings, extras))
            if raw is None:
                return None
            data = json.loads(raw)
            logger.debug("Acierto de caché de respuesta")
            return dict(data)
        except Exception as exc:  # noqa: BLE001 - la caché nunca impide responder
            # El error del cliente de Redis puede repetir la orden (GET clave) y
            # uno de deserialización, el valor guardado: la traza va saneada.
            privacy.log_exception(
                logger,
                "Fallo leyendo la caché; se genera sin caché",
                exc,
                level=logging.WARNING,
                secrets=[question],
            )
            return None

    def set(self, question: str, respuesta: dict[str, Any], extras: str = "") -> None:
        """Guarda la respuesta con el TTL configurado. Nunca propaga fallos."""
        client = self._redis()
        if client is None:
            return
        try:
            client.setex(
                cache_key(question, self._settings, extras),
                self._settings.answer_cache_ttl_seconds,
                json.dumps(respuesta, ensure_ascii=False),
            )
        except Exception as exc:  # noqa: BLE001 - la caché nunca impide responder
            # El error puede repetir la orden (SETEX clave valor): el valor es la
            # respuesta, con la pregunta y los fragmentos.
            privacy.log_exception(
                logger,
                "Fallo escribiendo la caché",
                exc,
                level=logging.WARNING,
                secrets=_cached_texts(question, respuesta),
            )
