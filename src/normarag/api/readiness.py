"""Sonda de disponibilidad de ``/ready``: recursos compartidos y caché corta.

``/ready`` lo consultan el HEALTHCHECK de la imagen (cada 30 s), el smoke test
del despliegue (cada 5 s) y cualquier orquestador que se ponga delante. La
versión anterior construía en **cada llamada** un ``IngestionRegistry``
(``create_engine`` + ``create_all``) y un ``QdrantClient`` nuevos, y no cerraba
ninguno de los dos: un pool de conexiones y un cliente HTTP por sondeo, que
quedaban a merced del recolector de basura. La sonda vive ahora en
``app.state``, crea el motor y el cliente una sola vez (perezosamente: arrancar
la API no exige tener los servicios) y los cierra en el apagado.

La caché de pocos segundos (``NORMARAG_READY_CACHE_TTL_SECONDS``) hace que
varios sondeos seguidos cuesten un solo viaje a Postgres y a Qdrant; y con el
cerrojo, dos sondeos simultáneos no lanzan dos comprobaciones (*single
flight*). Se cachea también el resultado negativo: tras recuperarse una
dependencia, ``/ready`` tarda como mucho un TTL en volver a verde, que es un
precio razonable por no martillear una dependencia que ya está sufriendo.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from sqlalchemy import create_engine, text

from normarag import privacy
from normarag.config import Settings

logger = logging.getLogger("normarag.api.readiness")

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


def describe_check_error(exc: Exception) -> str:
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


class ReadinessProbe:
    """Comprueba Qdrant y el registro con recursos compartidos y caché corta."""

    def __init__(
        self,
        settings: Settings,
        *,
        ttl_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._ttl = max(0.0, ttl_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._engine: Any = None
        self._client: Any = None
        self._cached: tuple[float, bool, dict[str, str]] | None = None

    # -- recursos compartidos (perezosos) ------------------------------------

    def _qdrant(self) -> Any:
        if self._client is None:
            # Se resuelve en cada arranque del recurso, no al importar: es el
            # mismo constructor que usa el retriever (y el que doblan los tests).
            from normarag.indexing import collection

            self._client = collection.get_client(self._settings)
        return self._client

    def _registry_engine(self) -> Any:
        if self._engine is None:
            # Sin create_all: la sonda pregunta si el registro responde, no
            # crea el esquema (eso es cosa del pipeline de ingesta).
            self._engine = create_engine(
                self._settings.postgres_dsn, future=True, pool_pre_ping=True
            )
        return self._engine

    # -- comprobaciones ------------------------------------------------------

    def _check_qdrant(self) -> str:
        try:
            exists = self._qdrant().collection_exists(self._settings.qdrant_collection)
        except Exception as exc:  # noqa: BLE001 - el detalle va al cuerpo
            return describe_check_error(exc)
        return "ok" if exists else "colección ausente"

    def _check_registry(self) -> str:
        try:
            with self._registry_engine().connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception as exc:  # noqa: BLE001
            return describe_check_error(exc)
        return "ok"

    def check(self) -> tuple[bool, dict[str, str]]:
        """Devuelve ``(listo, comprobaciones)``, de caché si el TTL no venció.

        El cerrojo cubre la comprobación entera: N sondeos simultáneos en frío
        producen una sola ronda contra las dependencias y comparten resultado.
        """
        with self._lock:
            ahora = self._clock()
            if self._cached is not None and ahora - self._cached[0] < self._ttl:
                _, listo, checks = self._cached
                return listo, dict(checks)
            checks = {"qdrant": self._check_qdrant(), "registro": self._check_registry()}
            listo = all(v == "ok" for v in checks.values())
            self._cached = (self._clock(), listo, checks)
            return listo, dict(checks)

    def close(self) -> None:
        """Libera el motor y el cliente (apagado de la aplicación)."""
        with self._lock:
            engine, client = self._engine, self._client
            self._engine = self._client = None
            self._cached = None
        for recurso, cerrar in ((engine, "dispose"), (client, "close")):
            if recurso is None:
                continue
            try:
                getattr(recurso, cerrar)()
            except Exception as exc:  # noqa: BLE001 - cerrar no debe romper el apagado
                privacy.log_exception(
                    logger, "Fallo al cerrar el recurso de la sonda", exc, level=logging.DEBUG
                )
