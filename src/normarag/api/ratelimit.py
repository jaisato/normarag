"""Limitación de tasa opcional para los endpoints públicos.

``/search`` y ``/ask`` son anónimos y disparan inferencia (embeddings, reranker y
LLM). Sin cuota, un cliente puede agotar el presupuesto del proveedor o dejar el
servicio inservible con un bucle trivial.

Sigue el mismo patrón que el resto del proyecto: la dependencia vive en un grupo
opcional (``ratelimit``) y se importa de forma perezosa. Si no está instalada, la
API arranca igual, avisa una vez por log y no limita nada — degradación elegante,
no un fallo de arranque.
"""

from __future__ import annotations

import logging
from typing import Any

from normarag.config import Settings

logger = logging.getLogger("normarag.api.ratelimit")

_limiter: Any = None
_unavailable = False


def build_limiter(settings: Settings) -> Any | None:
    """Crea el limitador si está habilitado y la dependencia disponible."""
    global _limiter, _unavailable
    if not settings.rate_limit_enabled or _unavailable:
        return None
    if _limiter is not None:
        return _limiter
    try:
        # Import perezoso: grupo opcional "ratelimit".
        from slowapi import Limiter
        from slowapi.util import get_remote_address
    except ImportError:
        _unavailable = True
        logger.warning(
            "Limitación de tasa no disponible (instala el grupo 'ratelimit'); "
            "los endpoints públicos quedan sin cuota"
        )
        return None
    _limiter = Limiter(key_func=get_remote_address, default_limits=[settings.rate_limit])
    logger.info("Limitación de tasa activa: %s por IP", settings.rate_limit)
    return _limiter


def install(app: Any, settings: Settings) -> None:
    """Engancha el limitador a la aplicación, si procede."""
    limiter = build_limiter(settings)
    if limiter is None:
        return
    from slowapi import _rate_limit_exceeded_handler
    from slowapi.errors import RateLimitExceeded
    from slowapi.middleware import SlowAPIMiddleware

    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(SlowAPIMiddleware)


def exempt(*endpoints: Any) -> None:
    """Saca de la cuota los endpoints que no disparan inferencia.

    El limitador se instala con ``default_limits``, que el middleware aplica a
    **todas** las rutas: ``/health``, ``/ready`` y ``/metrics`` consumían la misma
    cuota por IP que ``/ask``. Esos sondeos llegan siempre desde la misma IP (el
    HEALTHCHECK y el smoke test desde loopback, Prometheus desde la suya, o todos
    desde la del proxy si ``FORWARDED_ALLOW_IPS`` no lo cubre), así que agotaban
    la cuota y ``/ready`` respondía 429: el contenedor pasaba a ``unhealthy`` y el
    despliegue hacía rollback de una API sana.
    """
    if _limiter is None:
        return
    for endpoint in endpoints:
        _limiter.exempt(endpoint)


def reset() -> None:
    """Descarta el limitador cacheado (aislamiento entre tests)."""
    global _limiter, _unavailable
    _limiter = None
    _unavailable = False
