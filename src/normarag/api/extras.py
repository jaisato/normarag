"""Comprobación de los grupos opcionales que producción no puede perder.

El proyecto instala lo pesado en grupos opcionales y lo importa de forma
perezosa: sin ``slowapi`` la API arranca y solo avisa por log de que no hay
cuota; sin ``sentence-transformers`` el reranker degrada al orden de la fusión;
sin ``prometheus-client`` los hooks de métricas son no-op; sin ``boto3`` el
almacén S3 de crudos falla en el primer guardado. Es la degradación
correcta en desarrollo, y la equivocada en producción: la imagen se construyó
durante meses solo con ``embed-cpu`` y nadie lo notó, porque cada pieza que
faltaba se calló educadamente. El resultado fue una API pública sin limitación
de tasa, sin ``/metrics`` y, sin reranker, con el umbral de evidencia RRF a 0.0
—es decir, sin abstención calibrada: toda consulta llegaba al LLM—.

Con ``NORMARAG_REQUIRE_EXTRAS=true`` (activo en la imagen Docker) una
capacidad que la configuración da por activa y cuyo grupo no está instalado es
un error de arranque, no un aviso. El desarrollo local (``pip install
-e ".[dev]"``) no lo activa y conserva la degradación elegante.

El OCR no se comprueba aquí: la API no reconoce documentos, y exigirle el
binario de Tesseract la tumbaba por una capacidad que no usa. Lo comprueba el
worker al arrancar (``ingestion/worker.py``), idioma incluido.
"""

from __future__ import annotations

import importlib.util
import logging

from normarag.config import Settings

logger = logging.getLogger("normarag.api.extras")


def _importable(module: str) -> bool:
    """``True`` si el módulo de primer nivel está instalado (sin importarlo)."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def missing_extras(settings: Settings) -> list[str]:
    """Grupos opcionales que la configuración exige y no están instalados.

    Cada entrada nombra el grupo de ``pyproject.toml``, el paquete que aporta y
    el ajuste que lo hace necesario, para que el mensaje de error sea la
    solución: o se instala el grupo, o se desactiva la capacidad a propósito.
    """
    faltan: list[str] = []
    if settings.rate_limit_enabled and not _importable("slowapi"):
        faltan.append("ratelimit (slowapi) <- NORMARAG_RATE_LIMIT_ENABLED=true")
    if settings.metrics_enabled and not _importable("prometheus_client"):
        faltan.append("obs (prometheus-client) <- NORMARAG_METRICS_ENABLED=true")
    if settings.tracing_enabled and not (
        _importable("opentelemetry.sdk")
        and _importable("opentelemetry.exporter.otlp.proto.http")
    ):
        faltan.append(
            "otel (opentelemetry-sdk, opentelemetry-exporter-otlp-proto-http) "
            "<- NORMARAG_TRACING_ENABLED=true"
        )
    if settings.rerank_enabled and not (
        _importable("sentence_transformers") or _importable("FlagEmbedding")
    ):
        faltan.append("rerank (sentence-transformers) <- NORMARAG_RERANK_ENABLED=true")
    if settings.embedding_backend == "fastembed" and not _importable("fastembed"):
        faltan.append("embed-cpu (fastembed) <- NORMARAG_EMBEDDING_BACKEND=fastembed")
    elif settings.embedding_backend == "bge_m3" and not _importable("FlagEmbedding"):
        faltan.append("embed-gpu (FlagEmbedding) <- NORMARAG_EMBEDDING_BACKEND=bge_m3")
    # El almacén de crudos lo escribe el worker, pero la imagen es la misma que
    # la de la API y compose les pasa el mismo backend: si aquí falta boto3,
    # allí también, y mejor saberlo en el arranque que en el primer guardado.
    # boto3 llega hoy además con litellm; el grupo "s3" lo declara a propósito.
    if settings.raw_store_backend == "s3" and not _importable("boto3"):
        faltan.append("s3 (boto3) <- NORMARAG_RAW_STORE_BACKEND=s3")
    return faltan


def ensure_extras(settings: Settings) -> None:
    """Falla el arranque si falta un grupo exigido (solo con ``require_extras``).

    Raises:
        RuntimeError: con la lista completa de lo que falta, no solo el primero.
    """
    if not settings.require_extras:
        return
    faltan = missing_extras(settings)
    if faltan:
        raise RuntimeError(
            "Faltan grupos opcionales que la configuración da por instalados "
            "(NORMARAG_REQUIRE_EXTRAS=true): "
            + "; ".join(faltan)
            + ". Construye la imagen con EXTRAS=embed-cpu,ratelimit,obs,rerank,s3 (más "
            "otel si activas las trazas) o desactiva la capacidad correspondiente de "
            "forma explícita."
        )
    logger.info("Grupos opcionales exigidos por la configuración: todos presentes")
