"""Configuración central de NormaRAG con pydantic-settings.

Todas las variables se leen del entorno con prefijo ``NORMARAG_`` (o de un
fichero ``.env`` en el directorio de trabajo). Ver ``.env.example`` para la
descripción completa de cada variable.
"""

from __future__ import annotations

import logging
import os
import warnings
from collections.abc import Collection, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, DotEnvSettingsSource, SettingsConfigDict
from pydantic_settings.sources import ENV_FILE_SENTINEL

logger = logging.getLogger("normarag.config")

#: Idiomas de Tesseract unidos por "+" ("spa", "spa+eng", "script/Latin"). Van
#: como argumento al binario: nada que empiece por guion ni rutas con "..".
_OCR_LANGUAGE = r"[A-Za-z0-9_]+(?:/[A-Za-z0-9_]+)?"
_OCR_LANGUAGES_PATTERN = rf"^{_OCR_LANGUAGE}(?:\+{_OCR_LANGUAGE})*$"

#: Ajustes del almacén S3 de los crudos que cambiaron de nombre: el de antes
#: (``minio_*``, variables ``NORMARAG_MINIO_*``) y el neutro que lo sustituye.
#: Valían ya para cualquier S3 compatible; el nombre venía del servicio MinIO
#: del stack, que es RustFS desde el ADR 0004.
RENAMED_S3_SETTINGS: dict[str, str] = {
    "minio_endpoint": "s3_endpoint",
    "minio_access_key": "s3_access_key",
    "minio_secret_key": "s3_secret_key",
    "minio_bucket": "s3_bucket",
}

#: Avisos de configuración obsoleta ya escritos por este proceso: uno por
#: proceso, no uno por cada ``Settings()`` (cada job de ingesta crea el suyo).
_deprecations_logged: set[str] = set()


def _log_deprecation(message: str) -> None:
    """Escribe en el log un aviso de configuración obsoleta, una vez por proceso.

    Por ``logging`` y no por ``warnings``: lo lee quien opera el despliegue, y
    los avisos de Python llegan al log sin su mensaje
    (``observability.WarningsPrivacyFilter``).
    """
    if message not in _deprecations_logged:
        _deprecations_logged.add(message)
        logger.warning(message)


def _s3_variable_pairs() -> list[tuple[str, str]]:
    """(``NORMARAG_S3_*``, ``NORMARAG_MINIO_*``) de cada ajuste renombrado."""
    pares = []
    for nuevo_campo in RENAMED_S3_SETTINGS.values():
        sufijo = nuevo_campo.removeprefix("s3_").upper()
        pares.append((f"NORMARAG_S3_{sufijo}", f"NORMARAG_MINIO_{sufijo}"))
    return pares


def _log_s3_env_conflicts(entorno: Mapping[str, str]) -> None:
    """Avisa si una ``NORMARAG_MINIO_*`` del entorno choca con su ``NORMARAG_S3_*``.

    Con las dos en el entorno manda la nueva, y la antigua se ignora sin error.
    Le pasa, por ejemplo, a un ``compose.override.yaml`` o a un ``docker compose
    run -e`` que aún configuran los contenedores con los nombres de antes:
    compose ya pasa las ``NORMARAG_S3_*``. El aviso nombra las variables, nunca
    sus valores (una es la clave secreta).
    """
    for nueva, antigua in _s3_variable_pairs():
        if nueva in entorno and antigua in entorno and entorno[nueva] != entorno[antigua]:
            _log_deprecation(
                f"{antigua} y {nueva} tienen valores distintos en el entorno: se usa "
                f"{nueva} y {antigua} se ignora. Si la antigua viene de un "
                f"compose.override.yaml o de un `docker compose run -e`, renómbrala a "
                f"{nueva} (compose ya pasa las NORMARAG_S3_*)."
            )


def _log_s3_legacy_names(entorno: Collection[str], fichero: Collection[str]) -> None:
    """Avisa de cada ``NORMARAG_MINIO_*`` en uso sin su ``NORMARAG_S3_*``.

    Es el aviso que permitirá retirar los alias algún día: sin él, un
    despliegue podía seguir con los nombres de antes sin enterarse. Se avisa
    cuando la antigua es la que manda: está en el entorno sin la nueva (el
    entorno pesa más que el ``.env``, esté donde esté la nueva), o está en el
    ``.env`` y la nueva no está ni ahí ni en el entorno. Con las dos en la
    misma fuente manda la nueva, así que no hay nada que avisar (y, si
    difieren en el entorno, ya lo dice :func:`_log_s3_env_conflicts`). Una vez
    por proceso y por variable, y nunca con los valores.
    """
    for nueva, antigua in _s3_variable_pairs():
        if antigua in entorno and nueva not in entorno:
            fuente = "en el entorno"
        elif antigua in fichero and nueva not in fichero and nueva not in entorno:
            fuente = "en el fichero .env"
        else:
            continue
        _log_deprecation(
            f"{antigua} ({fuente}) es el nombre antiguo de {nueva}: renómbrala. De momento "
            f"sigue valiendo como alias, pero dejará de leerse en una versión posterior."
        )


def _dotenv_names(
    settings_cls: type[BaseSettings], env_file: Any, encoding: str | None
) -> set[str]:
    """Variables (en mayúsculas) definidas en los ``.env`` que lee ``Settings``.

    Los mismos ficheros y la misma lectura que pydantic-settings
    (:class:`DotEnvSettingsSource`): el ``env_file`` del ``model_config`` salvo
    que ``Settings(_env_file=...)`` diga otra cosa, y ``None`` desactiva el
    fichero. Solo los nombres: los valores no salen de aquí.
    """
    if env_file is None:
        return set()
    fuente = DotEnvSettingsSource(settings_cls, env_file=env_file, env_file_encoding=encoding)
    return {nombre.upper() for nombre in fuente.env_vars}


def _s3_env(suffix: str) -> AliasChoices:
    """Las dos variables de un ajuste S3: ``NORMARAG_S3_*`` y la antigua ``NORMARAG_MINIO_*``.

    Con ``validation_alias``, pydantic-settings no antepone ``env_prefix``: los
    nombres van completos. Si las dos están en la misma fuente (el entorno o el
    ``.env``), manda la nueva aunque esté vacía; entre fuentes, el entorno pesa
    más que el ``.env``, como en cualquier otro ajuste, se llame como se llame.
    """
    return AliasChoices(f"NORMARAG_S3_{suffix}", f"NORMARAG_MINIO_{suffix}")


class Settings(BaseSettings):
    """Ajustes de la aplicación (API, almacenamiento, Qdrant, embeddings, LLM)."""

    model_config = SettingsConfigDict(
        env_prefix="NORMARAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # Settings(s3_bucket=...) por el nombre del campo: los ajustes S3 se leen
        # de dos variables (validation_alias) y, sin esto, como palabra clave
        # solo valdrían esos nombres de variable.
        populate_by_name=True,
    )

    def __init__(self, **values: Any) -> None:
        # Settings(minio_bucket=...), con los nombres de antes: siguen valiendo,
        # con un DeprecationWarning. Con extra="ignore", pydantic los descartaría
        # sin decir nada y el almacén usaría el bucket, el endpoint o las
        # credenciales por defecto. Si llegan los dos nombres, manda el nuevo.
        for old, new in RENAMED_S3_SETTINGS.items():
            if old in values:
                warnings.warn(
                    f"Settings({old}=...) está obsoleto: usa {new}=...",
                    DeprecationWarning,
                    stacklevel=2,
                )
                values.setdefault(new, values.pop(old))
        super().__init__(**values)
        entorno = {nombre.upper(): valor for nombre, valor in os.environ.items()}
        _log_s3_env_conflicts(entorno)
        _log_s3_legacy_names(
            entorno,
            _dotenv_names(
                type(self),
                values.get("_env_file", ENV_FILE_SENTINEL),
                values.get("_env_file_encoding"),
            ),
        )

    # --- API ---------------------------------------------------------------
    api_title: str = "NormaRAG API"
    api_version: str = "0.1.0"
    #: Clave del endpoint /admin/ingest. Vacía => endpoint deshabilitado (503).
    admin_api_key: str = ""
    #: Limitación de tasa de los endpoints públicos (grupo opcional "ratelimit").
    #: Sin la dependencia instalada se avisa por log y no se limita nada.
    rate_limit_enabled: bool = True
    rate_limit: str = "30/minute"
    #: Expone /docs, /redoc y /openapi.json. Conviene desactivarlo en producción.
    docs_enabled: bool = True
    #: Expone /metrics en formato Prometheus (grupo opcional "obs"). Sin la
    #: dependencia instalada, los hooks siguen siendo no-op.
    metrics_enabled: bool = True
    #: Exporta trazas OpenTelemetry de la API por OTLP/HTTP (grupo opcional
    #: "otel"). El destino se configura con las variables estándar
    #: (OTEL_EXPORTER_OTLP_ENDPOINT, OTEL_EXPORTER_OTLP_HEADERS...). Apagado
    #: por defecto: sin un colector que las reciba solo serían reintentos de
    #: exportación en el log.
    tracing_enabled: bool = False
    #: Añade a trazas y logs el texto de consultas, respuestas y fragmentos y las
    #: rutas de los ficheros locales, truncado y con la PII básica redactada
    #: (emails, teléfonos, DNI/NIE, IBAN). Solo para depurar: NO es apto para
    #: producción, porque la redacción por patrones no reconoce nombres,
    #: direcciones ni nada que no tenga una forma fija.
    telemetry_capture_content: bool = False
    #: Clave del HMAC de las huellas y los seudónimos de la telemetría (huella de
    #: la consulta, ``local:<hex>``, ``ruta:<hex>``). La misma en la API, el
    #: worker, el planificador y el CLI, para que casen; ``make secrets`` la
    #: genera. Sin ella, cada proceso usa una aleatoria (y avisa al arrancar).
    telemetry_hash_key: str = Field(default="", repr=False)
    #: Permite ejecutar la ingesta dentro del proceso de la API
    #: (``/admin/ingest`` con ``enqueue=false``). Es un pipeline de minutos que
    #: ocupa un hilo del threadpool: solo para desarrollo.
    allow_inline_ingest: bool = False
    #: Exige en el arranque los grupos opcionales que la configuración da por
    #: activos (``ratelimit``, ``obs``, ``rerank`` y el backend de embeddings).
    #: En desarrollo, ``False``: cada pieza ausente degrada con un aviso. En la
    #: imagen Docker, ``True``: una API pública sin cuota ni reranker por un
    #: ``EXTRAS`` incompleto es un error de despliegue, no un modo degradado.
    require_extras: bool = False
    #: Carga embeddings y reranker en el arranque (lifespan) en vez de en la
    #: primera petición. El proceso no acepta tráfico hasta tenerlos, así que
    #: ``/ready`` no da verde con los modelos a medio cargar y la primera
    #: consulta no paga decenas de segundos. Cuesta arranques más largos: con
    #: la caché de modelos en un volumen (compose) son segundos; sin caché, la
    #: descarga inicial puede exceder la ventana del smoke test del despliegue.
    preload_models: bool = False
    #: Segundos que ``/ready`` reutiliza su último resultado. El HEALTHCHECK, el
    #: smoke test y cualquier orquestador sondean a la vez: con la caché, cada
    #: ventana cuesta un solo viaje a Postgres y a Qdrant. 0 la desactiva.
    ready_cache_ttl_seconds: float = 5.0

    # --- Almacenamiento ----------------------------------------------------
    #: DSN SQLAlchemy del registro de ingesta (SQLite en local, Postgres en Docker).
    postgres_dsn: str = "sqlite:///data/normarag.db"
    redis_url: str = "redis://localhost:6379/0"
    #: Segundos que RQ conserva en Redis un job de ingesta fallido, con sus
    #: argumentos (la consulta de arXiv, las rutas del buzón) y su traza. RQ los
    #: guarda un año por defecto; un día basta para revisar el fallo (``rq
    #: info``, el panel) y relanzarlo. Los reintentos no cuentan: solo caduca
    #: el job que ya no se va a reintentar.
    ingest_failure_ttl_seconds: int = Field(default=24 * 3600, gt=0)
    # Almacén de los crudos en cualquier S3 compatible: RustFS en el stack local
    # de compose, MinIO, AWS S3... Variables NORMARAG_S3_*; las NORMARAG_MINIO_*
    # de antes siguen valiendo como alias (ver _s3_env).
    s3_endpoint: str = Field(default="http://localhost:9000", validation_alias=_s3_env("ENDPOINT"))
    s3_access_key: str = Field(default="normarag", validation_alias=_s3_env("ACCESS_KEY"))
    #: Fuera del ``repr``: un log o una traza que vuelque los ajustes no la lleva.
    s3_secret_key: str = Field(
        default="normarag-secret", validation_alias=_s3_env("SECRET_KEY"), repr=False
    )
    s3_bucket: str = Field(default="normarag-raw", validation_alias=_s3_env("BUCKET"))
    #: Backend del almacén de crudos: disco local o S3 compatible (grupo opcional
    #: "s3", que aporta boto3). "minio", su nombre anterior, sigue valiendo.
    raw_store_backend: Literal["local", "s3"] = "local"

    @field_validator("raw_store_backend", mode="before")
    @classmethod
    def _minio_backend_is_s3(cls, value: object) -> object:
        """``minio`` es ``s3`` con el nombre de antes: se acepta, con un aviso en el log."""
        if value == "minio":
            _log_deprecation(
                "NORMARAG_RAW_STORE_BACKEND=minio está obsoleto y se trata como s3, "
                "el mismo almacén S3 compatible: cambia el valor a s3."
            )
            return "s3"
        return value

    #: Directorio para datos locales (XML crudos, SQLite...).
    data_dir: Path = Path("data")

    # --- Qdrant ------------------------------------------------------------
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "normativa"
    #: Dimensión del vector denso (1024 para multilingual-e5-large y BGE-M3).
    dense_dim: int = 1024
    #: Cuantización escalar int8 de vectores densos (activable por config).
    quantization_int8: bool = False

    # --- Embeddings ---------------------------------------------------------
    #: Backend de embeddings: FastEmbed (CPU/ONNX) o BGE-M3 (FlagEmbedding, GPU).
    embedding_backend: Literal["fastembed", "bge_m3"] = "fastembed"
    dense_model: str = "intfloat/multilingual-e5-large"
    sparse_model: str = "Qdrant/bm25"
    #: Prefijos requeridos por la familia e5; con BGE-M3 deben ir vacíos.
    dense_query_prefix: str = "query: "
    dense_passage_prefix: str = "passage: "
    sparse_language: str = "spanish"
    embed_batch_size: int = 32

    # --- Recuperación -------------------------------------------------------
    #: Ramas de la búsqueda híbrida. Desactivar una es lo que hace reproducibles
    #: las filas "denso solo" y "disperso solo" de la tabla de ablations
    #: (``scripts/eval_retrieval.py --ablations``).
    dense_enabled: bool = True
    sparse_enabled: bool = True
    #: Candidatos por rama (denso/sparse) antes de la fusión RRF en Qdrant.
    prefetch_limit: int = 100
    #: Candidatos que devuelve la fusión y que ve el reranker. Debe ser menor que
    #: ``prefetch_limit``: si son iguales, la fusión no puede reordenar más de lo
    #: que ya cabía en cada rama y el reranker nunca ve un candidato que solo una
    #: de las dos ramas encontró tarde.
    fusion_limit: int = 50
    #: Resultados finales (tras reranking) entregados al generador.
    top_k: int = 8
    #: Tope de fragmentos por artículo en la selección final (0 = sin tope).
    #: Ataca el punto débil medido en las preguntas multi-artículo: el reranker
    #: ordena por relevancia individual y cinco fragmentos del mismo artículo
    #: pueden monopolizar el top-k mientras el segundo artículo de la respuesta
    #: queda fuera. El tope se aplica sobre el ranking del reranker y rellena
    #: con los saltados si no se llena el top-k (nunca entrega menos evidencia).
    max_fragments_per_parent: int = 0
    #: Descompone consultas compuestas ("¿qué plazo hay y qué pasa si no
    #: resuelven?") en sub-cuestiones con el LLM y fusiona los rankings por RRF.
    #: Cuesta una llamada al LLM por consulta. Si está activa junto a
    #: multi_query, manda la descomposición.
    query_decomposition_enabled: bool = False

    # --- Multi-query expansion -----------------------------------------------
    #: Reformula la consulta con el LLM y fusiona los rankings por RRF. Ataca el
    #: desajuste de vocabulario entre la pregunta llana del usuario y el lenguaje
    #: normativo. Cuesta una llamada extra al LLM por consulta, así que viene
    #: desactivado: actívalo midiendo con la tabla de ablations.
    multi_query_enabled: bool = False
    #: Reformulaciones a generar (la original se busca siempre además de estas).
    multi_query_variants: int = 3

    # --- Parent-document expansion -------------------------------------------
    #: Entrega al LLM el artículo completo en vez del fragmento recuperado. Los
    #: fragmentos pequeños recuperan mejor; los artículos completos responden
    #: mejor. Se aplica en /ask, no en /search (que devuelve lo indexado).
    parent_expansion_enabled: bool = True
    #: Un artículo más largo que esto no se expande: se deja el fragmento.
    parent_expansion_max_chars: int = 6000
    #: Tope de fragmentos que trae la consulta de hermanos.
    parent_expansion_scroll_limit: int = 200
    rerank_enabled: bool = True
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    #: Candidatos que llegan al cross-encoder. Es el parámetro que fija el techo
    #: de latencia: su coste es lineal en el número de candidatos.
    rerank_candidates: int = 50
    #: Pares por sublote. Puntuar todos de golpe es un pico de memoria evitable.
    rerank_batch_size: int = 16
    #: Ventana del modelo. El pasaje se recorta antes para que no lo trunque el
    #: tokenizador por su cuenta y se lleve por delante la cola del artículo.
    rerank_max_length: int = 512
    #: Peticiones que pueden puntuar a la vez. El cross-encoder es CPU-bound:
    #: dejar entrar los 40 hilos del threadpool degrada a todas por igual.
    rerank_max_concurrency: int = 2
    #: Normalización de los scores a [0, 1] para que el umbral de evidencia
    #: signifique lo mismo con cualquier librería y modelo. "auto" aplica la
    #: sigmoide solo si detecta logits fuera de rango.
    rerank_score_normalization: Literal["auto", "sigmoid", "none"] = "auto"
    #: Peso de la señal de la fusión RRF en el score final (0 = solo el
    #: cross-encoder). El reranker ve cada pasaje aislado; el rango de la fusión
    #: resume el acuerdo entre la rama densa y la léxica.
    rerank_rrf_blend: float = 0.0
    #: Umbral del mejor score para considerar la respuesta fundamentada, cuando
    #: el reranker ha actuado (scores del cross-encoder, normalizados a [0, 1]).
    #: Calibrado sobre el golden set: las negativas puntúan 0,003-0,157 (más una
    #: adversarial en 0,56 que debe atrapar el modelo) y las positivas 0,35-1,0.
    #: Con 0,25, cuatro de cinco negativas se filtran sin llamar al LLM y ninguna
    #: positiva se pierde. 0.0 lo deshabilita.
    min_score_threshold: float = 0.25
    #: Umbral equivalente para la rama de fallback, donde el score es de la
    #: fusión RRF y vive en otra escala (~1/(60+rango) => 0.016-0.033). Usar
    #: aquí el valor pensado para el reranker haría que toda consulta
    #: respondiera "No consta en las fuentes indexadas.".
    min_score_threshold_rrf: float = 0.0

    # --- Caché de respuestas -------------------------------------------------
    #: Cachea la respuesta completa de /ask en Redis por pregunta EXACTA
    #: (normalizada). Nunca semántica: en un asistente jurídico, servir la
    #: respuesta de una pregunta parecida-pero-distinta es inaceptable.
    answer_cache_enabled: bool = True
    #: El corpus cambia a diario con la ingesta programada: una respuesta
    #: cacheada no debe sobrevivir a la norma que cita.
    answer_cache_ttl_seconds: int = 24 * 3600

    # --- Generación (LiteLLM) ----------------------------------------------
    llm_model: str = "ollama/qwen3:8b"
    llm_api_base: str = "http://localhost:11434"
    llm_api_key: str = ""
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024
    #: Tope de la petición al LLM, en segundos. El valor por defecto de LiteLLM
    #: es de miles de segundos: un backend colgado retendría hilos del threadpool
    #: (o tareas del bucle de eventos) hasta dejar la API inservible.
    llm_timeout: float = 120.0
    #: Tope del hueco entre tokens en streaming (el timeout normal no lo cubre:
    #: la petición inicial sí respondió).
    llm_stream_timeout: float = 60.0
    #: Reintentos ante fallo. Bajo a propósito: reintentar contra un backend ya
    #: saturado multiplica el tiempo de retención por intento.
    llm_num_retries: int = 1
    #: Presupuesto aproximado de tokens para el contexto (1 token ~ 4 chars).
    context_token_budget: int = 3000

    # --- Chunking -----------------------------------------------------------
    #: 200-500 tokens aprox. => 800-2000 caracteres.
    #: ``chunk_max_chars`` acota el texto **indexado** (cuerpo + cabecera
    #: contextual), no solo el cuerpo: el chunker reserva la cabecera antes de
    #: cortar. Manténlo por debajo de la ventana del modelo de embeddings
    #: (512 tokens en e5-large; en español ~3,5 chars/token => ~1790 caracteres).
    chunk_min_chars: int = 800
    chunk_max_chars: int = 1750

    # --- Ingesta ------------------------------------------------------------
    boe_base_url: str = "https://www.boe.es"
    #: Secciones del sumario BOE a ingerir ("1" = Disposiciones generales).
    boe_sections: tuple[str, ...] = ("1",)
    #: Descargas simultáneas del XML de documento. Acotado por respeto al
    #: servicio público del BOE y para que solo un lote viva en memoria.
    boe_download_concurrency: int = 5
    #: Planificador de ingesta diaria (servicio ``scheduler`` de compose): hora
    #: local del contenedor a la que se encola la ingesta del boletín del día.
    #: El BOE publica de madrugada; a las 06:00 el sumario ya está disponible.
    ingest_schedule_enabled: bool = True
    ingest_schedule_hour: int = 6
    ingest_schedule_minute: int = 0
    #: Días hacia atrás que revisa cada ciclo del planificador: encola todos
    #: los del intervalo que el registro no da por ingeridos (backfill acotado).
    #: Antes solo se encolaba el día en curso, y un fallo de Redis o un
    #: reinicio a la hora justa perdía ese boletín para siempre.
    ingest_backfill_days: int = 7
    #: Horas tras las que un día encolado/en curso sin resultado se vuelve a
    #: encolar (el job se perdió o el worker murió a medias). La ingesta es
    #: idempotente, así que reencolar de más solo cuesta trabajo, no datos.
    ingest_requeue_after_hours: int = 6
    arxiv_base_url: str = "https://export.arxiv.org/api/query"

    # --- OCR (ingesta local de PDF escaneados e imágenes) ---------------------
    #: Reconoce el texto de las páginas sin capa de texto (escaneos) y de las
    #: imágenes en ``--source local``. Apagado por defecto: exige el grupo
    #: opcional ``ocr`` (pypdfium2 + Pillow) y el binario ``tesseract`` con su
    #: paquete de idioma. Con OCR apagado, los PDF con capa de texto se
    #: ingieren igual y una página escaneada queda vacía (``no_content`` si lo
    #: está el documento entero): la ingesta no se cae por una capacidad que
    #: nadie activó.
    ocr_enabled: bool = False
    #: Motor de reconocimiento. Solo Tesseract (binario del sistema, vía
    #: subprocess): previsible, en CPU y sin arrastrar un framework de deep
    #: learning a la imagen. Un segundo motor añade aquí su valor.
    ocr_engine: Literal["tesseract"] = "tesseract"
    #: Idiomas de Tesseract (``spa``, ``spa+eng``...). Cada uno exige su
    #: paquete ``tesseract-ocr-<idioma>``: el worker lo comprueba al arrancar.
    #: Se valida el formato porque el valor llega como argumento al binario.
    ocr_languages: str = Field(default="spa", pattern=_OCR_LANGUAGES_PATTERN)
    #: Resolución a la que se rasteriza cada página antes del OCR. 200-300 es
    #: el rango útil: por encima crece la RAM y el tiempo sin ganar precisión.
    #: Acotada, y además cada página se limita a ~40 Mpx (una página enorme se
    #: rasteriza a menos resolución): el tamaño de página lo decide el PDF.
    ocr_dpi: int = Field(default=220, ge=72, le=600)
    #: Letras mínimas de la capa de texto de una página para darla por válida.
    #: Por debajo (un escaneo con solo la cabecera impresa o el número de
    #: página como texto) la página se rasteriza y pasa por el OCR.
    ocr_min_chars_per_page: int = Field(default=80, ge=0, le=10_000)
    #: Tiempo máximo del OCR de UNA página. La página que lo agota se marca
    #: (registro y log) y el documento sigue con las demás.
    ocr_page_timeout_seconds: float = Field(default=180.0, gt=0, le=3600)

    # --- Ingesta local (--source local) ----------------------------------------
    #: Tamaño máximo de un fichero; se comprueba antes de leerlo. Uno mayor
    #: queda ``rechazado`` en el registro sin cargarlo en memoria.
    local_max_file_mb: int = Field(default=100, ge=1, le=2048)
    #: Páginas máximas de un documento (PDF o TIFF multipágina): con OCR, cada
    #: página son segundos de CPU. Uno mayor queda ``rechazado``.
    local_max_pages: int = Field(default=1000, ge=1, le=10_000)

    # --- Evaluación ---------------------------------------------------------
    #: Juez LLM para RAGAS (vía LiteLLM); vacío => usar llm_model.
    judge_model: str = ""
    judge_api_base: str = ""
    judge_api_key: str = ""


@lru_cache
def get_settings() -> Settings:
    """Devuelve una instancia cacheada de :class:`Settings`."""
    return Settings()
