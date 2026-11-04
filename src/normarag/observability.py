"""Observabilidad: métricas Prometheus y trazas OpenTelemetry sin contenido.

Los hooks (:func:`trace_event`, :func:`observe_span`) son puntos de enganche que
el resto del código usa sin saber qué hay detrás:

* **Métricas** (grupo opcional ``obs``): histograma de duración por etapa y
  contadores de eventos, abstenciones y citas, expuestos en ``/metrics``.
* **Trazas** (grupo opcional ``otel`` y ``NORMARAG_TRACING_ENABLED``): cada
  :func:`observe_span` es un span ``normarag.<etapa>`` y cada
  :func:`trace_event`, un evento del span en curso. Sin proveedor configurado,
  la API de OpenTelemetry los convierte en no-op.
* Sin nada de lo anterior, los hooks solo escriben en el log de DEBUG.

Lo que se mide está elegido para responder a las preguntas que importan en un
RAG jurídico y que antes no tenían respuesta en producción:

* ¿cuánto tarda cada etapa (recuperación, reranking, generación) y dónde está
  el cuello?
* ¿con qué frecuencia el sistema se abstiene por falta de evidencia?
* ¿cuántas de las citas que emite el modelo resisten la verificación?

Esa última es la métrica de calidad del producto: una subida de citas no
verificadas significa que el modelo está alucinando fuentes.

**Privacidad** (:mod:`normarag.privacy`): los atributos pasan por un filtro que
deja salir números, booleanos, etiquetas controladas (:class:`Label`) e
identificadores (:class:`Ids`). Un texto (:class:`Content`, o un ``str`` sin
marcar: se falla del lado seguro) sale como longitud y huella; el texto mismo,
redactado, solo con ``NORMARAG_TELEMETRY_CAPTURE_CONTENT``. Un error sale como
su tipo, nunca con su mensaje ni su traza.

TODO(jairo): panel Langfuse. Las trazas ya le llegan por OTLP/HTTP; falta
mapear los atributos de los spans a su modelo de observaciones.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from types import TracebackType
from typing import TYPE_CHECKING, Any

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from normarag import __version__, privacy

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider as SdkTracerProvider
    from opentelemetry.trace import Tracer, TracerProvider

    from normarag.config import Settings

logger = logging.getLogger("normarag.observability")

_metrics: dict[str, Any] = {}
_enabled = False
#: Proveedor de trazas de normarag (lo fija :func:`configure_tracing`, o un
#: test). Sin él, los spans van al proveedor global: no-op si nadie configuró
#: el SDK, o el de quien lo hiciera (``opentelemetry-instrument``, p. ej.).
_tracer_provider: TracerProvider | None = None
#: Longitud máxima de una etiqueta (nombre del modelo, lista de filtros).
_LABEL_MAX_CHARS = 120


# --- Valores de atributo -----------------------------------------------------
class Label:
    """Texto controlado por el código o la configuración: sale tal cual (acotado).

    Para valores que no escribe el usuario ni contiene un documento: el modelo
    LLM configurado, una fuente de un conjunto cerrado, nombres de campos.
    """

    __slots__ = ("value",)

    def __init__(self, value: str) -> None:
        self.value = value


class Ids:
    """Identificadores (documento, artículo, punto). Los de documentos locales
    salen sin el nombre del fichero (ver :func:`normarag.privacy.safe_id`)."""

    __slots__ = ("values",)

    def __init__(self, values: Iterable[object]) -> None:
        self.values = tuple(str(value) for value in values)


class Content:
    """Texto de usuario o de documento (consulta, respuesta, fragmentos).

    Sale como ``<nombre>.length`` y ``<nombre>.hash`` (una lista, como
    ``.count`` y ``.lengths``); el texto redactado, solo con la captura activa.
    """

    __slots__ = ("limit", "value")

    def __init__(self, value: str | Sequence[str] | None, *, limit: int | None = None) -> None:
        self.value = value
        self.limit = limit


def _content_attributes(key: str, content: Content) -> dict[str, Any]:
    value = content.value
    if isinstance(value, list | tuple):
        attrs = privacy.texts_attributes(
            [str(item) for item in value], limit=content.limit or privacy.CHUNK_PREVIEW_CHARS
        )
    else:
        # Telemetría que lanza una excepción tumbaría la petición: lo que no
        # sea texto ni lista se mide como su representación.
        text = value if value is None or isinstance(value, str) else str(value)
        attrs = privacy.text_attributes(text, limit=content.limit or privacy.QUERY_PREVIEW_CHARS)
    return {f"{key}.{name}": item for name, item in attrs.items()}


def _is_number(value: object) -> bool:
    return isinstance(value, bool | int | float)


def safe_attributes(attrs: dict[str, Any]) -> dict[str, Any]:
    """Atributos ``normarag.<nombre>`` que pueden salir del proceso.

    Números y booleanos (y listas de ellos) salen tal cual; :class:`Label`,
    acotada; :class:`Ids`, sin nombres de ficheros locales; :class:`Content` y
    cualquier ``str`` sin marcar, como longitud y huella. El resto se descarta.
    """
    safe: dict[str, Any] = {}
    for name, value in attrs.items():
        key = f"normarag.{name}"
        if value is None:
            continue
        if _is_number(value):
            safe[key] = value
        elif isinstance(value, Label):
            safe[key] = value.value[:_LABEL_MAX_CHARS]
        elif isinstance(value, Ids):
            safe[key] = [privacy.safe_id(item) for item in value.values]
        elif isinstance(value, Content):
            safe.update(_content_attributes(key, value))
        elif isinstance(value, str):
            safe.update(_content_attributes(key, Content(value)))
        elif isinstance(value, list | tuple) and all(_is_number(item) for item in value):
            # Solo listas y tuplas: unos bytes también son una secuencia de
            # números, y serían el contenido codificado.
            safe[key] = list(value)
    return safe


# --- Métricas Prometheus -------------------------------------------------------
def setup_metrics() -> bool:
    """Inicializa las métricas si el grupo ``obs`` está instalado.

    Returns:
        ``True`` si las métricas quedaron activas.
    """
    global _enabled
    if _enabled:
        return True
    try:
        # Import perezoso: grupo opcional "obs".
        from prometheus_client import Counter, Histogram
    except ImportError:
        logger.info(
            "Métricas no disponibles (instala el grupo 'obs'); "
            "los hooks de observabilidad quedan como no-op"
        )
        return False

    _metrics["span_seconds"] = Histogram(
        "normarag_span_seconds",
        "Duración de cada etapa del pipeline de consulta",
        ["span"],
    )
    _metrics["events"] = Counter(
        "normarag_events_total", "Eventos del pipeline por tipo", ["kind"]
    )
    _metrics["citations"] = Counter(
        "normarag_citations_total",
        "Citas emitidas por el modelo, según superen o no la verificación",
        ["estado"],
    )
    _metrics["abstentions"] = Counter(
        "normarag_abstentions_total",
        "Respuestas sin evidencia suficiente (el LLM ni siquiera se invoca)",
    )
    _enabled = True
    logger.info("Métricas Prometheus activas en /metrics")
    return True


def metrics_enabled() -> bool:
    """Indica si las métricas están activas."""
    return _enabled


# --- Trazas --------------------------------------------------------------------
def use_tracer_provider(provider: TracerProvider | None) -> None:
    """Fija el proveedor al que van los spans de normarag (``None``: el global)."""
    global _tracer_provider
    _tracer_provider = provider


def active_tracer_provider() -> TracerProvider | None:
    """El proveedor fijado con :func:`use_tracer_provider`, si lo hay."""
    return _tracer_provider


def _tracer() -> Tracer:
    provider = _tracer_provider or trace.get_tracer_provider()
    return provider.get_tracer("normarag", __version__)


def _mark_error(span: Span, exc: BaseException) -> None:
    # El tipo es accionable y de cardinalidad baja; el mensaje y la traza
    # pueden llevar la consulta, un fragmento o la respuesta de un proveedor.
    # Con el formato de la telemetría nativa de FastAPI (el módulo, salvo en
    # las de Python), para que el error.type de los spans de las dos case.
    if span.is_recording():
        tipo = privacy.error_type(exc)
        span.set_attribute("error.type", tipo)
        span.set_status(Status(StatusCode.ERROR, tipo))


class SpanRecorder:
    """Lo que entrega :func:`observe_span`: atributos con la política de privacidad."""

    __slots__ = ("_span",)

    def __init__(self, span: Span) -> None:
        self._span = span

    def set(self, **attrs: Any) -> None:
        """Añade atributos (mismas reglas que :func:`safe_attributes`)."""
        if self._span.is_recording():
            self._span.set_attributes(safe_attributes(attrs))

    def fail(self, exc: BaseException) -> None:
        """Marca el span como fallido por ``exc`` (solo su tipo)."""
        _mark_error(self._span, exc)


@contextmanager
def observe_span(name: str, *, current: bool = True, **attrs: Any) -> Iterator[SpanRecorder]:
    """Mide una etapa: span ``normarag.<name>`` e histograma de duración.

    Args:
        name: etapa (``retrieval``, ``rerank``, ``generation``...). También es la
            etiqueta ``span`` del histograma, así que debe ser un literal.
        current: el span pasa a ser el actual (sus hijos cuelgan de él). Con
            ``False`` no se toca el contexto: es lo que necesita un span que
            vive dentro de un generador asíncrono, que puede cerrarse en otra
            tarea que la que lo abrió.
        attrs: atributos iniciales (reglas de :func:`safe_attributes`).
    """
    initial = safe_attributes(attrs)
    logger.debug("span_start name=%s attrs=%s", name, initial)
    span = _tracer().start_span(f"normarag.{name}", attributes=initial)
    activation: AbstractContextManager[object] = (
        trace.use_span(span, record_exception=False, set_status_on_exception=False)
        if current
        else nullcontext()
    )
    start = time.perf_counter()
    try:
        with activation:
            try:
                yield SpanRecorder(span)
            except Exception as exc:
                _mark_error(span, exc)
                raise
    finally:
        elapsed = time.perf_counter() - start
        span.end()
        logger.debug("span_end name=%s elapsed=%.3fs", name, elapsed)
        if _enabled:
            _metrics["span_seconds"].labels(span=name).observe(elapsed)


def trace_event(kind: str, payload: dict[str, Any] | None = None) -> None:
    """Registra un evento del pipeline.

    Args:
        kind: tipo de evento (p. ej. ``ask``, ``search``, ``ingest``).
        payload: metadatos del evento. Pasan por :func:`safe_attributes`
            antes de llegar al log y al span: un texto sale como longitud y
            huella, nunca tal cual.
    """
    data = payload or {}
    safe = safe_attributes(data)
    logger.debug("trace_event kind=%s payload=%s", kind, safe)
    span = trace.get_current_span()
    if span.is_recording():
        span.add_event(f"normarag.{kind}", attributes=safe)
    if not _enabled:
        return
    _metrics["events"].labels(kind=kind).inc()
    if kind == "ask_no_evidence":
        _metrics["abstentions"].inc()
    if kind == "ask":
        total = int(data.get("n_citations", 0))
        verificadas = int(data.get("n_verificadas", 0))
        if verificadas:
            _metrics["citations"].labels(estado="verificada").inc(verificadas)
        if total - verificadas > 0:
            _metrics["citations"].labels(estado="no_verificada").inc(total - verificadas)


# --- Configuración -------------------------------------------------------------
#: Bibliotecas que, por debajo de WARNING, escriben lo que envían o adónde:
#: httpx y httpcore (la URL de cada petición, con su query), también en su
#: segunda versión mayor, que se distribuye como ``httpx2`` y ``httpcore2`` con
#: loggers de ese nombre y es la pila HTTP del SDK de OpenAI 3; LiteLLM y los SDK
#: de OpenAI y Anthropic (en DEBUG, el cuerpo de cada petición al proveedor: el
#: prompt, con la consulta y los fragmentos), y botocore, boto3, s3transfer y
#: urllib3 (la clave de cada objeto del almacén de crudos, que en la ingesta
#: local es ``raw/local/<slug del nombre>.pdf``). Lo que registran por debajo de
#: WARNING no sale nunca, con o sin captura: no pasa por la redacción de PII.
#: Se descarta entero, no se resume en logger y nivel: esa línea no ayuda a
#: depurar, y un formateador que vuelque los atributos del registro (``args``,
#: ``extra``) sacaría igualmente el contenido. Ver :class:`ThirdPartyLogFilter`.
_QUIET_LOGGERS = (
    "httpx",
    "httpcore",
    "httpx2",
    "httpcore2",
    "LiteLLM",
    "LiteLLM Router",
    "LiteLLM Proxy",
    "openai",
    "anthropic",
    "botocore",
    "boto3",
    "s3transfer",
    "urllib3",
)
_QUIET_PREFIXES = tuple(f"{name}." for name in _QUIET_LOGGERS)
#: Loggers de RQ: el del worker registra cada job que revienta con sus
#: argumentos en ``extra`` (rutas del buzón, consulta de arXiv).
_RQ_LOGGERS = ("rq.worker", "rq.job", "rq.queue", "rq.registry", "rq.scheduler")
#: Formato de los logs de los procesos de normarag (API, worker, planificador, CLI).
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s :: %(message)s"


def _is_quiet(name: str) -> bool:
    return name in _QUIET_LOGGERS or name.startswith(_QUIET_PREFIXES)


class ThirdPartyLogFilter(logging.Filter):
    """Descarta lo que registran por debajo de WARNING las bibliotecas de
    :data:`_QUIET_LOGGERS` (y sus loggers hijos: ``openai._base_client``,
    ``botocore.endpoint``, ``urllib3.connectionpool``...).

    Subirles el nivel no basta: el SDK de OpenAI (``OPENAI_LOG``) y LiteLLM
    (``LITELLM_LOG``) lo reajustan al importarse, y LiteLLM se importa de forma
    perezosa, después de configurar la privacidad. Este filtro va en los
    handlers del logger raíz (:func:`configure_logging`), por donde pasan todos
    los registros que propagan, y en los propios loggers de esas bibliotecas,
    para los handlers que traigan (LiteLLM añade el suyo): el nivel que fijen o
    un raíz en DEBUG (``--verbose``) ya no cambian lo que sale.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.WARNING or not _is_quiet(record.name)


#: La cabecera de un aviso de Python tal como lo escribe ``warnings.formatwarning``:
#: ``fichero:línea: Categoría: mensaje`` (y, en otra línea, la línea de código).
_WARNING_HEAD = re.compile(r"(?P<where>.+?:\d+): (?P<category>[A-Za-z_]\w*): ", re.DOTALL)


class WarningsPrivacyFilter(logging.Filter):
    """Los avisos de Python (``warnings``) en el log, sin su mensaje.

    Con ``logging.captureWarnings`` llegan al logger ``py.warnings`` ya
    formateados, y el mensaje lo escribe quien avisa: una biblioteca puede
    incluir la consulta, un fragmento o una ruta. Sale dónde (fichero y línea de
    código) y la categoría; el mensaje, solo con la captura activa y con la PII
    básica redactada.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        text = record.getMessage()
        if privacy.capture_content_enabled():
            record.msg = privacy.redact_pii(text)
        else:
            match = _WARNING_HEAD.match(text)
            record.msg = (
                f"{match['where']}: {match['category']}: {privacy.OMITTED_MESSAGE}"
                if match
                else f"Aviso de Python: {privacy.OMITTED_MESSAGE}"
            )
        record.args = ()
        return True


def _exception_from(
    exc_type: type[BaseException], exc: BaseException | None, tb: TracebackType | None
) -> BaseException:
    error = exc if exc is not None else exc_type()
    if error.__traceback__ is None and tb is not None:
        error = error.with_traceback(tb)
    return error


def _sys_excepthook(
    exc_type: type[BaseException], exc: BaseException | None, tb: TracebackType | None
) -> None:
    """``sys.excepthook``: la excepción que termina el proceso, con la traza saneada.

    La de Python escribe en stderr la traza original, mensaje incluido (la ruta
    de un ``OSError``, el prompt que repite un proveedor). Una interrupción
    (Ctrl+C) sale como siempre: no lleva mensaje.
    """
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc if exc is not None else exc_type(), tb)
        return
    privacy.log_exception(
        logger,
        "Excepción no controlada; el proceso termina",
        _exception_from(exc_type, exc, tb),
    )


def _threading_excepthook(args: threading.ExceptHookArgs) -> None:
    """``threading.excepthook``: la excepción que termina un hilo, saneada."""
    if issubclass(args.exc_type, SystemExit):
        return  # como el de Python: un hilo que sale con SystemExit no es un error
    thread = args.thread.name if args.thread is not None else "?"
    privacy.log_exception(
        logger,
        f"Excepción no controlada en el hilo {thread}",
        _exception_from(args.exc_type, args.exc_value, args.exc_traceback),
    )


def install_exception_hooks() -> None:
    """Sustituye ``sys.excepthook`` y ``threading.excepthook`` por los saneados.

    Lo hace :func:`configure_logging` en todos los procesos de normarag: el CLI
    (una excepción que aborta la ingesta), el worker y el planificador, y la
    API (un hilo que lance una biblioteca).
    """
    sys.excepthook = _sys_excepthook
    threading.excepthook = _threading_excepthook


#: Un mensaje de asyncio que es texto fijo («Task exception was never
#: retrieved»), sin el ``repr`` de una tarea o de un callback con sus argumentos.
_PLAIN_ASYNCIO_MESSAGE = re.compile(r"[A-Za-z][A-Za-z ,.!'-]*")


def asyncio_exception_handler(loop: object, context: dict[str, Any]) -> None:
    """Manejador de errores del bucle de eventos (lo instala el lifespan de la API).

    El de asyncio escribe el contexto con ``repr``: la tarea o el futuro que
    falló (con el ``repr`` de su excepción, mensaje incluido) y el callback con
    sus argumentos. Aquí sale el mensaje de asyncio si es texto fijo, y la traza
    saneada de la excepción.
    """
    message = str(context.get("message") or "")
    if privacy.capture_content_enabled():
        message = privacy.redact_pii(message)
    elif not _PLAIN_ASYNCIO_MESSAGE.fullmatch(message):
        message = "error en el bucle de eventos"
    exc = context.get("exception")
    if isinstance(exc, BaseException):
        privacy.log_exception(logger, f"asyncio: {message}", exc)
    else:
        logger.error("asyncio: %s", message)


def _add_filter_once(target: logging.Filterer, kind: type[logging.Filter]) -> None:
    if not any(isinstance(existing, kind) for existing in target.filters):
        target.addFilter(kind())


def configure_logging(level: int = logging.INFO) -> None:
    """Logs del proceso a la salida de error (stderr) y lo que nunca pueden llevar.

    El formato (nivel, logger y mensaje) es ``logging.basicConfig``: no hace
    nada si el logger raíz ya tiene handlers (un ``--log-config`` de uvicorn, un
    test o quien use normarag como biblioteca mandan). La salida estándar queda
    para lo que imprime el CLI. Lo de privacidad se aplica siempre:

    * :class:`ThirdPartyLogFilter` en los handlers del raíz;
    * los avisos de Python, al log (``logging.captureWarnings``) y sin su
      mensaje (:class:`WarningsPrivacyFilter`);
    * los ganchos de excepciones no controladas, con la traza saneada
      (:func:`install_exception_hooks`).
    """
    logging.basicConfig(level=level, format=LOG_FORMAT)
    for handler in logging.getLogger().handlers:
        _add_filter_once(handler, ThirdPartyLogFilter)
    _add_filter_once(logging.getLogger("py.warnings"), WarningsPrivacyFilter)
    logging.captureWarnings(True)
    install_exception_hooks()


class UvicornAccessQueryFilter(logging.Filter):
    """Quita la query de la ruta en el access log de uvicorn.

    uvicorn escribe ``IP - "MÉTODO RUTA?QUERY HTTP/1.1" ESTADO``. La API no usa
    query strings, pero un cliente puede mandar una con lo que quiera. La IP y
    la ruta se quedan (ver README > Observabilidad y privacidad, límites).
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) >= 3 and isinstance(args[2], str):
            path, separator, _query = args[2].partition("?")
            if separator:
                record.args = (*args[:2], path, *args[3:])
        return True


class UvicornWebSocketQueryFilter(logging.Filter):
    """Quita la query de la ruta en las líneas de handshake WebSocket de uvicorn.

    ``uvicorn.error`` escribe ``IP - "WebSocket RUTA?QUERY" ESTADO``. La API no
    usa WebSocket y la imagen arranca uvicorn con ``--ws none`` (sin handshake
    no hay línea); esto cubre un uvicorn arrancado sin esa opción.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if (
            isinstance(record.msg, str)
            and record.msg.startswith('%s - "WebSocket %s"')
            and isinstance(args, tuple)
            and len(args) >= 2
            and isinstance(args[1], str)
        ):
            path, separator, _query = args[1].partition("?")
            if separator:
                record.args = (args[0], path, *args[2:])
        return True


class RqJobArgumentsFilter(logging.Filter):
    """Quita los argumentos del job (``arguments`` y ``kwargs``) de los registros de RQ.

    ``Worker.handle_exception`` los pasa en ``extra``: el formato por defecto no
    los imprime, pero un formateador JSON o un handler que exporte los atributos
    del registro sí. La traza del mensaje ya va limpia (:class:`IngestJobError`
    en :mod:`normarag.ingestion.worker`).
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.__dict__.pop("arguments", None)
        record.__dict__.pop("kwargs", None)
        return True


def _apply_logging_policy() -> None:
    """Lo que la telemetría de terceros puede escribir en los logs del proceso.

    El nivel es la primera barrera (evita construir registros que se van a
    descartar); el filtro, la que no depende de él (:class:`ThirdPartyLogFilter`).
    """
    for name in _QUIET_LOGGERS:
        library_logger = logging.getLogger(name)
        if library_logger.level < logging.WARNING:  # NOTSET (0) incluido
            library_logger.setLevel(logging.WARNING)
        _add_filter_once(library_logger, ThirdPartyLogFilter)
    for handler in logging.getLogger().handlers:
        _add_filter_once(handler, ThirdPartyLogFilter)
    for name in _RQ_LOGGERS:
        _add_filter_once(logging.getLogger(name), RqJobArgumentsFilter)
    _add_filter_once(logging.getLogger("uvicorn.access"), UvicornAccessQueryFilter)
    _add_filter_once(logging.getLogger("uvicorn.error"), UvicornWebSocketQueryFilter)
    _add_filter_once(logging.getLogger("py.warnings"), WarningsPrivacyFilter)


def configure_privacy(settings: Settings) -> None:
    """Aplica la política de privacidad de la telemetría a todo el proceso.

    ``NORMARAG_TELEMETRY_CAPTURE_CONTENT``, la clave de las huellas y lo que
    pueden escribir en los logs las bibliotecas de terceros (httpx, los SDK de
    los proveedores LLM y de S3, RQ, uvicorn). La llaman los puntos de entrada
    (API, worker, planificador y CLI) después de :func:`configure_logging` y
    antes de emitir nada.
    """
    _apply_logging_policy()
    privacy.set_hash_key(settings.telemetry_hash_key or None)
    if not privacy.hash_key_configured():
        logger.warning(
            "NORMARAG_TELEMETRY_HASH_KEY no está definida: las huellas de las consultas, "
            "los seudónimos de ids y rutas (local:<hex>, ruta:<hex>) y las claves de la "
            "caché de respuestas usan una clave aleatoria de este proceso y no casan con "
            "los de otros procesos ni tras un reinicio. 'make secrets' la añade al .env "
            "(openssl rand -hex 32)."
        )
    privacy.set_capture_content(settings.telemetry_capture_content)
    if settings.telemetry_capture_content:
        logger.warning(
            "NORMARAG_TELEMETRY_CAPTURE_CONTENT=true: trazas y logs llevan el texto de "
            "consultas, respuestas y fragmentos y las rutas locales, con la PII básica "
            "redactada. Solo para depurar: no es apto para producción."
        )


def configure_tracing(
    settings: Settings, *, service_name: str = "normarag-api"
) -> SdkTracerProvider | None:
    """Activa la exportación de trazas por OTLP/HTTP si la configuración lo pide.

    Returns:
        El proveedor creado (quien llama lo cierra al apagar) o ``None`` si las
        trazas están desactivadas o falta el grupo ``otel``.
    """
    if not settings.tracing_enabled:
        return None
    if os.getenv("OTEL_SDK_DISABLED", "").strip().lower() == "true":
        logger.info("Trazas desactivadas por OTEL_SDK_DISABLED=true")
        return None
    try:
        # Import perezoso: grupo opcional "otel".
        from normarag.tracing import build_tracer_provider
    except ImportError:
        logger.warning(
            "Trazas no disponibles (instala el grupo 'otel'); "
            "NORMARAG_TRACING_ENABLED queda sin efecto"
        )
        return None
    provider = build_tracer_provider(service_name=service_name)
    use_tracer_provider(provider)
    # Global solo si nadie lo fijó antes: así otras instrumentaciones que lo
    # usen exportan por el mismo filtro de privacidad.
    global_provider = trace.get_tracer_provider()
    if isinstance(global_provider, trace.ProxyTracerProvider):
        trace.set_tracer_provider(provider)
    elif not isinstance(global_provider, trace.NoOpTracerProvider):
        logger.warning(
            "Ya hay un proveedor de trazas global (%s.%s; p. ej. de opentelemetry-instrument): "
            "los spans de normarag y de FastAPI salen por el de normarag, con el filtro de "
            "privacidad, pero lo que otras instrumentaciones exporten por el global NO "
            "pasa por ese filtro. Para que todo pase por él, arranca la API sin la "
            "autoinstrumentación.",
            type(global_provider).__module__,
            type(global_provider).__qualname__,
        )
    logger.info("Trazas OpenTelemetry activas (OTLP/HTTP, servicio %s)", service_name)
    return provider


def reset() -> None:
    """Descarta las métricas registradas (aislamiento entre tests).

    Hay que darlas de baja del registro global de Prometheus: si solo se
    limpiara el diccionario, el siguiente :func:`setup_metrics` fallaría al
    intentar registrar unas series que ya existen.
    """
    global _enabled
    if _metrics:
        try:
            from prometheus_client import REGISTRY

            for collector in list(_metrics.values()):
                REGISTRY.unregister(collector)
        except (ImportError, KeyError):
            pass
    _metrics.clear()
    _enabled = False
