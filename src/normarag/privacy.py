"""Qué puede salir del proceso por telemetría (spans, logs y métricas).

Regla por defecto: ningún texto de consultas, respuestas ni fragmentos, ni
rutas, nombres o títulos de ficheros locales. Solo longitudes, huellas (HMAC
truncado), identificadores, puntuaciones y latencias. Una consulta jurídica es
contenido sensible por naturaleza: quien pregunta por su despido, su divorcio o
su deuda describe su propia situación, a menudo con su nombre, su DNI o su
IBAN; y un buzón de documentos locales se llama ``clientes/Ana García/nómina.pdf``.

Las huellas y los seudónimos (``local:<hex>``, ``ruta:<hex>``) son un
HMAC-SHA256 con la clave del despliegue (``NORMARAG_TELEMETRY_HASH_KEY``): sin
ella no se pueden confirmar por diccionario (¿es esta la huella de «despido de
<nombre>»? ¿es este el id de ``Nómina <nombre>.pdf``?). Sin clave configurada,
cada proceso usa una aleatoria y sus huellas no casan con las de otro.

``NORMARAG_TELEMETRY_CAPTURE_CONTENT=true`` añade esos textos, truncados y
con la PII básica redactada (emails, teléfonos, DNI/NIE, IBAN, cuentas), para depurar.
**No es apto para producción**: la redacción es por patrones y no reconoce
nombres, direcciones, datos de salud ni nada que no tenga una forma fija.

Este módulo no depende de OpenTelemetry: lo usan igual los logs del worker y
del CLI que los spans de la API (:mod:`normarag.observability`).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import secrets as _secrets
import traceback
from collections.abc import Callable, Iterable, Sequence
from pathlib import PurePath
from urllib.parse import quote, quote_plus

#: Caracteres hexadecimales de la huella de un texto (64 bits). Basta para
#: correlacionar dos consultas iguales. Es un dato seudónimo, no anónimo: quien
#: tenga la clave del despliegue puede confirmar una consulta candidata.
FINGERPRINT_CHARS = 16
#: Caracteres hexadecimales de un seudónimo de id local o de ruta (48 bits):
#: con 8, la probabilidad de que dos ficheros de un buzón grande compartan
#: seudónimo dejaba de ser despreciable (cumpleaños: ~1 % con 9 000 ficheros).
PSEUDONYM_CHARS = 12
#: Límites del texto capturado (solo con la captura activa).
QUERY_PREVIEW_CHARS = 1000
ANSWER_PREVIEW_CHARS = 2000
CHUNK_PREVIEW_CHARS = 300
LOG_PREVIEW_CHARS = 200
#: Sustituto de un texto conocido (la consulta, una ruta) dentro de una traza.
REMOVED = "[retirado]"

_capture_content = False
#: Clave de las huellas: la del despliegue o, hasta que se fije, una aleatoria
#: del proceso (los hijos de RQ la heredan del worker al hacer fork).
_hash_key = _secrets.token_bytes(32)
_hash_key_configured = False


def set_hash_key(key: str | None) -> None:
    """Fija la clave de las huellas y los seudónimos (``NORMARAG_TELEMETRY_HASH_KEY``).

    Sin clave (``None`` o vacía) se queda la aleatoria del proceso; si había una
    del despliegue, se sustituye por una aleatoria nueva.
    """
    global _hash_key, _hash_key_configured
    if key:
        _hash_key, _hash_key_configured = key.encode("utf-8"), True
    elif _hash_key_configured:
        _hash_key, _hash_key_configured = _secrets.token_bytes(32), False


def hash_key_configured() -> bool:
    """``True`` si las huellas usan la clave del despliegue (estables entre procesos)."""
    return _hash_key_configured


def _keyed_hex(data: bytes, chars: int) -> str:
    return hmac.new(_hash_key, data, hashlib.sha256).hexdigest()[:chars]


def keyed_digest(data: bytes) -> str:
    """HMAC-SHA256 completo (64 hex) con la clave de las huellas.

    Para claves internas derivadas de un texto del usuario que no deben poder
    confirmarse por diccionario: la de la caché de respuestas en Redis
    (:func:`normarag.generation.cache.cache_key`). Cambiar la clave las cambia
    todas.
    """
    return hmac.new(_hash_key, data, hashlib.sha256).hexdigest()


def set_capture_content(enabled: bool) -> None:
    """Activa o desactiva la captura de contenido para todo el proceso.

    La fijan los puntos de entrada (API, worker, CLI) con
    :func:`normarag.observability.configure_privacy`. Si nadie la fija, queda
    desactivada: olvidarse de configurarla no puede filtrar contenido.
    """
    global _capture_content
    _capture_content = bool(enabled)


def capture_content_enabled() -> bool:
    """``True`` si la telemetría puede llevar texto (redactado)."""
    return _capture_content


# --- PII básica ------------------------------------------------------------
#: Letra de control del DNI (y del NIE): la de la posición ``número % 23``.
_DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"
#: Pesos de los dígitos de control de una cuenta bancaria española (CCC).
_CCC_WEIGHTS = (1, 2, 4, 8, 5, 10, 9, 7, 3, 6)


def _ccc_control(digits: str) -> int:
    control = 11 - sum(int(d) * w for d, w in zip(digits, _CCC_WEIGHTS, strict=True)) % 11
    return {10: 1, 11: 0}.get(control, control)


def _redact_ccc(match: re.Match[str]) -> str:
    """Una cuenta de 20 cifras sin «ES» (entidad, oficina, control y número), solo
    si sus dos dígitos de control cuadran: sin el prefijo, 20 cifras seguidas pueden
    ser otra cosa (cinco años: «2021 2022 2023 2024 2025»)."""
    digits = re.sub(r"\D", "", match.group(0))
    valid = int(digits[8]) == _ccc_control("00" + digits[:8]) and int(
        digits[9]
    ) == _ccc_control(digits[10:])
    return "[CUENTA]" if valid else match.group(0)


def _redact_dni(match: re.Match[str]) -> str:
    """Un DNI. Si la letra va separada por un espacio, solo si es la de control:
    «1.234.567 y 2.345.678 euros» son importes, no un DNI con la letra Y."""
    if match["sep"] == " ":
        number = int(re.sub(r"\D", "", match["number"]))
        if _DNI_LETTERS[number % 23] != match["letter"].upper():
            return match.group(0)
    return "[DNI]"


# El orden importa: un IBAN y una cuenta contienen tiradas de dígitos que los
# patrones de DNI y de teléfono también reconocerían, y un DNI que empieza por
# 6-9 tiene 8 cifras, como un teléfono.
_PII_PATTERNS: tuple[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...] = (
    # Email, con letras de cualquier alfabeto (josé.garcía@correo.es). Solo empieza
    # al principio de una tirada de caracteres válidos (sin backtracking cuadrático).
    (re.compile(r"(?<![\w.%+-])[\w.%+-]+@[\w-]+(?:\.[\w-]+)*\.[^\W\d_]{2,}"), "[EMAIL]"),
    # IBAN español (ES + 22 cifras) en cualquier caja, agrupado como sea: de 4 en
    # 4, como la cuenta (ES91 2100 0418 45 0200051332), con «ES 91» o con puntos.
    (re.compile(r"\bES[ .-]?\d{2}(?:[ .-]?\d){20}\b", re.IGNORECASE), "[IBAN]"),
    # IBAN de otros países: el estándar los escribe en mayúsculas, y exigirlas
    # evita confundir "ab12 para cada" con un IBAN.
    (re.compile(r"\b[A-Z]{2}\d{2}(?:[ -]?[A-Z0-9]{4}){2,7}(?:[ -]?[A-Z0-9]{1,3})?\b"), "[IBAN]"),
    # Cuenta (CCC) de 20 cifras sin «ES»: seguidas, 4-4-2-10 o de 4 en 4.
    (
        re.compile(
            r"(?<![\w.,-])(?:\d{4}([ -]?)\d{4}\1\d{2}\1\d{10}|\d{4}([ -]?)\d{4}(?:\2\d{4}){3})"
            r"(?![\w,-]|\.\d)"
        ),
        _redact_ccc,
    ),
    # NIE: X/Y/Z + 7 cifras (8 en el formato antiguo) + letra de control (sin I,
    # Ñ, O ni U).
    (re.compile(r"\b[XYZ][ -]?\d{7,8}[ -]?[A-HJ-NP-TV-Z]\b", re.IGNORECASE), "[NIE]"),
    # DNI: 7 u 8 cifras, con o sin puntos o espacios de millar, y la letra de
    # control, pegada o no, también al texto de delante («DNI12345678Z»). No
    # empieza detrás de una letra hexadecimal en minúscula: los seudónimos de
    # este módulo (``ruta:cedf2572542c``, ``local:<hex>``) contienen tiradas de 7
    # cifras seguidas de una letra y se redactaban como «ruta:cedf[DNI]», con lo
    # que el log ya no permitía identificar el fichero.
    (
        re.compile(
            r"(?<![\d.])(?-i:(?<![a-f]))(?P<number>\d{1,2}[ .]?\d{3}[ .]?\d{3})(?P<sep>[ -]?)"
            r"(?P<letter>[A-HJ-NP-TV-Z])(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        _redact_dni,
    ),
    # Teléfono con puntos: solo detrás del prefijo o de «tel.», «teléfono»,
    # «móvil», «fijo» o «fax». Sin ese contexto, «612.345.678» son los millares
    # de un importe. Detrás del prefijo, también con el primer grupo entre
    # paréntesis («+34 (612) 345 678»).
    (
        re.compile(
            r"(?<![\w+])(?:\(?\+34\)?|0034)[ .-]?"
            r"(?:\([6789]\d{2}\)|[6789](?:[ .-]?\d){2})(?:[ .-]?\d){6}(?!\w)"
        ),
        "[TELEFONO]",
    ),
    (
        re.compile(
            r"\b(?P<context>(?:tel[eé]fono|tel|m[oó]vil|fijo|fax)\.?:?\s*)"
            r"[6789](?:[ .-]?\d){8}(?!\w)",
            re.IGNORECASE,
        ),
        r"\g<context>[TELEFONO]",
    ),
    # Teléfono español (9 cifras que empiezan por 6-9), con prefijo opcional.
    # Separadores: espacio o guion.
    (
        re.compile(r"(?<![\w+])(?:(?:\(?\+34\)?|0034)[ -]?)?[6789](?:[ -]?\d){8}(?!\w)"),
        "[TELEFONO]",
    ),
    # Teléfono internacional de otro país, siempre con "+".
    (
        re.compile(
            r"(?<![\w+])\+(?!34)\d{1,3}[ -]?(?:\(?\d{1,4}\)?[ -]?)?\d{3,4}[ -]?\d{3,4}(?!\w)"
        ),
        "[TELEFONO]",
    ),
)


def redact_pii(text: str) -> str:
    """Sustituye emails, IBAN, cuentas, NIE, DNI y teléfonos por un marcador.

    Es una red de patrones, no un detector de datos personales: un nombre, una
    dirección o un número escrito de otra forma pasan intactos. Por eso el texto
    solo sale con la captura activa, que es para depurar.
    """
    for pattern, replacement in _PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


#: Lo que se redacta más allá del corte de :func:`preview`: un dato que cruce el
#: límite se reconoce entero (un IBAN con espacios ocupa 29 caracteres).
_REDACTION_MARGIN = 64


def preview(text: str, limit: int) -> str:
    """El texto redactado y truncado a ``limit`` caracteres.

    Se redacta antes de cortar (un DNI partido por la mitad ya no se reconoce,
    pero sigue siendo media identidad), y solo el principio del texto, con un
    margen: un fragmento de 5 000 caracteres capturado en 300 no pasa entero por
    los patrones.
    """
    head = text[: limit + _REDACTION_MARGIN]
    redacted = redact_pii(head)
    if len(text) > len(head) or len(redacted) > limit:
        return redacted[:limit] + "…"
    return redacted


# --- Huellas y descripciones ------------------------------------------------
def fingerprint(text: str) -> str:
    """Huella de un texto: HMAC-SHA256 truncado del texto normalizado.

    Se normaliza como la clave de la caché de respuestas (espacios y
    mayúsculas), así que dos formulaciones triviales de la misma pregunta
    comparten huella. Estable entre procesos con la clave del despliegue
    (:func:`set_hash_key`); sin ella, solo dentro del proceso.
    """
    normalized = " ".join(text.split()).lower()
    return _keyed_hex(normalized.encode("utf-8", errors="surrogatepass"), FINGERPRINT_CHARS)


def text_attributes(text: str | None, *, limit: int) -> dict[str, object]:
    """Atributos de un texto: ``length`` y ``hash``; ``text`` solo con la captura."""
    value = text or ""
    attrs: dict[str, object] = {"length": len(value), "hash": fingerprint(value)}
    if _capture_content:
        attrs["text"] = preview(value, limit)
    return attrs


def texts_attributes(texts: Sequence[str], *, limit: int) -> dict[str, object]:
    """Atributos de una lista de textos (fragmentos): cuántos y cuánto miden."""
    attrs: dict[str, object] = {"count": len(texts), "lengths": [len(t) for t in texts]}
    if _capture_content:
        attrs["previews"] = [preview(t, limit) for t in texts]
    return attrs


def describe_text(text: str | None) -> str:
    """Un texto libre (una consulta de arXiv, p. ej.) tal como debe salir en un log."""
    value = text or ""
    if _capture_content:
        return repr(preview(value, LOG_PREVIEW_CHARS))
    return f"<{len(value)} caracteres, huella {fingerprint(value)}>"


#: Id de un documento local (``local:<slug del nombre>-<8 hex>``, ver
#: :func:`normarag.ingestion.local.local_doc_id`), seguido o no del resto del id
#: de artículo o de fragmento (``#art-14#c0``).
_LOCAL_ID = re.compile(r"^(?P<doc>local:[^#]*)(?P<rest>#.*)?$", re.DOTALL)


def safe_id(identifier: str) -> str:
    """El identificador tal como puede salir por telemetría.

    Los ids del BOE y de arXiv son públicos y salen tal cual. El de un
    documento local lleva un slug del nombre del fichero, que puede ser un dato
    personal: sale un seudónimo, ``local:<12 hex>`` (el HMAC del id del
    documento, el mismo para todos sus artículos y fragmentos, que conservan su
    sufijo ``#art-14#c0``). ``python -m normarag.privacy buscar`` lo localiza en
    el registro. Con la captura activa, el id completo con la PII redactada.
    """
    if _capture_content:
        return redact_pii(identifier)
    match = _LOCAL_ID.match(identifier)
    if match is None:
        return identifier
    document = match["doc"].encode("utf-8", errors="surrogatepass")
    return f"local:{_keyed_hex(document, PSEUDONYM_CHARS)}{match['rest'] or ''}"


def normalized_path(path: str | bytes | os.PathLike[str]) -> bytes:
    """Los bytes de la ruta que entran en su seudónimo: normalizada como
    ``pathlib`` (sin barra final, barras dobles ni componentes ``.``)."""
    return os.fsencode(PurePath(os.fsdecode(path)))


def describe_path(path: str | bytes | os.PathLike[str] | None) -> str:
    """Una ruta local tal como puede salir en un log: ``ruta:<12 hex>``.

    El HMAC de la ruta normalizada (:func:`normalized_path`) tal como la ve el
    proceso: absoluta y resuelta para los ficheros del buzón; la raíz, como se
    pasó en ``--path``. Con la clave del despliegue, ``python -m normarag.privacy
    ruta RUTA`` dice qué seudónimo le corresponde. Con la captura activa, la ruta
    con la PII redactada.
    """
    if path is None:
        return "ruta:?"
    if _capture_content:
        return redact_pii(os.fsencode(path).decode("utf-8", errors="replace"))
    return "ruta:" + _keyed_hex(normalized_path(path), PSEUDONYM_CHARS)


# --- Excepciones ------------------------------------------------------------
#: Lo que ocupa el lugar del mensaje de una excepción ajena con la captura apagada.
OMITTED_MESSAGE = "<mensaje omitido>"
#: Separadores de la cadena de excepciones, los mismos que escribe Python.
_CAUSE = "\nThe above exception was the direct cause of the following exception:\n\n"
_CONTEXT = "\nDuring handling of the above exception, another exception occurred:\n\n"
#: Profundidad máxima de los grupos de excepciones anidados que se desarrollan.
_MAX_GROUP_DEPTH = 3
#: Una secuencia de escape de repr(): la barra y el carácter siguiente.
_REPR_ESCAPE = re.compile(r"\\(.)", re.DOTALL)


class SafeMessageError(Exception):
    """Excepción de normarag cuyo mensaje escribe el código y no lleva datos.

    Un estado HTTP, un tipo, un recuento: nunca el texto de una consulta o de un
    documento, un nombre de fichero ni una ruta. :func:`exception_text` conserva
    su mensaje; el de cualquier otra excepción lo omite.
    """


def error_type(exc: BaseException) -> str:
    """El tipo de una excepción, para ``error.type`` y para las trazas saneadas.

    El mismo formato que la telemetría nativa de FastAPI: el nombre a secas en
    las de Python (``RuntimeError``) y con su módulo en el resto
    (``httpx.HTTPStatusError``), para que los spans de las dos casen.
    """
    cls = type(exc)
    if cls.__module__ == "builtins":
        return cls.__qualname__
    return f"{cls.__module__}.{cls.__qualname__}"


def _status_code(exc: BaseException) -> int | None:
    """El estado HTTP que trae la excepción de un cliente HTTP o de un SDK."""
    try:
        status = getattr(exc, "status_code", None)
        if status is None:
            status = getattr(getattr(exc, "response", None), "status_code", None)
    except Exception:  # noqa: BLE001 - una propiedad que falla no puede tumbar el log
        return None
    return status if isinstance(status, int) and not isinstance(status, bool) else None


def _strerror(errno: int) -> str | None:
    try:
        return os.strerror(errno)
    except (ValueError, OverflowError):
        return None


def _message_line(exc: BaseException) -> str:
    """La última línea de la traza de ``exc``: su tipo y, si es seguro, su mensaje.

    El de un ``OSError`` es ``[Errno N] texto: 'ruta'``: sale el texto del
    sistema para ese errno, sin ``filename`` ni ``filename2`` (que van con
    ``repr`` y, con comillas o bytes que no son UTF-8, no se reconocerían para
    retirarlos). Si el texto no es el estándar (una biblioteca puede poner el
    suyo), solo el número.
    """
    if isinstance(exc, SafeMessageError):
        message = str(exc)
    elif isinstance(exc, OSError) and isinstance(exc.errno, int):
        standard = _strerror(exc.errno)
        message = f"[Errno {exc.errno}]"
        if standard and exc.strerror == standard:
            message += f" {standard}"
    else:
        message = OMITTED_MESSAGE
    status = _status_code(exc)
    if status is not None:
        message += f" (estado HTTP {status})"
    return f"{error_type(exc)}: {message}" if message else error_type(exc)


def _exception_block(exc: BaseException, depth: int, variants: _Variants) -> str:
    lines: list[str] = []
    if exc.__traceback__ is not None:
        lines.append("Traceback (most recent call last):\n")
        lines.extend(traceback.format_list(traceback.extract_tb(exc.__traceback__)))
    # Solo la línea del mensaje pasa por la retirada de textos conocidos y la
    # redacción: los marcos son rutas y líneas de código, no datos del usuario.
    lines.append(redact_pii(_scrub_variants(_message_line(exc), variants)) + "\n")
    if isinstance(exc, BaseExceptionGroup):
        for number, sub in enumerate(exc.exceptions, 1):
            if depth >= _MAX_GROUP_DEPTH:
                lines.append(f"  | ... {len(exc.exceptions) - number + 1} excepción(es) más\n")
                break
            lines.append(f"  +-- {number} ----\n")
            nested = _sanitized_traceback(sub, depth + 1, variants)
            lines.extend(f"  | {line}\n" for line in nested.splitlines())
    return "".join(lines)


def _sanitized_traceback(exc: BaseException, depth: int = 0, variants: _Variants = ()) -> str:
    """Como ``traceback.format_exception``, sin mensajes: tipos, marcos y errno.

    Sigue la cadena (``__cause__`` y ``__context__`` salvo que se haya
    suprimido con ``from None``) y la escribe en el mismo orden que Python, de
    la primera excepción a la última. Los marcos son código (fichero, línea,
    función y la línea de código), no datos: salen tal cual; no se incluyen las
    variables locales ni las notas de las excepciones (``add_note``). De las
    líneas de mensaje se retiran los textos conocidos (``variants``).
    """
    chain: list[tuple[BaseException, str]] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    link = ""
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append((current, link))
        if current.__cause__ is not None:
            current, link = current.__cause__, _CAUSE
        elif current.__context__ is not None and not current.__suppress_context__:
            current, link = current.__context__, _CONTEXT
        else:
            current = None
    parts: list[str] = []
    for item, link_to_next in reversed(chain):
        parts.append(_exception_block(item, depth, variants))
        if link_to_next:
            parts.append(link_to_next)
    return "".join(parts)


def _repr_bodies(secret: str) -> set[str]:
    """``secret`` escapado como dentro de un ``repr()``, con cada tipo de comillas.

    Python escapa la comilla que usa de delimitador, que depende del texto
    entero en el que va el secreto (un dict, un prompt), no solo del secreto:
    con la simple escapada (``\\'``) o sin escapar ninguna.
    """
    escaped = repr("'\"" + secret)[4:-1]  # con las dos comillas, repr usa ' y la escapa
    unescaped = _REPR_ESCAPE.sub(
        lambda m: "'" if m.group(1) == "'" else m.group(0), escaped
    )
    return {escaped, unescaped, repr(secret)[1:-1], ascii(secret)[1:-1]}


def secret_variants(secret: str) -> set[str]:
    """Las formas en que un texto conocido puede aparecer en el mensaje de una excepción.

    Tal cual, escapado por ``repr()`` (así escribe ``OSError`` la ruta y un SDK
    el cuerpo de un error como dict, saltos de línea incluidos), como JSON (con
    y sin ``ensure_ascii``), como bytes y codificado en una URL. Un nombre con
    comillas o que no es UTF-8 solo aparece escapado.
    """
    variants = {secret, *_repr_bodies(secret)}
    variants.add(json.dumps(secret)[1:-1])
    variants.add(json.dumps(secret, ensure_ascii=False)[1:-1])
    variants.add(repr(os.fsencode(secret))[2:-1])
    variants.add(quote(secret, safe="/", errors="surrogateescape"))
    variants.add(quote_plus(secret, safe="", errors="surrogateescape"))
    return variants


#: Un texto conocido más corto que esto solo se retira como palabra entera: la
#: consulta «rag» no puede convertir «normarag» en «norma[retirado]» (y delatar
#: así lo que se consultó). Por debajo de 3 caracteres, no se retira.
_SHORT_SECRET_CHARS = 8
#: Las variantes de los textos conocidos, de la más larga a la más corta, y si
#: se retiran solo como palabra entera.
_Variants = Sequence[tuple[str, bool]]


def _secret_variants(secrets: Iterable[str]) -> _Variants:
    whole_word: dict[str, bool] = {}
    for secret in secrets:
        if not secret or len(secret) < 3:
            continue
        short = len(secret) < _SHORT_SECRET_CHARS
        for variant in secret_variants(secret):
            if len(variant) >= 3:
                # Si un texto largo da la misma variante, gana la retirada sin límites.
                whole_word[variant] = whole_word.get(variant, True) and short
    # Los más largos primero: una ruta contiene su nombre de fichero.
    return sorted(whole_word.items(), key=lambda item: len(item[0]), reverse=True)


def _scrub_variants(text: str, variants: _Variants) -> str:
    for variant, whole_word in variants:
        if whole_word:
            text = re.sub(rf"(?<!\w){re.escape(variant)}(?!\w)", REMOVED, text)
        else:
            text = text.replace(variant, REMOVED)
    return text


def scrub(text: str, secrets: Iterable[str]) -> str:
    """Retira de ``text`` cada aparición de los textos conocidos y de sus variantes.

    Los de menos de 8 caracteres, solo como palabra entera; los de menos de 3,
    nunca (retirarlos de dentro de otras palabras desfigura el texto y deja ver
    qué se buscaba).
    """
    return _scrub_variants(text, _secret_variants(secrets))


def exception_text(exc: BaseException, *, secrets: Iterable[str] = ()) -> str:
    """La traza de ``exc`` (encadenadas incluidas), saneada para un log.

    El mensaje de una excepción no lo escribe este proyecto: un ``OSError``
    lleva la ruta del fichero (con ``repr``), un error de SQLAlchemy sus
    parámetros y un proveedor LLM puede repetir el prompt, escapado como
    ``repr`` o como JSON. Con la captura apagada no sale ningún mensaje ajeno:
    la traza lleva los tipos, los marcos y, en su lugar, ``<mensaje omitido>``
    (de un ``OSError``, su errno; de un :class:`SafeMessageError`, su mensaje).
    Además se retiran los textos conocidos (``secrets``: la consulta, los
    fragmentos, la ruta) en todas sus formas escapadas y se redacta la PII
    básica de las líneas de mensaje; los marcos (rutas y líneas de código) salen
    tal cual. Con la captura activa, la traza completa con la PII redactada.
    """
    if _capture_content:
        return redact_pii("".join(traceback.format_exception(exc)).rstrip())
    return _sanitized_traceback(exc, variants=_secret_variants(secrets)).rstrip()


def log_exception(
    log: logging.Logger,
    message: str,
    exc: BaseException,
    *,
    secrets: Iterable[str] = (),
    level: int = logging.ERROR,
) -> None:
    """Como ``log.exception(message)``, pero con la traza saneada en el mensaje.

    La traza no se pasa como ``exc_info``: el formateador la imprimiría tal
    cual, mensaje de la excepción incluido.
    """
    log.log(level, "%s\n%s", message, exception_text(exc, secrets=secrets))


# --- Línea de órdenes ---------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    """``python -m normarag.privacy``: los seudónimos de la telemetría del despliegue.

    Con la clave del despliegue en el entorno (``NORMARAG_TELEMETRY_HASH_KEY``,
    la misma que la API y el worker), dice qué seudónimo corresponde a una ruta,
    a un id o a una consulta, y qué documento del registro hay detrás de un
    ``local:<hex>`` de un log. Lo que imprime es para el operador, no telemetría.
    """
    import argparse
    import sys

    from normarag.config import Settings

    parser = argparse.ArgumentParser(
        prog="python -m normarag.privacy",
        description="Seudónimos de los logs y las trazas de normarag con la clave del despliegue",
    )
    orders = parser.add_subparsers(dest="order", required=True)
    for name, help_text in (
        ("ruta", "ruta:<hex> de cada ruta (tal como la ve el proceso: absoluta en el buzón)"),
        ("id", "seudónimo de cada id de documento (local:<hex>)"),
        ("huella", "huella de cada texto (normarag.query.hash de una consulta)"),
        ("buscar", "documentos locales del registro detrás de cada local:<hex>"),
    ):
        orders.add_parser(name, help=help_text).add_argument("values", nargs="+", metavar="VALOR")
    args = parser.parse_args(argv)

    settings = Settings()
    if not settings.telemetry_hash_key:
        print(
            "error: NORMARAG_TELEMETRY_HASH_KEY no está definida: sin la clave del "
            "despliegue, los seudónimos no casan con los de la API ni los del worker",
            file=sys.stderr,
        )
        return 2
    set_hash_key(settings.telemetry_hash_key)
    set_capture_content(False)
    if args.order == "buscar":
        from normarag.ingestion.registry import IngestionRegistry

        wanted = {value.split("#", 1)[0] for value in args.values}
        found = 0
        for doc_id, status in IngestionRegistry(settings.postgres_dsn).document_ids("local"):
            pseudonym = safe_id(doc_id)
            if pseudonym in wanted:
                print(f"{pseudonym}\t{doc_id}\t{status}")
                found += 1
        return 0 if found else 1
    describe = {"ruta": describe_path, "id": safe_id, "huella": fingerprint}[args.order]
    for value in args.values:
        print(f"{describe(value)}\t{value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
