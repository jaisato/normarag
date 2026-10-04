"""Qué puede salir del proceso por telemetría (spans, logs y métricas).

Regla por defecto: ningún texto de consultas, respuestas ni fragmentos, ni
rutas, nombres o títulos de ficheros locales. Solo longitudes, huellas (hash
estable y truncado), identificadores, puntuaciones y latencias. Una consulta
jurídica es contenido sensible por naturaleza: quien pregunta por su despido,
su divorcio o su deuda describe su propia situación, a menudo con su nombre,
su DNI o su IBAN; y un buzón de documentos locales se llama
``clientes/Ana García/nómina.pdf``.

``NORMARAG_TELEMETRY_CAPTURE_CONTENT=true`` añade esos textos, truncados y
con la PII básica redactada (emails, teléfonos, DNI/NIE, IBAN), para depurar.
**No es apto para producción**: la redacción es por patrones y no reconoce
nombres, direcciones, datos de salud ni nada que no tenga una forma fija.

Este módulo no depende de OpenTelemetry: lo usan igual los logs del worker y
del CLI que los spans de la API (:mod:`normarag.observability`).
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import traceback
from collections.abc import Iterable, Sequence

#: Caracteres hexadecimales de la huella de un texto (64 bits). Basta para
#: correlacionar dos consultas iguales; no la hace anónima: la huella de una
#: consulta corta se puede confirmar por diccionario. Es un dato seudónimo.
FINGERPRINT_CHARS = 16
#: Límites del texto capturado (solo con la captura activa).
QUERY_PREVIEW_CHARS = 1000
ANSWER_PREVIEW_CHARS = 2000
CHUNK_PREVIEW_CHARS = 300
LOG_PREVIEW_CHARS = 200
#: Sustituto de un texto conocido (la consulta, una ruta) dentro de una traza.
REMOVED = "[retirado]"

_capture_content = False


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
# El orden importa: un IBAN contiene tiradas de dígitos que el patrón de
# teléfono también reconocería, y un DNI que empieza por 6-9 tiene 8 cifras.
_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"), "[EMAIL]"),
    # IBAN español (ES + 22 cifras) en cualquier caja, agrupado o no.
    (re.compile(r"\bES\d{2}(?:[ -]?\d{4}){5}\b", re.IGNORECASE), "[IBAN]"),
    # IBAN de otros países: el estándar los escribe en mayúsculas, y exigirlas
    # evita confundir "ab12 para cada" con un IBAN.
    (re.compile(r"\b[A-Z]{2}\d{2}(?:[ -]?[A-Z0-9]{4}){2,7}(?:[ -]?[A-Z0-9]{1,3})?\b"), "[IBAN]"),
    # NIE: X/Y/Z + 7 cifras + letra de control (sin I, Ñ, O ni U).
    (re.compile(r"\b[XYZ][ -]?\d{7}[ -]?[A-HJ-NP-TV-Z]\b", re.IGNORECASE), "[NIE]"),
    # DNI: 8 cifras (con o sin puntos de millar) + letra de control.
    (re.compile(r"\b\d{2}\.?\d{3}\.?\d{3}[ -]?[A-HJ-NP-TV-Z]\b", re.IGNORECASE), "[DNI]"),
    # Teléfono español (9 cifras que empiezan por 6-9), con prefijo opcional.
    # Separadores: espacio o guion; no el punto, que en un texto jurídico es
    # el de los millares ("600.000.000 euros").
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
    """Sustituye emails, IBAN, NIE, DNI y teléfonos por un marcador.

    Es una red de patrones, no un detector de datos personales: un nombre, una
    dirección o un número escrito de otra forma pasan intactos. Por eso el texto
    solo sale con la captura activa, que es para depurar.
    """
    for pattern, placeholder in _PII_PATTERNS:
        text = pattern.sub(placeholder, text)
    return text


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def preview(text: str, limit: int) -> str:
    """El texto redactado y truncado (se redacta antes de cortar: un DNI partido
    por la mitad ya no se reconoce, pero sigue siendo media identidad)."""
    return _truncate(redact_pii(text), limit)


# --- Huellas y descripciones ------------------------------------------------
def fingerprint(text: str) -> str:
    """Huella estable de un texto: sha256 truncado del texto normalizado.

    Se normaliza como la clave de la caché de respuestas (espacios y
    mayúsculas), así que dos formulaciones triviales de la misma pregunta
    comparten huella. Estable entre procesos y despliegues: no lleva sal.
    """
    normalized = " ".join(text.split()).lower()
    digest = hashlib.sha256(normalized.encode("utf-8", errors="surrogatepass"))
    return digest.hexdigest()[:FINGERPRINT_CHARS]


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


#: Id de un documento local: ``local:<slug del nombre>-<8 hex de la ruta
#: relativa>`` (ver :func:`normarag.ingestion.local.local_doc_id`), seguido o
#: no del resto del id de artículo o de fragmento (``#art-14#c0``).
_LOCAL_ID = re.compile(r"^local:(?:[a-z0-9-]*-)?(?P<hash>[0-9a-f]{8})(?=#|$)")


def safe_id(identifier: str) -> str:
    """El identificador tal como puede salir por telemetría.

    Los ids del BOE y de arXiv son públicos y salen tal cual. El de un
    documento local lleva un slug del nombre del fichero, que puede ser un dato
    personal: sale solo el hash (``local:1a2b3c4d``), que lo localiza en el
    registro. Con la captura activa, el id completo con la PII redactada.
    """
    if _capture_content:
        return redact_pii(identifier)
    return _LOCAL_ID.sub(r"local:\g<hash>", identifier, count=1)


def describe_path(path: str | bytes | os.PathLike[str] | None) -> str:
    """Una ruta local tal como puede salir en un log: ``ruta:<8 hex>``.

    El hash es el sha256 de los bytes de la ruta tal como se escribió, así que
    el operador puede comprobar a qué ruta corresponde
    (``printf %s RUTA | sha256sum | cut -c1-8``). Con la captura activa, la ruta
    con la PII redactada.
    """
    if path is None:
        return "ruta:?"
    raw = os.fsencode(path)
    if _capture_content:
        return redact_pii(raw.decode("utf-8", errors="replace"))
    return "ruta:" + hashlib.sha256(raw).hexdigest()[:8]


# --- Excepciones ------------------------------------------------------------
def scrub(text: str, secrets: Iterable[str]) -> str:
    """Retira de ``text`` cada aparición literal de los textos conocidos."""
    # Los más largos primero: una ruta contiene su nombre de fichero.
    for secret in sorted({s for s in secrets if s and len(s) >= 3}, key=len, reverse=True):
        text = text.replace(secret, REMOVED)
    return text


def exception_text(exc: BaseException, *, secrets: Iterable[str] = ()) -> str:
    """La traza completa de ``exc`` (encadenadas incluidas), saneada para un log.

    El mensaje de una excepción no lo escribe este proyecto: un ``OSError``
    lleva la ruta del fichero, un error de SQLAlchemy sus parámetros y un
    proveedor LLM puede devolver parte del prompt. Se retiran los textos
    conocidos (``secrets``: la consulta, los fragmentos, la ruta) y se redacta
    la PII básica. Con la captura activa solo se redacta.
    """
    text = "".join(traceback.format_exception(exc)).rstrip()
    if not _capture_content:
        text = scrub(text, secrets)
    return redact_pii(text)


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
