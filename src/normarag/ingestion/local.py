"""Conector de ficheros locales: PDF e imágenes de un directorio o de rutas sueltas.

Es la vía para documentos que no están en el BOE: un convenio escaneado, una
ordenanza en PDF, una resolución fotografiada. Descubre los ficheros con
formato admitido y les asigna un identificador estable; la extracción (capa
de texto u OCR) vive en :mod:`normarag.processing.ocr` y la estructuración en
:mod:`normarag.processing.plaintext`.

Solo se usa desde el CLI y el worker (``--source local --path``): el operador
elige las rutas. No se expone por la API a propósito, porque una ruta
arbitraria del servidor en el cuerpo de una petición exige confinamiento y
comprobaciones TOCTOU que aquí no aportan nada.

**Identificador** (``local:<slug>-<8 hex>``): el hash es el de la ruta
*relativa a la raíz* de la ingesta (el directorio pasado en ``--path``; para un
fichero suelto, su nombre), no el de la ruta absoluta. El mismo buzón da los
mismos ids desde el host (``data/inbox``) y desde el contenedor
(``/app/data/inbox``), y mover la carpeta entera no duplica el índice.
Renombrar o mover un fichero *dentro* de la raíz sí le da un id nuevo: se
indexa como documento nuevo y el anterior sigue en el índice hasta que se
borre (ver README > Ingesta local y OCR).

**Recorrido**: no entra en directorios ocultos (``.git``, ``.Trash``...), no
sigue enlaces simbólicos a directorios, ignora los ficheros que, resueltos,
caen fuera de la raíz (un enlace en el buzón no puede traer ficheros de otra
parte del servidor) o que no se pueden resolver (un enlace en bucle), y lee
cada fichero sin seguir enlaces y comprobando su tamaño antes de cargarlo
(:func:`read_local_file`).

**Logs**: ni rutas ni nombres de fichero, que en un buzón de documentos suelen
ser datos personales (``clientes/Ana García/nómina.pdf``). Un fichero aparece
como su id sin el nombre (``local:1a2b3c4d``, que lo localiza en el registro)
y una ruta, como su hash (:func:`normarag.privacy.describe_path`). Con
``NORMARAG_TELEMETRY_CAPTURE_CONTENT``, con la PII básica redactada.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import stat
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePath

from normarag.privacy import (
    SafeMessageError,
    capture_content_enabled,
    describe_path,
    error_type,
    redact_pii,
    safe_id,
)
from normarag.processing.ocr import SUPPORTED_SUFFIXES, InvalidDocumentError

logger = logging.getLogger("normarag.ingestion.local")

SOURCE = "local"
#: La columna ``documents.id`` del registro es ``String(64)`` (Postgres la
#: aplica; SQLite no, así que los tests no lo detectarían). "local:" (6) + slug
#: + "-" + 8 hex = 55 como máximo.
_SLUG_MAX_CHARS = 40
#: Longitud máxima del identificador completo, para que no se desvíe del esquema.
DOC_ID_MAX_CHARS = 64


class LocalPathError(ValueError):
    """Una ruta de ``--path`` que no sirve: un error de uso, no de un documento.

    El CLI lo muestra en una línea (``error: ...``, código 2) y sin traza: es la
    respuesta al operador sobre lo que escribió. En el log del worker (con
    ``--enqueue``) sale saneado, como cualquier otra excepción.
    """


class LocalPathNotFoundError(LocalPathError, FileNotFoundError):
    """La ruta no existe."""


class DuplicateLocalIdError(SafeMessageError, LocalPathError):
    """Dos ficheros de raíces distintas tendrían el mismo identificador.

    No son rutas que haya escrito el operador sino ficheros encontrados en el
    buzón: el mensaje los nombra por su seudónimo (``ruta:<hex>``, que
    ``python -m normarag.privacy ruta`` calcula para una ruta candidata) y el id
    por el suyo. Es un mensaje seguro: sale igual en el CLI y en el log del worker.
    """


class FileTooLargeError(InvalidDocumentError):
    """El fichero pasa del tamaño máximo (se detecta sin leerlo)."""

    def __init__(self, size: int, max_bytes: int) -> None:
        super().__init__(
            f"{size / 1_048_576:.1f} MB, más que el máximo de {max_bytes / 1_048_576:.0f} MB "
            "(NORMARAG_LOCAL_MAX_FILE_MB)"
        )
        self.size = size
        self.max_bytes = max_bytes


def printable_name(name: str) -> str:
    """El nombre tal cual si es UTF-8; si no, con U+FFFD en los bytes inválidos.

    Un nombre de fichero que no es UTF-8 llega a Python con *surrogates*
    (PEP 383), que ni ``str.encode("utf-8")`` ni psycopg ni el JSON del payload
    de Qdrant aceptan: es lo que va al registro, al payload y a los logs.
    """
    return os.fsencode(name).decode("utf-8", errors="replace")


@dataclass(slots=True, frozen=True)
class LocalFile:
    """Fichero admitido con su identificador de documento."""

    path: Path  #: ruta resuelta
    doc_id: str
    #: Ruta relativa a la raíz de la ingesta (POSIX) de la que sale el id.
    relative: str = ""

    @property
    def suffix(self) -> str:
        """Extensión en minúsculas (".pdf", ".png"...)."""
        return self.path.suffix.lower()

    @property
    def name(self) -> str:
        """Nombre del fichero apto para registro, payload y logs."""
        return printable_name(self.path.name)

    @property
    def title(self) -> str:
        """Título del documento: el nombre sin extensión."""
        return printable_name(self.path.stem)

    @property
    def raw_id(self) -> str:
        """Nombre del crudo en el almacén: el id sin ``local:``.

        El prefijo de la fuente ya es el directorio (``raw/local/``), igual que
        arXiv guarda ``raw/arxiv/<id>.txt`` para el documento ``arxiv:<id>``, y
        así el nombre del fichero no lleva dos puntos (clave S3 más limpia).
        """
        return self.doc_id.removeprefix(f"{SOURCE}:")

    @property
    def log_label(self) -> str:
        """Cómo aparece el fichero en logs: ``local:1a2b3c4d (.pdf)``.

        El id sin el nombre (el registro guarda el id completo y el nombre) y la
        extensión. Con la captura de contenido activa, el id completo y la ruta
        relativa a la raíz, con la PII básica redactada.
        """
        if capture_content_enabled():
            return f"{redact_pii(self.doc_id)} ({redact_pii(self.relative or self.name)})"
        return f"{safe_id(self.doc_id)} ({self.suffix or 'sin extensión'})"

    @property
    def private_strings(self) -> tuple[str, ...]:
        """Lo que identifica al fichero y no puede salir en una traza de error:
        su ruta, su ruta relativa, su nombre y su título (tal cual y en la forma
        imprimible, si no es UTF-8), y el id completo y el nombre de su crudo
        (``raw/local/<raw_id>.pdf``), que llevan el nombre."""
        return (
            str(self.path),
            self.relative,
            self.path.name,
            self.path.stem,
            self.name,
            self.title,
            self.doc_id,
            self.raw_id,
        )


def local_doc_id(relative: str | PurePath) -> str:
    """``local:<slug del nombre>-<8 hex del sha256 de la ruta relativa>``.

    ``relative`` es la ruta relativa a la raíz de la ingesta (o el nombre, para
    un fichero suelto). Estable entre ejecuciones y entre máquinas (misma ruta
    relativa => mismo id; si el contenido cambia, el registro lo detecta por
    hash y el indexador barre la versión anterior) y legible en logs, registro
    y payload. El hash distingue dos ficheros con el mismo nombre en carpetas
    distintas de la raíz. Se calcula sobre los bytes del nombre
    (``os.fsencode``): un nombre que no es UTF-8 no puede tumbar el lote.
    """
    posix = PurePath(relative).as_posix()
    digest = hashlib.sha256(os.fsencode(posix)).hexdigest()[:8]
    stem = printable_name(PurePath(posix).stem)
    ascii_stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_stem).strip("-")[:_SLUG_MAX_CHARS].rstrip("-")
    return f"{SOURCE}:{slug or 'documento'}-{digest}"


def _log_walk_error(error: OSError) -> None:
    logger.warning("No se puede recorrer %s: %s", describe_path(error.filename), error.strerror)


def _walk(base: Path, *, recursive: bool) -> Iterator[Path]:
    """Ficheros admitidos bajo ``base`` (ya resuelta), resueltos y dentro de ella."""
    for dirpath, dirnames, filenames in os.walk(base, onerror=_log_walk_error):
        # Sin directorios ocultos y, sin recursión, sin ninguno. os.walk no
        # entra en los enlaces simbólicos a directorios (followlinks=False).
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".")) if recursive else []
        for filename in sorted(filenames):
            if filename.startswith(".") or Path(filename).suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            candidate = Path(dirpath) / filename
            try:
                resolved = candidate.resolve()
                inside = resolved.is_relative_to(base)
                # is_file() descarta enlaces rotos, FIFOs y dispositivos.
                regular = inside and resolved.is_file()
            except (OSError, RuntimeError) as exc:
                # Un enlace en bucle (RuntimeError en Python 3.12, OSError ELOOP
                # después) o un fichero que no se puede consultar: se avisa y se
                # sigue. Abortaba el lote, y el mensaje llevaba la ruta.
                logger.warning(
                    "Se ignora %s: no se puede resolver (%s)",
                    describe_path(candidate),
                    error_type(exc),
                )
                continue
            if not inside:
                logger.warning(
                    "Se ignora %s: es un enlace a %s, fuera de %s",
                    describe_path(candidate),
                    describe_path(resolved),
                    describe_path(base),
                )
                continue
            if regular:
                yield resolved


def discover_local_files(paths: Iterable[str | Path], *, recursive: bool = True) -> list[LocalFile]:
    """Ficheros admitidos bajo cada ruta (fichero o directorio), ordenados y sin repetir.

    Un fichero suelto con formato no admitido es un error (quien lo pidió se
    equivocó de fichero); dentro de un directorio simplemente se ignora: un
    ``.txt`` o un ``.docx`` en el buzón no deben tumbar la ingesta del resto.

    Raises:
        LocalPathNotFoundError: si una ruta no existe (es un ``FileNotFoundError``).
        LocalPathError: si una ruta es un fichero con formato no admitido.
        DuplicateLocalIdError: si dos ficheros distintos tendrían el mismo id
            (misma ruta relativa en dos raíces).
    """
    found: dict[Path, LocalFile] = {}
    owners: dict[str, Path] = {}
    for raw in paths:
        root = Path(raw).expanduser()
        candidates: list[tuple[Path, str]]
        if root.is_dir():
            base = root.resolve()
            candidates = [
                (path, path.relative_to(base).as_posix())
                for path in _walk(base, recursive=recursive)
            ]
            if not candidates:
                logger.warning("Sin ficheros admitidos en %s", describe_path(root))
        elif root.is_file():
            if root.suffix.lower() not in SUPPORTED_SUFFIXES:
                raise LocalPathError(
                    f"Formato no admitido: {printable_name(str(root))} "
                    f"(admitidos: {', '.join(sorted(SUPPORTED_SUFFIXES))})"
                )
            resolved = root.resolve()
            candidates = [(resolved, resolved.name)]
        else:
            raise LocalPathNotFoundError(f"No existe: {printable_name(str(root))}")
        for resolved, relative in candidates:
            if resolved in found:
                continue
            doc_id = local_doc_id(relative)
            previous = owners.setdefault(doc_id, resolved)
            if previous != resolved:
                raise DuplicateLocalIdError(
                    f"{describe_path(previous)} y {describe_path(resolved)} tendrían el "
                    f"mismo identificador ({safe_id(doc_id)}): tienen la misma ruta "
                    "relativa a su raíz. Ingiérelos desde una raíz común o renombra uno."
                )
            found[resolved] = LocalFile(path=resolved, doc_id=doc_id, relative=relative)
    return [found[key] for key in sorted(found)]


def read_local_file(path: Path, *, max_bytes: int) -> bytes:
    """Contenido del fichero, comprobando su tamaño ANTES de leerlo.

    Se abre sin seguir enlaces (``O_NOFOLLOW``) y sin bloquearse
    (``O_NONBLOCK``): entre el descubrimiento y la lectura, quien tenga acceso
    al buzón podría cambiar el fichero por un enlace a otra parte o por una
    FIFO que dejaría al worker esperando para siempre.

    Raises:
        FileTooLargeError: si pasa de ``max_bytes``.
        InvalidDocumentError: si ya no es un fichero regular.
        OSError: si no se puede abrir (permisos, desaparecido, es un enlace...).
    """
    flags = os.O_RDONLY
    for name in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):
        flags |= getattr(os, name, 0)
    with os.fdopen(os.open(path, flags), "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise InvalidDocumentError("no es un fichero regular")
        if info.st_size > max_bytes:
            raise FileTooLargeError(info.st_size, max_bytes)
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:  # creció mientras se leía
        raise FileTooLargeError(len(data), max_bytes)
    return data
