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
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from normarag.processing.ocr import SUPPORTED_SUFFIXES

logger = logging.getLogger("normarag.ingestion.local")

SOURCE = "local"
#: La columna ``documents.id`` del registro es ``String(64)`` (Postgres la
#: aplica; SQLite no, así que los tests no lo detectarían). "local:" (6) + slug
#: + "-" + 8 hex = 55 como máximo.
_SLUG_MAX_CHARS = 40
#: Longitud máxima del identificador completo, para que no se desvíe del esquema.
DOC_ID_MAX_CHARS = 64


@dataclass(slots=True, frozen=True)
class LocalFile:
    """Fichero admitido con su identificador de documento."""

    path: Path
    doc_id: str

    @property
    def suffix(self) -> str:
        """Extensión en minúsculas (".pdf", ".png"...)."""
        return self.path.suffix.lower()

    @property
    def raw_id(self) -> str:
        """Nombre del crudo en el almacén: el id sin ``local:``.

        El prefijo de la fuente ya es el directorio (``raw/local/``), igual que
        arXiv guarda ``raw/arxiv/<id>.txt`` para el documento ``arxiv:<id>``, y
        así el nombre del fichero no lleva dos puntos (clave S3 más limpia).
        """
        return self.doc_id.removeprefix(f"{SOURCE}:")


def local_doc_id(path: Path) -> str:
    """``local:<slug del nombre>-<8 hex del sha256 de la ruta absoluta>``.

    Estable entre ejecuciones (misma ruta => mismo id; si el contenido cambia,
    el registro lo detecta por hash y el indexador barre la versión anterior)
    y legible en logs, registro y payload. El sufijo evita que dos ficheros
    con el mismo nombre en carpetas distintas se pisen.
    """
    resolved = path.expanduser().resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:8]
    ascii_stem = (
        unicodedata.normalize("NFKD", resolved.stem).encode("ascii", "ignore").decode().lower()
    )
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_stem).strip("-")[:_SLUG_MAX_CHARS].rstrip("-")
    return f"{SOURCE}:{slug or 'documento'}-{digest}"


def _is_candidate(path: Path) -> bool:
    return (
        path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def discover_local_files(paths: Iterable[str | Path], *, recursive: bool = True) -> list[LocalFile]:
    """Ficheros admitidos bajo cada ruta (fichero o directorio), ordenados y sin repetir.

    Un fichero suelto con formato no admitido es un error (quien lo pidió se
    equivocó de fichero); dentro de un directorio simplemente se ignora: un
    ``.txt`` o un ``.docx`` en el buzón no deben tumbar la ingesta del resto.

    Raises:
        FileNotFoundError: si una ruta no existe.
        ValueError: si una ruta es un fichero con formato no admitido.
    """
    found: dict[Path, LocalFile] = {}
    for raw in paths:
        root = Path(raw).expanduser()
        if root.is_dir():
            pattern = root.rglob("*") if recursive else root.glob("*")
            candidates = sorted(p for p in pattern if _is_candidate(p))
            if not candidates:
                logger.warning("Sin ficheros admitidos en %s", root)
        elif root.is_file():
            if root.suffix.lower() not in SUPPORTED_SUFFIXES:
                raise ValueError(
                    f"Formato no admitido: {root} "
                    f"(admitidos: {', '.join(sorted(SUPPORTED_SUFFIXES))})"
                )
            candidates = [root]
        else:
            raise FileNotFoundError(root)
        for candidate in candidates:
            resolved = candidate.resolve()
            found.setdefault(resolved, LocalFile(path=resolved, doc_id=local_doc_id(resolved)))
    return [found[key] for key in sorted(found)]
