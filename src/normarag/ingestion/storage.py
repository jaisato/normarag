"""Almacén de documentos crudos (XML originales del BOE).

Arquitectura híbrida: el documento crudo se conserva íntegro para poder
re-procesar y re-indexar sin volver a descargar. En local se usa el sistema de
ficheros (``data/raw``); en producción, cualquier S3 compatible (RustFS en el
stack local de compose) con ``NORMARAG_RAW_STORE_BACKEND=s3`` (grupo opcional
``s3``). ``minio``, el nombre anterior del backend, sigue valiendo, y
``MinioRawStore`` es un alias obsoleto de :class:`S3RawStore`.
"""

from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from normarag.config import Settings

logger = logging.getLogger("normarag.ingestion.storage")


class RawDocumentStore(Protocol):
    """Interfaz mínima de un almacén de documentos crudos."""

    def save(self, source: str, doc_id: str, content: bytes, suffix: str = ".xml") -> str:
        """Guarda el contenido y devuelve la ruta/clave resultante."""
        ...


def _storage_parts(source: str, doc_id: str, suffix: str) -> tuple[str, str]:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", source):
        raise ValueError("Invalid raw document source")
    if not re.fullmatch(r"(?:\.[A-Za-z0-9_-]+)+", suffix):
        raise ValueError("Invalid raw document suffix")
    safe_id = doc_id.replace("/", "_").replace("\\", "_")
    if not safe_id or "\x00" in safe_id or safe_id in {".", ".."}:
        raise ValueError("Invalid raw document id")
    return source, safe_id + suffix


class LocalRawStore:
    """Almacén en disco local: ``{data_dir}/raw/{source}/{doc_id}.xml``."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir

    def save(self, source: str, doc_id: str, content: bytes, suffix: str = ".xml") -> str:
        source, filename = _storage_parts(source, doc_id, suffix)
        root = (self._base_dir / "raw").resolve()
        target = (root / source / filename).resolve()
        if not target.is_relative_to(root):
            raise ValueError("Raw document path escapes storage")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return str(target)


class S3RawStore:
    """Almacén en un S3 compatible (RustFS, MinIO, AWS S3...; boto3, grupo opcional ``s3``).

    Claves ``raw/{source}/{doc_id}{suffix}`` en ``settings.s3_bucket``. El
    cliente se crea de forma perezosa y el bucket se asegura una vez: importar
    este módulo no exige boto3 ni el servicio levantado — el principio de
    dependencias mínimas del proyecto.
    """

    def __init__(self, settings: Settings, client: Any = None) -> None:
        self._settings = settings
        self._client = client
        self._bucket_ready = client is not None

    def _ensure_client(self) -> Any:
        if self._client is None:
            try:
                # Import perezoso: grupo opcional "s3".
                import boto3
            except ImportError as exc:
                raise RuntimeError(
                    "El backend S3 (NORMARAG_RAW_STORE_BACKEND=s3) requiere boto3: "
                    "pip install -e '.[s3]' o usa NORMARAG_RAW_STORE_BACKEND=local"
                ) from exc
            self._client = boto3.client(
                "s3",
                endpoint_url=self._settings.s3_endpoint,
                aws_access_key_id=self._settings.s3_access_key,
                aws_secret_access_key=self._settings.s3_secret_key,
            )
        if not self._bucket_ready:
            try:
                self._client.head_bucket(Bucket=self._settings.s3_bucket)
            except Exception:
                self._client.create_bucket(Bucket=self._settings.s3_bucket)
            self._bucket_ready = True
        return self._client

    def save(self, source: str, doc_id: str, content: bytes, suffix: str = ".xml") -> str:
        source, filename = _storage_parts(source, doc_id, suffix)
        key = f"raw/{source}/{filename}"
        client = self._ensure_client()
        client.put_object(
            Bucket=self._settings.s3_bucket, Key=key, Body=content
        )
        return f"s3://{self._settings.s3_bucket}/{key}"


def build_raw_store(settings: Settings) -> RawDocumentStore:
    """Construye el almacén de crudos según ``raw_store_backend``."""
    if settings.raw_store_backend == "s3":
        return S3RawStore(settings)
    return LocalRawStore(settings.data_dir)


if TYPE_CHECKING:
    #: Alias obsoleto de :class:`S3RawStore`, su nombre anterior.
    MinioRawStore = S3RawStore
else:

    def __getattr__(name: str) -> Any:
        # ``from normarag.ingestion.storage import MinioRawStore`` sigue
        # funcionando y avisa. Es la misma clase, no una subclase: un
        # ``isinstance(store, MinioRawStore)`` vale para lo que construye
        # build_raw_store. Para mypy es un alias normal (rama de arriba), así que
        # un nombre mal escrito importado de aquí sigue siendo un error de tipos.
        if name == "MinioRawStore":
            warnings.warn(
                "MinioRawStore está obsoleto: usa S3RawStore",
                DeprecationWarning,
                stacklevel=2,
            )
            return S3RawStore
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
