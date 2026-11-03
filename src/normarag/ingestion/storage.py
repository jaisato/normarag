"""Almacén de documentos crudos (XML originales del BOE).

Arquitectura híbrida: el documento crudo se conserva íntegro para poder
re-procesar y re-indexar sin volver a descargar. En local se usa el sistema de
ficheros (``data/raw``); en producción, cualquier S3 compatible (RustFS en el
stack local de compose) vía el backend ``minio``, nombre que se conserva por
compatibilidad (``NORMARAG_RAW_STORE_BACKEND=minio``, grupo opcional ``s3``).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Protocol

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


class MinioRawStore:
    """Almacén en un S3 compatible (RustFS, MinIO, AWS S3...; boto3, grupo opcional ``s3``).

    Claves ``raw/{source}/{doc_id}{suffix}`` en ``settings.minio_bucket``. El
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
            except ImportError as exc:  # pragma: no cover - mensaje, no lógica
                raise RuntimeError(
                    "El backend S3 (NORMARAG_RAW_STORE_BACKEND=minio) requiere boto3: "
                    "pip install -e '.[s3]' o usa NORMARAG_RAW_STORE_BACKEND=local"
                ) from exc
            self._client = boto3.client(
                "s3",
                endpoint_url=self._settings.minio_endpoint,
                aws_access_key_id=self._settings.minio_access_key,
                aws_secret_access_key=self._settings.minio_secret_key,
            )
        if not self._bucket_ready:
            try:
                self._client.head_bucket(Bucket=self._settings.minio_bucket)
            except Exception:
                self._client.create_bucket(Bucket=self._settings.minio_bucket)
            self._bucket_ready = True
        return self._client

    def save(self, source: str, doc_id: str, content: bytes, suffix: str = ".xml") -> str:
        source, filename = _storage_parts(source, doc_id, suffix)
        key = f"raw/{source}/{filename}"
        client = self._ensure_client()
        client.put_object(
            Bucket=self._settings.minio_bucket, Key=key, Body=content
        )
        return f"s3://{self._settings.minio_bucket}/{key}"


def build_raw_store(settings: Settings) -> RawDocumentStore:
    """Construye el almacén de crudos según ``raw_store_backend``."""
    if settings.raw_store_backend == "minio":
        return MinioRawStore(settings)
    return LocalRawStore(settings.data_dir)
