"""Almacén de documentos crudos (XML originales del BOE).

Arquitectura híbrida: el documento crudo se conserva íntegro para poder
re-procesar y re-indexar sin volver a descargar. En local se usa el sistema de
ficheros (``data/raw``); en producción el destino es MinIO/S3.

TODO(jairo): implementar ``MinioRawStore`` con boto3 (no incluido en las deps
core mínimas) y snapshots automáticos de Qdrant hacia el mismo bucket.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from normarag.config import Settings


class RawDocumentStore(Protocol):
    """Interfaz mínima de un almacén de documentos crudos."""

    def save(self, source: str, doc_id: str, content: bytes, suffix: str = ".xml") -> str:
        """Guarda el contenido y devuelve la ruta/clave resultante."""
        ...


class LocalRawStore:
    """Almacén en disco local: ``{data_dir}/raw/{source}/{doc_id}.xml``."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir

    def save(self, source: str, doc_id: str, content: bytes, suffix: str = ".xml") -> str:
        safe_id = doc_id.replace("/", "_")
        target = self._base_dir / "raw" / source / f"{safe_id}{suffix}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return str(target)


class MinioRawStore:
    """Almacén en MinIO/S3 (pendiente de implementación).

    TODO(jairo): subir con boto3 al bucket ``settings.minio_bucket`` usando
    claves ``raw/{source}/{doc_id}.xml`` y versionado del bucket activado.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def save(self, source: str, doc_id: str, content: bytes, suffix: str = ".xml") -> str:
        raise NotImplementedError(
            "MinioRawStore pendiente: usa LocalRawStore o implementa el TODO(jairo)"
        )


def build_raw_store(settings: Settings) -> RawDocumentStore:
    """Construye el almacén de crudos según configuración (local por defecto)."""
    return LocalRawStore(settings.data_dir)
