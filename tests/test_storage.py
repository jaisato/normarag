"""Tests del almacén de crudos (local y MinIO con cliente doble)."""

from __future__ import annotations

from pathlib import Path

from normarag.config import Settings
from normarag.ingestion.storage import LocalRawStore, MinioRawStore, build_raw_store


def test_local_guarda_y_devuelve_la_ruta(tmp_path: Path) -> None:
    store = LocalRawStore(tmp_path)
    ruta = store.save("boe", "BOE-A-2026-1", b"<xml/>")
    assert Path(ruta).read_bytes() == b"<xml/>"
    assert ruta.endswith("raw/boe/BOE-A-2026-1.xml")


def test_local_sanea_separadores(tmp_path: Path) -> None:
    store = LocalRawStore(tmp_path)
    ruta = store.save("arxiv", "2401.12345/v2", b"x", suffix=".txt")
    assert "/v2" not in Path(ruta).name


class FakeS3:
    def __init__(self) -> None:
        self.objetos: dict[str, bytes] = {}
        self.buckets: set[str] = set()

    def head_bucket(self, Bucket: str) -> None:
        if Bucket not in self.buckets:
            raise RuntimeError("NoSuchBucket")

    def create_bucket(self, Bucket: str) -> None:
        self.buckets.add(Bucket)

    def put_object(self, Bucket: str, Key: str, Body: bytes) -> None:
        self.objetos[f"{Bucket}/{Key}"] = Body


def test_minio_sube_con_clave_estable() -> None:
    settings = Settings(_env_file=None, minio_bucket="crudos")
    fake = FakeS3()
    store = MinioRawStore(settings, client=fake)
    clave = store.save("boe", "BOE-A-2026-1", b"<xml/>", suffix=".consolidado.xml")
    assert clave == "s3://crudos/raw/boe/BOE-A-2026-1.consolidado.xml"
    assert fake.objetos["crudos/raw/boe/BOE-A-2026-1.consolidado.xml"] == b"<xml/>"


def test_build_elige_backend_por_configuracion(tmp_path: Path) -> None:
    local = build_raw_store(Settings(_env_file=None, data_dir=tmp_path))
    assert isinstance(local, LocalRawStore)
    minio = build_raw_store(Settings(_env_file=None, raw_store_backend="minio"))
    assert isinstance(minio, MinioRawStore)
