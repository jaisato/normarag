"""Tests del almacén de crudos (local y S3 con cliente doble)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from normarag.config import Settings
from normarag.ingestion import storage
from normarag.ingestion.storage import LocalRawStore, S3RawStore, build_raw_store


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


def test_s3_sube_con_clave_estable() -> None:
    settings = Settings(_env_file=None, s3_bucket="crudos")
    fake = FakeS3()
    store = S3RawStore(settings, client=fake)
    clave = store.save("boe", "BOE-A-2026-1", b"<xml/>", suffix=".consolidado.xml")
    assert clave == "s3://crudos/raw/boe/BOE-A-2026-1.consolidado.xml"
    assert fake.objetos["crudos/raw/boe/BOE-A-2026-1.consolidado.xml"] == b"<xml/>"


def test_build_elige_backend_por_configuracion(tmp_path: Path) -> None:
    local = build_raw_store(Settings(_env_file=None, data_dir=tmp_path))
    assert isinstance(local, LocalRawStore)
    s3 = build_raw_store(Settings(_env_file=None, raw_store_backend="s3"))
    assert isinstance(s3, S3RawStore)


def test_el_backend_minio_de_antes_construye_el_almacen_s3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``NORMARAG_RAW_STORE_BACKEND=minio`` (un .env anterior) no rompe nada: es S3."""
    monkeypatch.setenv("NORMARAG_RAW_STORE_BACKEND", "minio")
    assert isinstance(build_raw_store(Settings(_env_file=None)), S3RawStore)


def test_minio_raw_store_es_un_alias_obsoleto_de_s3_raw_store() -> None:
    """El nombre de antes se sigue pudiendo importar, avisa y es la misma clase:
    ``isinstance`` vale en los dos sentidos con lo que construye build_raw_store."""
    with pytest.warns(DeprecationWarning, match="usa S3RawStore"):
        from normarag.ingestion.storage import MinioRawStore
    assert MinioRawStore is S3RawStore
    store = build_raw_store(Settings(_env_file=None, raw_store_backend="s3"))
    assert isinstance(store, MinioRawStore)
    with pytest.warns(DeprecationWarning):
        assert storage.MinioRawStore is S3RawStore  # también como atributo del módulo


def test_un_nombre_que_no_existe_sigue_siendo_attribute_error() -> None:
    with pytest.raises(AttributeError, match="NoExiste"):
        _ = storage.NoExiste  # type: ignore[attr-defined]


def test_sin_boto3_el_error_dice_que_instalar_y_como_volver_a_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "boto3", None)  # import boto3 -> ImportError
    store = S3RawStore(Settings(_env_file=None))
    with pytest.raises(RuntimeError, match=r"BACKEND=s3\) requiere boto3") as error:
        store.save("boe", "BOE-A-2026-1", b"<xml/>")
    assert "NORMARAG_RAW_STORE_BACKEND=local" in str(error.value)
