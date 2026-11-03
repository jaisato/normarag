"""El almacén de crudos contra un S3 de verdad (opcional, sin dobles).

Se salta salvo que ``S3_TEST_ENDPOINT`` apunte a un servicio S3 compatible, como el
``rustfs`` del stack local::

    docker compose up -d --wait rustfs
    S3_TEST_ENDPOINT=http://localhost:9000 \\
    S3_TEST_SECRET_KEY=$(grep '^RUSTFS_SECRET_KEY=' .env | cut -d= -f2-) \\
      pytest -q tests/test_storage_s3_integration.py

``S3_TEST_ACCESS_KEY`` vale ``normarag`` si no se define. Cada test usa un bucket
propio con nombre aleatorio y lo borra al terminar. Las variables no llevan el
prefijo ``NORMARAG_`` porque ``conftest`` las quita del entorno antes de cada test.

Cada test corre dos veces, con la configuración en el entorno como la recibe un
contenedor: con los nombres de ahora (``NORMARAG_S3_*`` y backend ``s3``) y con
los de antes (``NORMARAG_MINIO_*`` y backend ``minio``), que siguen valiendo.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from normarag.config import Settings
from normarag.ingestion.storage import S3RawStore, build_raw_store

ENDPOINT = os.environ.get("S3_TEST_ENDPOINT", "")

#: Backend y prefijo de las variables en cada pasada.
CONFIGURACIONES = {
    "nombres-nuevos": ("s3", "NORMARAG_S3_"),
    "nombres-antiguos": ("minio", "NORMARAG_MINIO_"),
}

pytestmark = pytest.mark.skipif(
    not ENDPOINT, reason="define S3_TEST_ENDPOINT para probar contra un S3 de verdad"
)


def _cliente(settings: Settings) -> Any:
    boto3 = pytest.importorskip("boto3")
    return boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=settings.s3_secret_key,
    )


def _leer(settings: Settings, clave: str) -> bytes:
    respuesta = _cliente(settings).get_object(Bucket=settings.s3_bucket, Key=clave)
    contenido: bytes = respuesta["Body"].read()
    return contenido


@pytest.fixture(params=sorted(CONFIGURACIONES))
def ajustes(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    pytest.importorskip("boto3")
    secreto = os.environ.get("S3_TEST_SECRET_KEY", "")
    if not secreto:
        pytest.fail("con S3_TEST_ENDPOINT hace falta también S3_TEST_SECRET_KEY")
    backend, prefijo = CONFIGURACIONES[request.param]
    monkeypatch.setenv("NORMARAG_RAW_STORE_BACKEND", backend)
    for sufijo, valor in {
        "ENDPOINT": ENDPOINT,
        "ACCESS_KEY": os.environ.get("S3_TEST_ACCESS_KEY", "normarag"),
        "SECRET_KEY": secreto,
        "BUCKET": f"normarag-test-{uuid.uuid4().hex[:12]}",
    }.items():
        monkeypatch.setenv(prefijo + sufijo, valor)
    settings = Settings(_env_file=None)
    assert settings.raw_store_backend == "s3"
    yield settings
    cliente = _cliente(settings)
    try:
        objetos = cliente.list_objects_v2(Bucket=settings.s3_bucket).get("Contents", [])
    except cliente.exceptions.NoSuchBucket:
        return
    for objeto in objetos:
        cliente.delete_object(Bucket=settings.s3_bucket, Key=objeto["Key"])
    cliente.delete_bucket(Bucket=settings.s3_bucket)


def test_crea_el_bucket_y_guarda_el_crudo(ajustes: Settings) -> None:
    store = build_raw_store(ajustes)
    assert isinstance(store, S3RawStore)
    contenido = "<texto>Artículo 1. Ámbito de aplicación</texto>".encode()

    uri = store.save("boe", "BOE-A-2026-1", contenido, suffix=".consolidado.xml")

    clave = "raw/boe/BOE-A-2026-1.consolidado.xml"
    assert uri == f"s3://{ajustes.s3_bucket}/{clave}"
    assert _leer(ajustes, clave) == contenido


def test_otro_proceso_reutiliza_el_bucket_y_sobrescribe_la_clave(ajustes: Settings) -> None:
    S3RawStore(ajustes).save("boe", "BOE-A-2026-2", b"<v1/>")
    # Otra instancia (otro proceso): el bucket ya existe y la clave se reescribe.
    S3RawStore(ajustes).save("boe", "BOE-A-2026-2", b"<v2/>")

    assert _leer(ajustes, "raw/boe/BOE-A-2026-2.xml") == b"<v2/>"
    listado = _cliente(ajustes).list_objects_v2(Bucket=ajustes.s3_bucket)
    assert [o["Key"] for o in listado["Contents"]] == ["raw/boe/BOE-A-2026-2.xml"]


def test_ids_con_barra_y_con_caracteres_no_ascii(ajustes: Settings) -> None:
    store = S3RawStore(ajustes)
    assert store.save("arxiv", "hep-th/12345", b"%PDF-1.4 a", suffix=".pdf").endswith(
        "/raw/arxiv/hep-th_12345.pdf"
    )
    store.save("local", "nómina-ñandú", b"%PDF-1.4 b", suffix=".pdf")

    assert _leer(ajustes, "raw/arxiv/hep-th_12345.pdf") == b"%PDF-1.4 a"
    assert _leer(ajustes, "raw/local/nómina-ñandú.pdf") == b"%PDF-1.4 b"


def test_una_clave_secreta_incorrecta_falla_sin_escribir(ajustes: Settings) -> None:
    from botocore.exceptions import ClientError

    # Una clave cualquiera generada aquí, que no es la del servidor.
    erronea = ajustes.model_copy(update={"s3_secret_key": uuid.uuid4().hex})
    with pytest.raises(ClientError):
        S3RawStore(erronea).save("boe", "BOE-A-2026-3", b"<xml/>")

    cliente = _cliente(ajustes)
    with pytest.raises(cliente.exceptions.NoSuchBucket):
        cliente.list_objects_v2(Bucket=ajustes.s3_bucket)
