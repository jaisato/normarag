"""Tests de /ready y del diagnóstico de fallos de dependencia."""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from normarag.api.app import _describe_check_error, create_app
from normarag.config import Settings, get_settings


def test_health_no_comprueba_dependencias() -> None:
    """Liveness: dice que el proceso responde, nada más."""
    app = create_app()
    with TestClient(app) as client:
        cuerpo = client.get("/health").json()
    assert cuerpo["status"] == "ok"


def _ready(monkeypatch: pytest.MonkeyPatch, *, qdrant_ok: bool) -> httpx.Response:
    """Llama a /ready con un cliente Qdrant doble (sin red ni hilos de fondo)."""

    class FakeClient:
        def collection_exists(self, nombre: str) -> bool:
            if not qdrant_ok:
                raise RuntimeError("connection refused")
            return True

    monkeypatch.setattr(
        "normarag.indexing.collection.get_client", lambda settings: FakeClient()
    )
    settings = Settings(_env_file=None, postgres_dsn="sqlite://")
    app = create_app(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as client:
        return client.get("/ready")


def test_ready_verde_con_las_dependencias_sanas(monkeypatch: pytest.MonkeyPatch) -> None:
    respuesta = _ready(monkeypatch, qdrant_ok=True)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["ready"] is True
    assert cuerpo["checks"] == {"qdrant": "ok", "registro": "ok"}


def test_ready_rojo_si_falla_una_dependencia(monkeypatch: pytest.MonkeyPatch) -> None:
    """Una dependencia caída basta para no estar listo, y se identifica cuál.

    Con 503 y no 200: el HEALTHCHECK de la imagen y el smoke test del
    despliegue usan ``curl -f``, que solo falla ante un código de error.
    """
    respuesta = _ready(monkeypatch, qdrant_ok=False)
    assert respuesta.status_code == 503
    cuerpo = respuesta.json()
    assert cuerpo["ready"] is False
    assert cuerpo["checks"]["registro"] == "ok"
    assert "no acepta conexiones" in cuerpo["checks"]["qdrant"]


def test_openapi_documenta_el_503_de_ready_con_el_mismo_cuerpo() -> None:
    app = create_app(Settings(_env_file=None, postgres_dsn="sqlite://"))
    respuestas = app.openapi()["paths"]["/ready"]["get"]["responses"]
    esquema = {"$ref": "#/components/schemas/ReadyResponse"}
    for codigo in ("200", "503"):
        assert respuestas[codigo]["content"]["application/json"]["schema"] == esquema


def test_credenciales_rechazadas_dan_una_pista_accionable() -> None:
    """Regresión: 'error: OperationalError' obligaba a depurar a ciegas.

    El caso más probable en este proyecto es rotar la contraseña sobre un
    volumen de Postgres ya inicializado: POSTGRES_PASSWORD solo actúa al crear
    el directorio de datos, así que la base conserva la anterior.
    """

    class OperationalError(Exception):
        pass

    exc = OperationalError(
        'connection failed: FATAL:  password authentication failed for user "normarag"'
    )
    descripcion = _describe_check_error(exc)
    assert "OperationalError" in descripcion
    assert "rotado" in descripcion
    assert "make rotate-secrets" in descripcion


@pytest.mark.parametrize(
    ("mensaje", "esperado"),
    [
        ("connection refused", "no acepta conexiones"),
        ("could not translate host name 'postgres'", "no resuelve"),
        ('database "normarag" does not exist', "no existen"),
        ("connection timeout expired", "no respondió a tiempo"),
    ],
)
def test_otras_causas_reconocidas(mensaje: str, esperado: str) -> None:
    assert esperado in _describe_check_error(RuntimeError(mensaje))


def test_causa_desconocida_no_inventa_pista() -> None:
    """Sin causa reconocida, mejor el tipo pelado que una pista equivocada."""
    assert _describe_check_error(RuntimeError("algo raro")) == "error: RuntimeError"


def test_no_se_filtran_datos_de_conexion() -> None:
    """/ready es anónimo: no puede devolver host, puerto ni DSN."""
    exc = RuntimeError(
        'connection to server at "172.31.0.5", port 5432 failed: '
        "password authentication failed for user \"normarag\""
    )
    descripcion = _describe_check_error(exc)
    assert "172.31.0.5" not in descripcion
    assert "5432" not in descripcion
