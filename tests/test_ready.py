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


# --- Sonda compartida y caché corta (api/readiness.py) ----------------------


class _Reloj:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class _ClienteContado:
    """Cliente Qdrant doble que cuenta construcciones, llamadas y cierres."""

    construidos = 0

    def __init__(self, *, ok: bool = True) -> None:
        type(self).construidos += 1
        self.ok = ok
        self.llamadas = 0
        self.cerrado = False

    def collection_exists(self, nombre: str) -> bool:
        self.llamadas += 1
        if not self.ok:
            raise RuntimeError("connection refused")
        return True

    def close(self) -> None:
        self.cerrado = True


def _app_con_sonda(monkeypatch: pytest.MonkeyPatch, *, ttl: float = 5.0):
    """App cuya sonda usa un reloj falso; devuelve (app, reloj, clientes)."""
    from normarag.api.readiness import ReadinessProbe

    _ClienteContado.construidos = 0
    clientes: list[_ClienteContado] = []

    def _fabrica(settings: Settings) -> _ClienteContado:
        cliente = _ClienteContado()
        clientes.append(cliente)
        return cliente

    monkeypatch.setattr("normarag.indexing.collection.get_client", _fabrica)
    settings = Settings(_env_file=None, postgres_dsn="sqlite://", ready_cache_ttl_seconds=ttl)
    app = create_app(settings)
    reloj = _Reloj()
    app.state.readiness = ReadinessProbe(settings, ttl_seconds=ttl, clock=reloj)
    return app, reloj, clientes


def test_los_sondeos_dentro_del_ttl_no_vuelven_a_preguntar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HEALTHCHECK, smoke test y orquestador sondean a la vez: un viaje por ventana."""
    app, reloj, clientes = _app_con_sonda(monkeypatch, ttl=5.0)
    with TestClient(app) as client:
        for reloj.t in (0.0, 1.0, 4.9):
            assert client.get("/ready").status_code == 200
        assert clientes[0].llamadas == 1
        reloj.t = 5.0  # TTL vencido: se vuelve a comprobar
        assert client.get("/ready").status_code == 200
        assert clientes[0].llamadas == 2


def test_el_cliente_y_el_motor_se_crean_una_sola_vez(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regresión: cada /ready construía un QdrantClient y un engine nuevos sin cerrarlos."""
    app, reloj, clientes = _app_con_sonda(monkeypatch, ttl=0.0)
    with TestClient(app) as client:
        for reloj.t in (0.0, 1.0, 2.0):
            client.get("/ready")
        probe = app.state.readiness
        motor = probe._engine
        assert _ClienteContado.construidos == 1
        assert motor is not None
        client.get("/ready")
        assert probe._engine is motor, "el motor no se recrea entre sondeos"
    # Al apagar la aplicación se liberan los dos recursos.
    assert clientes[0].cerrado is True
    assert probe._engine is None and probe._client is None


def test_ttl_cero_desactiva_la_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    app, reloj, clientes = _app_con_sonda(monkeypatch, ttl=0.0)
    with TestClient(app) as client:
        client.get("/ready")
        client.get("/ready")
    assert clientes[0].llamadas == 2


def test_un_fallo_tambien_se_cachea_y_se_recupera_al_vencer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No martillear una dependencia que ya sufre; tras el TTL, vuelve a verde."""
    app, reloj, clientes = _app_con_sonda(monkeypatch, ttl=5.0)
    with TestClient(app) as client:
        clientes_previos = list(clientes)
        # Primer sondeo: el cliente aún no existe; se fuerza que nazca roto.
        assert clientes_previos == []
        respuesta = client.get("/ready")
        assert respuesta.status_code == 200
        clientes[0].ok = False
        reloj.t = 10.0
        assert client.get("/ready").status_code == 503
        clientes[0].ok = True
        reloj.t = 12.0
        assert client.get("/ready").status_code == 503, "el negativo se sirve de caché"
        reloj.t = 15.0
        assert client.get("/ready").status_code == 200


def test_el_registro_se_comprueba_con_select_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un motor que no conecta se reporta como fallo del registro, con su pista."""
    from normarag.api import readiness

    class MotorRoto:
        def connect(self):
            raise RuntimeError("connection refused")

        def dispose(self) -> None:
            pass

    monkeypatch.setattr(readiness, "create_engine", lambda *a, **k: MotorRoto())
    app, reloj, _ = _app_con_sonda(monkeypatch)
    with TestClient(app) as client:
        respuesta = client.get("/ready")
    assert respuesta.status_code == 503
    cuerpo = respuesta.json()
    assert cuerpo["checks"]["qdrant"] == "ok"
    assert "no acepta conexiones" in cuerpo["checks"]["registro"]


def test_sondeos_simultaneos_en_frio_hacen_una_sola_ronda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from normarag.api.readiness import ReadinessProbe

    barrera = threading.Barrier(4)
    llamadas = {"n": 0}

    class ClienteLento:
        def collection_exists(self, nombre: str) -> bool:
            llamadas["n"] += 1
            return True

        def close(self) -> None:
            pass

    monkeypatch.setattr("normarag.indexing.collection.get_client", lambda s: ClienteLento())
    probe = ReadinessProbe(
        Settings(_env_file=None, postgres_dsn="sqlite://"), ttl_seconds=60.0
    )

    def _sondea() -> bool:
        barrera.wait()
        return probe.check()[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        resultados = list(pool.map(lambda _: _sondea(), range(4)))
    assert resultados == [True] * 4
    assert llamadas["n"] == 1
    probe.close()
