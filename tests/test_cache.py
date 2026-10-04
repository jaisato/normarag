"""Tests de la caché de respuestas (sin Redis real)."""

from __future__ import annotations

import pytest

from normarag.config import Settings
from normarag.generation.cache import AnswerCache, cache_key


def _settings(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


class FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, tuple[int, str]] = {}
        self.pings = 0

    def ping(self) -> bool:
        self.pings += 1
        return True

    def get(self, key: str):
        item = self.store.get(key)
        return item[1].encode() if item else None

    def setex(self, key: str, ttl: int, value: str) -> None:
        self.store[key] = (ttl, value)


def _cache_con_fake(settings: Settings) -> tuple[AnswerCache, FakeRedis]:
    cache = AnswerCache(settings)
    fake = FakeRedis()
    cache._client = fake  # inyección directa: el cliente ya "conectó"
    return cache, fake


def test_guarda_y_recupera() -> None:
    cache, fake = _cache_con_fake(_settings())
    cache.set("¿Plazo para resolver?", {"answer": "Tres meses.", "grounded": True})
    assert cache.get("¿Plazo para resolver?") == {"answer": "Tres meses.", "grounded": True}
    (ttl, _valor), = fake.store.values()
    assert ttl == 24 * 3600, "el TTL debe seguir a la config"


def test_normaliza_variantes_triviales_de_la_pregunta() -> None:
    """Espacios y mayúsculas no deben duplicar entradas."""
    s = _settings()
    assert cache_key("¿Plazo  para   resolver?", s) == cache_key("¿plazo para resolver?", s)


def test_preguntas_distintas_no_colisionan() -> None:
    """La caché es EXACTA a propósito: preguntas parecidas tienen claves distintas.

    Una caché semántica podría servir la respuesta de "¿plazo del recurso de
    alzada?" a quien pregunta por el de reposición. En un asistente jurídico ese
    fallo es inaceptable; se prefieren menos aciertos a una colisión.
    """
    s = _settings()
    assert cache_key("¿plazo del recurso de alzada?", s) != cache_key(
        "¿plazo del recurso de reposición?", s
    )


def test_la_clave_incluye_lo_que_cambia_la_respuesta() -> None:
    s = _settings()
    assert cache_key("q", s, extras="[5, null]") != cache_key("q", s, extras="[8, null]")
    assert cache_key("q", _settings(llm_model="a")) != cache_key("q", _settings(llm_model="b"))


def test_deshabilitada_no_toca_redis() -> None:
    cache, fake = _cache_con_fake(_settings(answer_cache_enabled=False))
    cache.set("q", {"answer": "x"})
    assert cache.get("q") is None
    assert fake.store == {}


def test_redis_caido_degrada_a_no_op(monkeypatch: pytest.MonkeyPatch) -> None:
    """La caché nunca puede ser motivo para no responder."""
    import sys
    import types

    modulo = types.ModuleType("redis")

    class _Redis:
        @staticmethod
        def from_url(*a, **k):
            raise ConnectionError("Redis no responde")

    modulo.Redis = _Redis  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "redis", modulo)

    cache = AnswerCache(_settings())
    assert cache.get("q") is None
    cache.set("q", {"answer": "x"})  # no debe lanzar
    assert cache._unavailable is True


def test_redis_caido_se_reintenta_tras_el_enfriamiento(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un corte de Redis en la primera consulta no apaga la caché para siempre."""
    import sys
    import types

    from normarag.generation import cache as cache_mod

    estado = {"caido": True, "intentos": 0}
    fake = FakeRedis()
    modulo = types.ModuleType("redis")

    class _Redis:
        @staticmethod
        def from_url(*a, **k):
            estado["intentos"] += 1
            if estado["caido"]:
                raise ConnectionError("Redis no responde")
            return fake

    modulo.Redis = _Redis  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "redis", modulo)

    ahora = [1000.0]
    cache = AnswerCache(_settings(), clock=lambda: ahora[0])
    assert cache.get("q") is None
    assert estado["intentos"] == 1

    # Dentro del enfriamiento no se reintenta (no se paga el timeout por consulta).
    estado["caido"] = False
    ahora[0] += cache_mod.RECONNECT_COOLDOWN_SECONDS / 2
    assert cache.get("q") is None
    assert estado["intentos"] == 1

    # Pasado el enfriamiento, reconecta y la caché vuelve a funcionar.
    ahora[0] += cache_mod.RECONNECT_COOLDOWN_SECONDS
    cache.set("q", {"answer": "x"})
    assert estado["intentos"] == 2
    assert cache._unavailable is False
    assert cache.get("q") == {"answer": "x"}


def test_fallo_de_lectura_no_propaga() -> None:
    cache, fake = _cache_con_fake(_settings())

    def _revienta(key):
        raise TimeoutError("lento")

    fake.get = _revienta  # type: ignore[assignment]
    assert cache.get("q") is None


def test_reconexion_concurrente_es_single_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Varios hilos de /ask a la vez: un solo sondeo y un único cliente."""
    import sys
    import threading
    import types

    entrar = threading.Event()
    soltar = threading.Event()
    creados: list[FakeRedis] = []

    class _LentoRedis(FakeRedis):
        def ping(self) -> bool:
            entrar.set()
            soltar.wait(timeout=5)
            return super().ping()

    modulo = types.ModuleType("redis")

    class _Redis:
        @staticmethod
        def from_url(*a, **k):
            fake = _LentoRedis()
            creados.append(fake)
            return fake

    modulo.Redis = _Redis  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "redis", modulo)

    cache = AnswerCache(_settings())
    resultados: list[object] = []
    sondeador = threading.Thread(target=lambda: resultados.append(cache._redis()))
    sondeador.start()
    assert entrar.wait(timeout=5)
    # Mientras un hilo sondea, los demás no crean clientes ni esperan.
    otros = [cache._redis() for _ in range(5)]
    assert otros == [None] * 5
    soltar.set()
    sondeador.join(timeout=5)
    assert len(creados) == 1
    assert resultados == [creados[0]]
    assert cache._redis() is creados[0]


def test_la_clave_es_un_hmac_con_la_clave_del_despliegue() -> None:
    """Con un sha256 sin clave, quien leyera las claves de Redis podía confirmar por
    diccionario qué se había preguntado. Cambiar la clave invalida la caché."""
    import hashlib
    import hmac

    from normarag import privacy

    s = _settings()
    material = "|".join(("despido de ana garcía", s.llm_model, str(s.top_k), ""))
    sin_clave = "normarag:ask:" + hashlib.sha256(material.encode()).hexdigest()

    privacy.set_hash_key("clave-del-despliegue-de-prueba")
    clave = cache_key("Despido  de Ana García", s)
    assert clave == "normarag:ask:" + hmac.new(
        b"clave-del-despliegue-de-prueba", material.encode(), hashlib.sha256
    ).hexdigest()
    assert clave != sin_clave

    cache, _fake = _cache_con_fake(s)
    cache.set("despido de Ana García", {"answer": "x", "grounded": True})
    assert cache.get("despido de Ana García") is not None
    privacy.set_hash_key("otra-clave")
    assert cache_key("Despido  de Ana García", s) != clave
    assert cache.get("despido de Ana García") is None, "otra clave: la entrada ya no se encuentra"
