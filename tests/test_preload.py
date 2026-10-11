"""Tests de la precarga de modelos en el arranque (NORMARAG_PRELOAD_MODELS)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from normarag.api import deps
from normarag.api.app import create_app
from normarag.config import Settings
from normarag.retrieval.hybrid import HybridRetriever
from normarag.retrieval.rerank import CrossEncoderReranker


class _Grabadora:
    def __init__(self) -> None:
        self.llamadas = 0

    def warmup(self) -> None:
        self.llamadas += 1


def test_el_retriever_calienta_embedder_y_reranker() -> None:
    embedder, reranker = _Grabadora(), _Grabadora()
    retriever = HybridRetriever(
        Settings(_env_file=None), client=object(), embedder=embedder, reranker=reranker  # type: ignore[arg-type]
    )
    retriever.warmup()
    assert embedder.llamadas == 1 and reranker.llamadas == 1


def test_un_embedder_sin_warmup_no_rompe_la_precarga() -> None:
    class SinWarmup:
        pass

    retriever = HybridRetriever(
        Settings(_env_file=None), client=object(), embedder=SinWarmup(), reranker=_Grabadora()  # type: ignore[arg-type]
    )
    retriever.warmup()


def test_el_reranker_warmup_es_su_carga_perezosa(monkeypatch: pytest.MonkeyPatch) -> None:
    reranker = CrossEncoderReranker(Settings(_env_file=None))
    cargas: list[bool] = []
    monkeypatch.setattr(reranker, "_load", lambda: cargas.append(True))
    reranker.warmup()
    assert cargas == [True]


def test_preload_usa_el_mismo_singleton_que_las_peticiones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Precargar y luego servir con otra instancia sería cargar dos veces."""
    construidos: list[_Grabadora] = []

    class FakeRetriever(_Grabadora):
        def __init__(self, settings: Settings) -> None:
            super().__init__()
            construidos.append(self)

    monkeypatch.setattr("normarag.retrieval.hybrid.HybridRetriever", FakeRetriever)
    settings = Settings(_env_file=None)
    deps.preload_models(settings)
    assert len(construidos) == 1 and construidos[0].llamadas == 1
    assert deps.get_retriever(settings) is construidos[0]


def _arranca(monkeypatch: pytest.MonkeyPatch, **ajustes) -> list[Settings]:
    precargas: list[Settings] = []
    monkeypatch.setattr(deps, "preload_models", precargas.append)
    settings = Settings(_env_file=None, **ajustes)
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 200
    return precargas


def test_el_lifespan_precarga_si_esta_activado(monkeypatch: pytest.MonkeyPatch) -> None:
    precargas = _arranca(monkeypatch, preload_models=True)
    assert len(precargas) == 1


def test_por_defecto_no_se_precarga(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _arranca(monkeypatch) == []


def test_un_fallo_en_la_precarga_aborta_el_arranque(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mejor no arrancar que aceptar tráfico y responder 500 a la primera."""

    def _revienta(settings: Settings) -> None:
        raise RuntimeError("modelo corrupto")

    monkeypatch.setattr(deps, "preload_models", _revienta)
    # A uvicorn solo le llega el tipo: el mensaje original queda, saneado, en
    # el log de normarag (test_telemetry_privacy).
    with pytest.raises(RuntimeError, match="^fallo al arrancar: RuntimeError$") as fallo:
        with TestClient(create_app(Settings(_env_file=None, preload_models=True))):
            pass
    assert fallo.value.__cause__ is None and fallo.value.__suppress_context__
