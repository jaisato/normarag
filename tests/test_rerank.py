"""Tests del reranker cross-encoder y su fallback elegante.

El fallback es una característica destacada en el README y en el ADR, y no
tenía ningún test: la rama que importaba (el modelo instalado que *falla al
cargar*) devolvía 500 en todas las búsquedas.
"""

from __future__ import annotations

from normarag.config import Settings
from normarag.retrieval.hybrid import RetrievedChunk
from normarag.retrieval.rerank import CrossEncoderReranker


def _chunks(n: int = 3) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            id=f"p{i}",
            score=1.0 / (60 + i),  # escala típica de RRF
            payload={"texto": f"cuerpo {i}", "articulo": f"Artículo {i}", "rubrica": "R"},
        )
        for i in range(n)
    ]


def _settings(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


def test_deshabilitado_devuelve_el_orden_de_la_fusion() -> None:
    reranker = CrossEncoderReranker(_settings(rerank_enabled=False))
    chunks, reranked = reranker.rerank("consulta", _chunks(), top_k=2)
    assert reranked is False
    assert [c.id for c in chunks] == ["p0", "p1"]


def test_sin_candidatos_no_falla() -> None:
    reranker = CrossEncoderReranker(_settings())
    chunks, reranked = reranker.rerank("consulta", [], top_k=5)
    assert chunks == []
    assert reranked is False


def test_reordena_y_sustituye_los_scores() -> None:
    reranker = CrossEncoderReranker(_settings())
    # Invierte el orden: el último candidato es el mejor.
    reranker._predict = lambda pairs: [0.1, 0.5, 0.9]
    chunks, reranked = reranker.rerank("consulta", _chunks(), top_k=2)
    assert reranked is True
    assert [c.id for c in chunks] == ["p2", "p1"]
    assert chunks[0].score == 0.9


def test_el_par_incluye_articulo_y_rubrica() -> None:
    """El cross-encoder necesita distinguir fragmentos de la misma norma."""
    reranker = CrossEncoderReranker(_settings())
    capturados: list[tuple[str, str]] = []

    def _spy(pairs):
        capturados.extend(pairs)
        return [1.0] * len(pairs)

    reranker._predict = _spy
    reranker.rerank("plazo", _chunks(1), top_k=1)
    assert capturados[0][0] == "plazo"
    assert capturados[0][1].startswith("Artículo 0 — R")
    assert "cuerpo 0" in capturados[0][1]


def test_fallback_si_el_modelo_no_esta_disponible() -> None:
    """Sin librerías, se degrada al orden de la fusión (no revienta)."""
    reranker = CrossEncoderReranker(_settings())
    reranker._unavailable = True
    chunks, reranked = reranker.rerank("consulta", _chunks(), top_k=2)
    assert reranked is False
    assert [c.id for c in chunks] == ["p0", "p1"]


def test_fallo_de_inferencia_degrada_en_vez_de_propagar() -> None:
    """Regresión: un fallo del modelo tumbaba la búsqueda entera con un 500.

    OOM de GPU, tensor mal formado... nada de eso es un ImportError, así que la
    excepción subía hasta el manejador.
    """

    def _revienta(pairs):
        raise RuntimeError("CUDA out of memory")

    reranker = CrossEncoderReranker(_settings())
    reranker._predict = _revienta
    chunks, reranked = reranker.rerank("consulta", _chunks(), top_k=2)
    assert reranked is False, "debe indicar que no se aplicó reranking"
    assert [c.id for c in chunks] == ["p0", "p1"]


def test_carga_fallida_del_modelo_no_propaga(monkeypatch) -> None:
    """Si `CrossEncoder(...)` falla (descarga, disco, CUDA), se marca no disponible."""
    import sys
    import types

    modulo = types.ModuleType("sentence_transformers")

    def _crossencoder(*args, **kwargs):
        raise OSError("no se pudo descargar el modelo")

    modulo.CrossEncoder = _crossencoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", modulo)

    reranker = CrossEncoderReranker(_settings())
    chunks, reranked = reranker.rerank("consulta", _chunks(), top_k=2)
    assert reranked is False
    assert reranker._unavailable is True
    assert [c.id for c in chunks] == ["p0", "p1"]
