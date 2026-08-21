"""Tests del reranker cross-encoder y su fallback elegante.

El fallback es una característica destacada en el README y en el ADR, y no
tenía ningún test: la rama que importaba (el modelo instalado que *falla al
cargar*) devolvía 500 en todas las búsquedas.
"""

from __future__ import annotations

import pytest

from normarag.config import Settings
from normarag.retrieval.hybrid import RetrievedChunk
from normarag.retrieval.rerank import CrossEncoderReranker, normalize_scores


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


def test_el_par_incluye_el_titulo_de_la_norma() -> None:
    """Regresión medida: sin el título, las consultas léxicas se degradan.

    Al quitar la identidad de la norma del par (primera versión del formato
    compacto), el MRR de las consultas que citan la norma literalmente —"Ley
    39/2015 artículo 21"— cayó de 1,000 a 0,875: el cross-encoder no podía
    confirmar que el pasaje perteneciera a la norma citada. La identidad de la
    norma es señal, no ruido — la misma lección que en la rama BM25.
    """
    reranker = CrossEncoderReranker(_settings())
    capturados: list[tuple[str, str]] = []

    def _spy(pairs):
        capturados.extend(pairs)
        return [1.0] * len(pairs)

    reranker._predict = _spy
    chunk = RetrievedChunk(
        id="p0",
        score=0.5,
        payload={
            "titulo_norma": "Ley 39/2015, de 1 de octubre",
            "articulo": "Artículo 21",
            "rubrica": "Obligación de resolver",
            "texto": "El plazo máximo será de tres meses.",
        },
    )
    reranker.rerank("Ley 39/2015 artículo 21 plazo", [chunk], top_k=1)
    pasaje = capturados[0][1]
    assert pasaje.startswith("Ley 39/2015, de 1 de octubre. Artículo 21 — Obligación de resolver")
    assert "tres meses" in pasaje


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


def test_normalize_scores_auto_detecta_logits() -> None:
    """El umbral de evidencia asume [0,1]; unos logits lo dejarían sin sentido."""
    # Ya en [0,1]: se dejan intactos (no se distorsiona una probabilidad).
    assert normalize_scores([0.1, 0.9], "auto") == [0.1, 0.9]
    # Fuera de rango => son logits => sigmoide.
    normalizados = normalize_scores([-4.0, 0.0, 4.0], "auto")
    assert all(0.0 <= s <= 1.0 for s in normalizados)
    assert normalizados[1] == pytest.approx(0.5)
    assert normalizados[0] < normalizados[1] < normalizados[2]


def test_normalize_scores_modos_explicitos() -> None:
    assert normalize_scores([2.0], "none") == [2.0]
    assert normalize_scores([0.0], "sigmoid") == [pytest.approx(0.5)]
    assert normalize_scores([], "auto") == []


def test_normalize_scores_no_desborda_con_logits_extremos() -> None:
    """math.exp(1000) desbordaría: la sigmoide tiene que ser estable."""
    assert normalize_scores([-1000.0, 1000.0], "sigmoid") == [
        pytest.approx(0.0),
        pytest.approx(1.0),
    ]


def test_scores_del_modelo_se_normalizan() -> None:
    """Un modelo que devuelve logits no debe romper el umbral de evidencia."""
    reranker = CrossEncoderReranker(_settings())
    reranker._predict = lambda pairs: [-3.0, 3.0, 0.0][: len(pairs)]
    chunks, _ = reranker.rerank("consulta", _chunks(3), top_k=3)
    assert all(0.0 <= c.score <= 1.0 for c in chunks)


def test_puntuacion_por_sublotes() -> None:
    """Puntuar 50 pares de golpe es un pico de memoria evitable."""
    reranker = CrossEncoderReranker(_settings(rerank_batch_size=2))
    lotes: list[int] = []

    def _spy(pairs):
        lotes.append(len(pairs))
        return [0.5] * len(pairs)

    reranker._predict = _spy
    reranker.rerank("consulta", _chunks(5), top_k=3)
    assert lotes == [2, 2, 1]


def test_el_pasaje_se_recorta_al_presupuesto_del_modelo() -> None:
    """Regresión: el tokenizador truncaba por su cuenta y se comía el artículo.

    Con un pasaje largo, el encabezado (artículo y rúbrica) podía quedar fuera de
    la ventana, que es justo la señal que distingue fragmentos de la misma norma.
    """
    reranker = CrossEncoderReranker(_settings(rerank_max_length=100))
    capturados: list[tuple[str, str]] = []

    def _spy(pairs):
        capturados.extend(pairs)
        return [1.0] * len(pairs)

    reranker._predict = _spy
    largo = RetrievedChunk(
        id="p0",
        score=0.5,
        payload={"texto": "x" * 100_000, "articulo": "Artículo 21", "rubrica": "Plazos"},
    )
    reranker.rerank("plazo", [largo], top_k=1)
    pasaje = capturados[0][1]
    assert len(pasaje) <= 100 * 3, "el pasaje debe caber en la ventana del modelo"
    assert pasaje.startswith("Artículo 21 — Plazos"), "el encabezado se conserva siempre"


def test_candidatos_acotados() -> None:
    """rerank_candidates fija el techo de latencia del cross-encoder."""
    reranker = CrossEncoderReranker(_settings(rerank_candidates=3))
    vistos: list[int] = []

    def _spy(pairs):
        vistos.append(len(pairs))
        return [0.5] * len(pairs)

    reranker._predict = _spy
    reranker.rerank("consulta", _chunks(20), top_k=2)
    assert sum(vistos) == 3


def test_mezcla_con_rrf_conserva_la_senal_de_la_fusion() -> None:
    """Con blend=1 manda el orden de la fusión, no el del cross-encoder."""
    reranker = CrossEncoderReranker(_settings(rerank_rrf_blend=1.0))
    # El cross-encoder invertiría el orden; la mezcla total lo impide.
    reranker._predict = lambda pairs: [0.0, 0.5, 1.0]
    chunks, reranked = reranker.rerank("consulta", _chunks(3), top_k=3)
    assert reranked is True
    assert [c.id for c in chunks] == ["p0", "p1", "p2"]


def test_sin_mezcla_manda_el_cross_encoder() -> None:
    reranker = CrossEncoderReranker(_settings(rerank_rrf_blend=0.0))
    reranker._predict = lambda pairs: [0.0, 0.5, 1.0]
    chunks, _ = reranker.rerank("consulta", _chunks(3), top_k=3)
    assert [c.id for c in chunks] == ["p2", "p1", "p0"]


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
