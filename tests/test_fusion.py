"""Tests de la fusión RRF de referencia."""

from __future__ import annotations

import pytest

from normarag.retrieval.fusion import rrf_fuse


def test_rrf_documento_en_ambas_ramas_gana() -> None:
    dense = ["a", "b", "c"]
    sparse = ["b", "c", "d"]
    fused = rrf_fuse([dense, sparse], k=60)
    ids = [item_id for item_id, _ in fused]
    assert ids[0] == "b"  # presente en ambas ramas en cabeza
    assert ids[1] == "c"
    assert ids.index("a") < ids.index("d")
    # Scores decrecientes y positivos.
    scores = [score for _, score in fused]
    assert scores == sorted(scores, reverse=True)
    assert all(s > 0 for s in scores)


def test_rrf_score_exacto() -> None:
    fused = dict(rrf_fuse([["x"], ["x"]], k=60))
    assert fused["x"] == pytest.approx(2 / 61)


def test_rrf_k_invalido() -> None:
    with pytest.raises(ValueError):
        rrf_fuse([["a"]], k=0)


def test_rrf_empate_estable() -> None:
    # "a" y "b" tienen el mismo score; gana el primero visto.
    fused = rrf_fuse([["a"], ["b"]], k=60)
    assert [item_id for item_id, _ in fused] == ["a", "b"]
