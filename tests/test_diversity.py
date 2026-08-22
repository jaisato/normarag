"""Tests de la selección con diversidad por artículo."""

from __future__ import annotations

from normarag.retrieval.diversity import diversify_by_parent
from normarag.retrieval.hybrid import RetrievedChunk


def _chunk(cid: str, parent: str) -> RetrievedChunk:
    return RetrievedChunk(id=cid, score=0.9, payload={"parent_id": parent})


def test_limita_fragmentos_por_articulo() -> None:
    """Cinco fragmentos del mismo artículo no pueden monopolizar el top-k.

    Es el defecto medido en las preguntas multi-artículo: el segundo artículo
    de la respuesta quedaba fuera mientras el primero entraba cinco veces.
    """
    chunks = [
        _chunk("a1", "art-21"), _chunk("a2", "art-21"), _chunk("a3", "art-21"),
        _chunk("b1", "art-24"), _chunk("c1", "art-4"),
    ]
    out = diversify_by_parent(chunks, top_k=3, max_per_parent=1)
    assert [c.id for c in out] == ["a1", "b1", "c1"]


def test_conserva_el_orden_del_ranking() -> None:
    chunks = [_chunk("a1", "A"), _chunk("b1", "B"), _chunk("a2", "A"), _chunk("b2", "B")]
    out = diversify_by_parent(chunks, top_k=4, max_per_parent=2)
    assert [c.id for c in out] == ["a1", "b1", "a2", "b2"]


def test_rellena_con_los_saltados_si_no_se_llena() -> None:
    """El tope diversifica; nunca entrega menos evidencia pudiendo entregarla."""
    chunks = [_chunk(f"a{i}", "art-21") for i in range(5)]
    out = diversify_by_parent(chunks, top_k=4, max_per_parent=1)
    assert len(out) == 4, "una consulta monotema no puede quedarse corta"
    assert [c.id for c in out] == ["a0", "a1", "a2", "a3"]


def test_desactivado_no_toca_nada() -> None:
    chunks = [_chunk(f"a{i}", "art-21") for i in range(5)]
    assert diversify_by_parent(chunks, top_k=3, max_per_parent=0) == chunks[:3]


def test_sin_parent_id_cada_chunk_cuenta_como_suyo() -> None:
    """Residuos sin parent_id no deben agruparse entre sí como si fueran uno."""
    chunks = [_chunk("x1", ""), _chunk("x2", ""), _chunk("x3", "")]
    out = diversify_by_parent(chunks, top_k=3, max_per_parent=1)
    assert len(out) == 3


def test_vacio() -> None:
    assert diversify_by_parent([], top_k=5, max_per_parent=2) == []
