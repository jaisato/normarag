"""Tests de la deduplicación exacta por SHA-256."""

from __future__ import annotations

from dataclasses import replace

from normarag.processing.chunker import Chunk
from normarag.processing.dedup import content_hash, deduplicate_chunks, normalize_for_hash


def _chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="BOE-A-2026-1",
        parent_id="BOE-A-2026-1#art-1",
        article_label="Artículo 1",
        article_heading="Objeto",
        heading_path=(),
        text=text,
        order=0,
    )


def test_hash_normaliza_espacios() -> None:
    assert normalize_for_hash("hola   mundo\n") == "hola mundo"
    assert content_hash("hola   mundo") == content_hash("hola mundo")
    assert content_hash("hola mundo") != content_hash("hola mundo2")


def test_dedup_conserva_primera_aparicion() -> None:
    a = _chunk("c1", "Texto idéntico del artículo.")
    b = replace(_chunk("c2", "Texto  idéntico   del artículo."), order=1)
    c = replace(_chunk("c3", "Texto diferente."), order=2)
    unique, dropped = deduplicate_chunks([a, b, c])
    assert dropped == 1
    assert [u.chunk_id for u in unique] == ["c1", "c3"]


def test_dedup_sin_duplicados() -> None:
    a = _chunk("c1", "Uno.")
    b = _chunk("c2", "Dos.")
    unique, dropped = deduplicate_chunks([a, b])
    assert dropped == 0
    assert len(unique) == 2


def test_dedup_no_borra_articulos_distintos_con_igual_texto() -> None:
    """La deduplicación está acotada al mismo ``parent_id``.

    Las remisiones y fórmulas repetidas son habituales en el BOE: si dos
    artículos distintos comparten texto, borrar el segundo lo eliminaría del
    índice y la pregunta por ese artículo dejaría de tener respuesta.
    """
    a = _chunk("art1#c0", "En los términos previstos reglamentariamente.")
    b = replace(
        _chunk("art2#c0", "En los términos previstos reglamentariamente."),
        parent_id="BOE-A-2026-1#art-2",
        article_label="Artículo 2",
    )
    unique, dropped = deduplicate_chunks([a, b])
    assert dropped == 0
    assert [u.chunk_id for u in unique] == ["art1#c0", "art2#c0"]


def test_dedup_ignora_la_cabecera_contextual() -> None:
    """Se compara el cuerpo limpio, no el texto enriquecido.

    Con la cabecera dentro de ``text`` la deduplicación era código muerto: la
    cabecera lleva la etiqueta del artículo y hacía distinto todo par de textos
    iguales.
    """
    a = replace(_chunk("c1", "Mismo cuerpo."), indexed_text="Norma: A.\n\nMismo cuerpo.")
    b = replace(_chunk("c2", "Mismo cuerpo."), indexed_text="Norma: B.\n\nMismo cuerpo.")
    unique, dropped = deduplicate_chunks([a, b])
    assert dropped == 1
    assert [u.chunk_id for u in unique] == ["c1"]
