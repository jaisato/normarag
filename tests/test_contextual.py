"""Tests del enriquecimiento contextual por plantilla."""

from __future__ import annotations

from normarag.processing.chunker import PREAMBLE_LABEL, chunk_document
from normarag.processing.contextual import (
    build_context_header,
    enrich_chunks,
    header_reserve_for,
)
from normarag.processing.parser import ParsedDocument


def test_cabecera_contextual_completa() -> None:
    header = build_context_header(
        rango="Ley",
        titulo="Ley 39/2015, de 1 de octubre, del Procedimiento Administrativo Común",
        doc_id="BOE-A-2015-10565",
        fecha_publicacion="2015-10-02",
        heading_path=("TÍTULO II — De la actividad de las AAPP",),
        article_label="Artículo 21",
        article_heading="Obligación de resolver",
    )
    assert header.startswith("Norma: Ley —")
    assert "BOE-A-2015-10565" in header
    assert "publicada el 2015-10-02" in header
    assert "TÍTULO II" in header
    assert header.endswith("Artículo 21 — Obligación de resolver.")


def test_cabecera_sin_campos_opcionales() -> None:
    header = build_context_header(rango="", titulo="Titulo X", doc_id="BOE-A-2020-1")
    assert header == "Norma: Titulo X (BOE-A-2020-1)."


def test_enrich_chunks_rellena_indexed_text_sin_tocar_text(
    parsed_doc: ParsedDocument,
) -> None:
    """La cabecera va al texto que se vectoriza, no al que se almacena.

    ``text`` es lo que acaba en el payload, en los pares del cross-encoder y en
    el prompt: si llevara cabecera, la identidad de la norma se duplicaría en
    cada bloque del contexto y desplazaría la cola del artículo fuera de la
    ventana del reranker.
    """
    chunks = chunk_document(parsed_doc)
    enriched = enrich_chunks(chunks, parsed_doc)
    assert len(enriched) == len(chunks)
    first = enriched[0]
    assert first.indexed_text.startswith("Norma: Ley — Ley 5/2026")
    assert first.embedding_text == first.indexed_text
    # El cuerpo se conserva intacto y sin cabecera.
    assert first.text == chunks[0].text
    assert not first.text.startswith("Norma:")
    assert first.text in first.indexed_text
    # Los objetos originales no se mutan.
    assert chunks[0].indexed_text == ""


def test_header_reserve_cubre_la_cabecera_mas_larga(parsed_doc: ParsedDocument) -> None:
    """El presupuesto reservado debe cubrir la cabecera de cualquier chunk."""
    reserve = header_reserve_for(parsed_doc)
    enriched = enrich_chunks(chunk_document(parsed_doc), parsed_doc)
    for chunk in enriched:
        overhead = len(chunk.indexed_text) - len(chunk.text)
        assert overhead <= reserve


def test_chunk_indexado_no_desborda_max_chars(parsed_doc: ParsedDocument) -> None:
    """Regresión del truncado silencioso a 512 tokens.

    Antes la cabecera se anteponía *después* del corte, así que el texto
    indexado superaba ``max_chars`` y el modelo de embeddings descartaba la cola
    de cada chunk largo.
    """
    max_chars = 2000
    chunks = chunk_document(
        parsed_doc, max_chars=max_chars, header_reserve=header_reserve_for(parsed_doc)
    )
    for chunk in enrich_chunks(chunks, parsed_doc):
        assert len(chunk.indexed_text) <= max_chars


def test_preambulo_se_indexa(parsed_doc: ParsedDocument) -> None:
    """El preámbulo se parseaba y se descartaba: nunca llegaba al índice."""
    labels = {c.article_label for c in chunk_document(parsed_doc)}
    assert PREAMBLE_LABEL in labels
    preamble = [c for c in chunk_document(parsed_doc) if c.article_label == PREAMBLE_LABEL]
    assert "FELIPE VI" in preamble[0].text
