"""Tests del chunker estructural (tamaños, parent_id y particiones)."""

from __future__ import annotations

from normarag.processing.chunker import chunk_document, split_text
from normarag.processing.parser import ParsedArticle, ParsedDocument


def _doc_with(articles: list[ParsedArticle]) -> ParsedDocument:
    return ParsedDocument(
        doc_id="BOE-A-2026-99999",
        titulo="Ley de prueba",
        rango="Ley",
        departamento="Test",
        fecha_publicacion="2026-01-01",
        url_oficial="https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-99999",
        articles=articles,
    )


def test_articulo_corto_un_chunk() -> None:
    doc = _doc_with(
        [ParsedArticle("Artículo 1", "Objeto", (), "Texto breve del artículo primero.")]
    )
    chunks = chunk_document(doc, min_chars=800, max_chars=2000)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.parent_id == "BOE-A-2026-99999#art-1"
    assert chunk.chunk_id == "BOE-A-2026-99999#art-1#c0"
    assert chunk.doc_id == "BOE-A-2026-99999"
    assert chunk.article_label == "Artículo 1"


def test_articulo_largo_se_parte_respetando_maximo() -> None:
    paragraphs = [f"{i}. Apartado con contenido normativo de ejemplo número {i}. " * 8
                  for i in range(12)]
    long_text = "\n".join(paragraphs)
    assert len(long_text) > 4000
    doc = _doc_with([ParsedArticle("Artículo 2", "Ámbito", (), long_text)])
    chunks = chunk_document(doc, min_chars=800, max_chars=2000)
    assert len(chunks) >= 2
    assert all(len(c.text) <= 2000 for c in chunks)
    assert {c.parent_id for c in chunks} == {"BOE-A-2026-99999#art-2"}
    assert [c.chunk_id for c in chunks] == [
        f"BOE-A-2026-99999#art-2#c{i}" for i in range(len(chunks))
    ]
    assert [c.order for c in chunks] == list(range(len(chunks)))


def test_articulo_sin_cuerpo_se_indexa_con_su_rubrica() -> None:
    """Regresión: los artículos sin cuerpo desaparecían del índice.

    "Artículo 5. Derogado." no tiene texto, así que ``split_text`` devolvía []
    y el artículo no generaba ningún punto — pero la ingesta lo contaba como
    procesado con éxito.
    """
    doc = _doc_with([ParsedArticle("Artículo 5", "Derogado", (), "")])
    chunks = chunk_document(doc, include_preamble=False)
    assert len(chunks) == 1
    assert chunks[0].text == "Derogado"
    assert chunks[0].parent_id == "BOE-A-2026-99999#art-5"


def test_slug_colisionante_no_sobrescribe() -> None:
    """Dos etiquetas que normalizan igual deben producir parent_id distintos.

    Como el id de punto es un UUID v5 determinista del ``chunk_id``, compartir
    slug hacía que el segundo artículo sobrescribiera al primero en Qdrant.
    """
    doc = _doc_with(
        [
            ParsedArticle("Artículo 1", "Objeto", (), "Cuerpo primero."),
            ParsedArticle("Artículo  1", "Duplicado", (), "Cuerpo segundo."),
        ]
    )
    chunks = chunk_document(doc, include_preamble=False)
    parent_ids = [c.parent_id for c in chunks]
    assert len(set(parent_ids)) == 2
    assert len({c.chunk_id for c in chunks}) == 2


def test_header_reserve_reduce_el_cuerpo() -> None:
    """El cuerpo se corta dejando sitio a la cabecera contextual."""
    doc = _doc_with([ParsedArticle("Artículo 1", "Objeto", (), "P. " * 2000)])
    chunks = chunk_document(doc, max_chars=2000, header_reserve=400, include_preamble=False)
    assert chunks and all(len(c.text) <= 1600 for c in chunks)


def test_split_text_parrafo_gigante() -> None:
    giant = "Frase normativa de ejemplo con contenido. " * 200  # ~8400 chars sin saltos
    pieces = split_text(giant, min_chars=800, max_chars=2000)
    assert all(len(p) <= 2000 for p in pieces)
    assert sum(len(p) for p in pieces) >= len(giant) * 0.95  # sin pérdida significativa


def test_resto_pequeno_se_fusiona_si_cabe() -> None:
    # Trozo de ~1000 y resto de 300: la fusión cabe en 2000 => 1 solo trozo.
    text = "\n".join(["A" * 1000, "C" * 300])
    pieces = split_text(text, min_chars=800, max_chars=2000)
    assert len(pieces) == 1
    assert pieces[-1].endswith("C" * 300)


def test_resto_pequeno_no_se_fusiona_si_desborda() -> None:
    """Regresión: fusionar el resto no puede saltarse ``max_chars``.

    Con trozos de 1900 la fusión daría 2201 caracteres. Antes se fusionaba igual
    y devolvía un trozo por encima del máximo, que el modelo de embeddings
    truncaba después en silencio.
    """
    text = "\n".join(["A" * 1900, "B" * 1900, "C" * 300])
    pieces = split_text(text, min_chars=800, max_chars=2000)
    assert all(len(p) <= 2000 for p in pieces)
    assert pieces[-1] == "C" * 300
