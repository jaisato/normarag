"""Tests de la deduplicación exacta por SHA-256."""

from __future__ import annotations

from dataclasses import replace

from normarag.processing.chunker import Chunk, chunk_document
from normarag.processing.contextual import enrich_chunks
from normarag.processing.dedup import content_hash, deduplicate_chunks, normalize_for_hash
from normarag.processing.parser import ParsedDocument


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


def test_renumera_order_sin_huecos_tras_descartar() -> None:
    """Regresión: el chunker numera antes de deduplicar y cada descarte dejaba un hueco.

    ``order`` es el ``orden`` del payload, la posición del fragmento en su
    documento. Los supervivientes salen numerados 0, 1, 2… en el orden que
    traían; el ``chunk_id`` (del que sale el id de punto) no cambia.
    """
    segundo = "BOE-A-2026-1#art-2"
    chunks = [
        replace(_chunk("art1#c0", "Párrafo repetido."), order=0),
        replace(_chunk("art1#c1", "Párrafo  repetido."), order=1),
        replace(_chunk("art1#c2", "Párrafo distinto."), order=2),
        replace(_chunk("art1#c3", "Párrafo repetido."), order=3),
        replace(_chunk("art2#c0", "Párrafo repetido."), parent_id=segundo, order=4),
    ]
    unique, dropped = deduplicate_chunks(chunks)
    assert dropped == 2
    assert [(u.chunk_id, u.order) for u in unique] == [
        ("art1#c0", 0),
        ("art1#c2", 1),
        ("art2#c0", 2),
    ]
    # Copias, no cambios en sitio: la lista de entrada conserva su numeración.
    assert [c.order for c in chunks] == [0, 1, 2, 3, 4]


def test_renumera_por_documento_con_el_orden_relativo_que_traia() -> None:
    """Cada documento empieza en 0 y sus fragmentos conservan el orden relativo.

    La posición nueva sale del ``order`` que traía cada fragmento, no del
    puesto en la lista, que aquí llega desordenada a propósito.
    """
    a0 = replace(_chunk("A#c0", "Uno."), doc_id="A", parent_id="A#art-1", order=0)
    a3 = replace(_chunk("A#c3", "Dos."), doc_id="A", parent_id="A#art-1", order=3)
    b2 = replace(_chunk("B#c2", "Uno."), doc_id="B", parent_id="B#art-1", order=2)
    b7 = replace(_chunk("B#c7", "Tres."), doc_id="B", parent_id="B#art-1", order=7)
    unique, dropped = deduplicate_chunks([a3, b7, a0, b2])
    assert dropped == 0
    assert [(u.chunk_id, u.order) for u in unique] == [
        ("A#c3", 1),
        ("B#c7", 1),
        ("A#c0", 0),
        ("B#c2", 0),
    ]


def test_sin_duplicados_conserva_la_numeracion_del_chunker(parsed_doc: ParsedDocument) -> None:
    chunks = enrich_chunks(chunk_document(parsed_doc), parsed_doc)
    unique, dropped = deduplicate_chunks(chunks)
    assert dropped == 0
    assert unique == chunks
    assert [u.order for u in unique] == list(range(len(chunks)))
