"""Enriquecimiento contextual por plantilla (sin LLM).

Estilo *contextual retrieval*: a cada chunk se le antepone una cabecera con la
identidad de la norma y la posición estructural del fragmento antes de generar
sus embeddings. Mejora la recuperación de forma medible sin coste de inferencia.

TODO(jairo): variante con LLM (resumen contextual de ~50 tokens por chunk, al
estilo del *contextual retrieval* de Anthropic) activable por configuración,
con caché en Postgres para no regenerar en re-indexados.
"""

from __future__ import annotations

from dataclasses import replace

from normarag.processing.chunker import Chunk
from normarag.processing.parser import ParsedDocument


def build_context_header(
    *,
    rango: str,
    titulo: str,
    doc_id: str,
    fecha_publicacion: str = "",
    heading_path: tuple[str, ...] = (),
    article_label: str = "",
    article_heading: str = "",
) -> str:
    """Construye la cabecera contextual de un chunk.

    Ejemplo::

        Norma: Ley 39/2015, de 1 de octubre, ... (BOE-A-2015-10565,
        publicada el 2015-10-02). TÍTULO II — ... Artículo 21 — Obligación
        de resolver.
    """
    parts: list[str] = []
    norm = " ".join(p for p in (rango, "—", titulo) if p) if rango else titulo
    ref = f"{doc_id}, publicada el {fecha_publicacion}" if fecha_publicacion else doc_id
    parts.append(f"Norma: {norm} ({ref}).")
    if heading_path:
        parts.append(" ".join(f"{h}." for h in heading_path))
    if article_label:
        rubric = f" — {article_heading}" if article_heading else ""
        parts.append(f"{article_label}{rubric}.")
    return " ".join(parts).strip()


def chunk_header(chunk: Chunk, doc: ParsedDocument) -> str:
    """Cabecera contextual que corresponde a un chunk concreto."""
    return build_context_header(
        rango=doc.rango,
        titulo=doc.titulo,
        doc_id=doc.doc_id,
        fecha_publicacion=doc.fecha_publicacion,
        heading_path=chunk.heading_path,
        article_label=chunk.article_label,
        article_heading=chunk.article_heading,
    )


def header_reserve_for(doc: ParsedDocument) -> int:
    """Caracteres que hay que reservar para la cabecera más larga del documento.

    El chunker necesita este presupuesto **antes** de partir el texto: la
    cabecera se antepone después, y sin reservarla el texto indexado (cuerpo +
    cabecera) desbordaba la ventana de 512 tokens del modelo de embeddings, que
    truncaba la cola de cada chunk largo en silencio.

    Se toma el máximo sobre todos los artículos (más la unidad de preámbulo) para
    que el presupuesto valga para cualquier chunk del documento.
    """
    headers = [
        build_context_header(
            rango=doc.rango,
            titulo=doc.titulo,
            doc_id=doc.doc_id,
            fecha_publicacion=doc.fecha_publicacion,
            heading_path=article.heading_path,
            article_label=article.label,
            article_heading=article.heading,
        )
        for article in doc.articles
    ]
    headers.append(
        build_context_header(
            rango=doc.rango,
            titulo=doc.titulo,
            doc_id=doc.doc_id,
            fecha_publicacion=doc.fecha_publicacion,
        )
    )
    # +2 por el separador "\n\n" que une cabecera y cuerpo.
    return max(len(h) for h in headers) + 2


def enrich_chunk(chunk: Chunk, doc: ParsedDocument) -> Chunk:
    """Copia del chunk con la cabecera contextual en ``indexed_text``.

    ``text`` se deja intacto a propósito: es lo que se guarda en el payload, lo
    que puntúa el cross-encoder y lo que se envía al LLM. Solo el texto que se
    convierte en vectores lleva cabecera.
    """
    header = chunk_header(chunk, doc)
    return replace(chunk, indexed_text=f"{header}\n\n{chunk.text}")


def enrich_chunks(chunks: list[Chunk], doc: ParsedDocument) -> list[Chunk]:
    """Aplica :func:`enrich_chunk` a toda la lista preservando el orden."""
    return [enrich_chunk(chunk, doc) for chunk in chunks]
