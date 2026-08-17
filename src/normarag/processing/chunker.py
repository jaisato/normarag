"""Chunker estructural por artículo con referencia al padre.

La unidad de recuperación es el artículo (200-500 tokens aprox., estimados por
longitud de caracteres: 1 token ~ 4 caracteres => 800-2000 chars). Los artículos
largos se parten por párrafos (y por frases como último recurso) manteniendo
``parent_id`` hacia el artículo completo para poder hacer *parent-document
expansion* en el futuro.

TODO(jairo): parent-document expansion completa en consulta (recuperar el hijo,
entregar al LLM el artículo/capítulo padre si cabe en presupuesto).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from normarag.processing.parser import ParsedDocument, article_slug

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.;:])\s+")


@dataclass(slots=True)
class Chunk:
    """Fragmento indexable con trazabilidad estructural completa.

    Distingue **lo que se almacena** de **lo que se indexa**:

    * ``text``: cuerpo limpio del fragmento. Es lo que se guarda en el payload,
      lo que ve el cross-encoder y lo que se envía al LLM como contexto.
    * ``indexed_text``: ``text`` precedido por la cabecera contextual. Es lo
      único que se convierte en vectores (denso **y** disperso): la cabecera es
      el portador léxico de la identidad de la norma en la rama BM25.

    Mantenerlos separados evita duplicar la identidad de la norma en el prompt
    y que la cabecera desplace la cola del artículo fuera de la ventana del
    reranker. ``indexed_text`` queda vacío hasta que
    :func:`normarag.processing.contextual.enrich_chunks` lo rellena; en ese caso
    :meth:`embedding_text` cae de vuelta a ``text``.
    """

    chunk_id: str  #: p. ej. "BOE-A-2026-12345#art-14#c0"
    doc_id: str
    parent_id: str  #: id del artículo completo, p. ej. "BOE-A-2026-12345#art-14"
    article_label: str
    article_heading: str
    heading_path: tuple[str, ...]
    text: str
    order: int
    indexed_text: str = ""

    @property
    def embedding_text(self) -> str:
        """Texto que se convierte en vectores (con cabecera si está enriquecido)."""
        return self.indexed_text or self.text


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """Parte un párrafo que excede el máximo por frases (o por ventana fija)."""
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_SPLIT_RE.split(paragraph):
        if current and len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    # Último recurso: frase única mayor que el máximo -> ventana fija.
    final: list[str] = []
    for piece in pieces:
        if len(piece) <= max_chars:
            final.append(piece)
        else:
            final.extend(piece[i : i + max_chars] for i in range(0, len(piece), max_chars))
    return final


def split_text(text: str, min_chars: int, max_chars: int) -> list[str]:
    """Divide un texto en trozos de como máximo ``max_chars`` caracteres.

    Estrategia: acumular párrafos de forma voraz; los párrafos que exceden el
    máximo se parten por frases. Un resto final menor que ``min_chars // 2`` se
    fusiona con el trozo anterior para evitar fragmentos residuales.
    """
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    paragraphs: list[str] = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        if len(para) > max_chars:
            paragraphs.extend(_split_long_paragraph(para, max_chars))
        else:
            paragraphs.append(para)

    pieces: list[str] = []
    current = ""
    for para in paragraphs:
        if current and len(current) + len(para) + 1 > max_chars:
            pieces.append(current)
            current = para
        else:
            current = f"{current}\n{para}".strip()
    if current:
        pieces.append(current)

    # Fusiona un resto residual con el trozo anterior, pero solo si el resultado
    # sigue cabiendo: fusionar por encima de max_chars rompía la garantía de tamaño.
    if len(pieces) >= 2 and len(pieces[-1]) < min_chars // 2:
        merged = f"{pieces[-2]}\n{pieces[-1]}".strip()
        if len(merged) <= max_chars:
            pieces[-2] = merged
            pieces.pop()
    return pieces


#: Etiqueta de la unidad sintética que conserva el preámbulo/exposición de motivos.
PREAMBLE_LABEL = "Preámbulo"


def _unique_parent_id(doc_id: str, label: str, taken: dict[str, int]) -> str:
    """Deriva un ``parent_id`` único dentro del documento.

    ``article_slug`` puede colisionar (dos etiquetas que normalizan igual). Sin
    desambiguar, sus chunks comparten ``chunk_id`` y, como el id de punto es un
    UUID v5 determinista de ese id, el segundo artículo **sobrescribía** al
    primero en Qdrant en silencio.
    """
    slug = article_slug(label) or "sin-etiqueta"
    seen = taken.get(slug, 0)
    taken[slug] = seen + 1
    suffix = f"-{seen + 1}" if seen else ""
    return f"{doc_id}#{slug}{suffix}"


def chunk_document(
    doc: ParsedDocument,
    *,
    min_chars: int = 800,
    max_chars: int = 2000,
    header_reserve: int = 0,
    include_preamble: bool = True,
) -> list[Chunk]:
    """Genera los chunks estructurales de un documento BOE parseado.

    Cada artículo produce >= 1 chunk. Los artículos cortos se conservan enteros
    (prima la frontera estructural sobre el tamaño mínimo); los largos se parten
    respetando párrafos. ``order`` es global al documento para reconstrucción.

    Args:
        header_reserve: caracteres que reservará la cabecera contextual que se
            antepone después (:func:`~normarag.processing.contextual.enrich_chunks`).
            El cuerpo se corta a ``max_chars - header_reserve`` para que el texto
            **indexado** completo quepa en ``max_chars`` y no lo trunque en
            silencio la ventana del modelo de embeddings.
        include_preamble: indexa el preámbulo/exposición de motivos como unidad
            propia. Sin esto se parsea y se descarta, perdiendo la finalidad de
            la norma, que es justo lo que muchas consultas preguntan.
    """
    body_max = max(1, max_chars - max(0, header_reserve))
    chunks: list[Chunk] = []
    taken: dict[str, int] = {}
    order = 0

    units: list[tuple[str, str, tuple[str, ...], str]] = []
    if include_preamble and doc.preamble.strip():
        units.append((PREAMBLE_LABEL, "", (), doc.preamble))
    units.extend(
        (article.label, article.heading, article.heading_path, article.text)
        for article in doc.articles
    )

    for label, heading, heading_path, text in units:
        parent_id = _unique_parent_id(doc.doc_id, label, taken)
        pieces = split_text(text, min_chars, body_max)
        if not pieces:
            # Artículo sin cuerpo ("Artículo 5. Derogado.", rúbricas sueltas): se
            # indexa igualmente con su rúbrica. Antes desaparecía sin dejar rastro
            # y la ingesta lo contaba como procesado con éxito.
            fallback = heading.strip() or label.strip()
            if not fallback:
                continue
            pieces = [fallback]
        for idx, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    chunk_id=f"{parent_id}#c{idx}",
                    doc_id=doc.doc_id,
                    parent_id=parent_id,
                    article_label=label,
                    article_heading=heading,
                    heading_path=heading_path,
                    text=piece,
                    order=order,
                )
            )
            order += 1
    return chunks
