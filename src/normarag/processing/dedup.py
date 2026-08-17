"""Deduplicación exacta de chunks por hash SHA-256 del texto normalizado.

TODO(jairo): casi-duplicados (consolidaciones de normas) con MinHash/LSH y
marcado de versiones ``superseded`` en el payload de Qdrant.
"""

from __future__ import annotations

import hashlib

from normarag.processing.chunker import Chunk


def normalize_for_hash(text: str) -> str:
    """Normaliza el texto para el hash: colapsa espacios en blanco."""
    return " ".join(text.split())


def content_hash(text: str) -> str:
    """SHA-256 (hex) del texto normalizado."""
    return hashlib.sha256(normalize_for_hash(text).encode("utf-8")).hexdigest()


def deduplicate_chunks(chunks: list[Chunk]) -> tuple[list[Chunk], int]:
    """Elimina chunks con contenido idéntico (conserva la primera aparición).

    La comparación se hace sobre ``chunk.text`` (cuerpo limpio, sin la cabecera
    contextual) y **acotada al mismo ``parent_id``**. Ambas cosas importan:

    * Sobre el texto enriquecido la deduplicación era inútil, porque la cabecera
      incluye la etiqueta del artículo y hacía distinto todo par de textos
      iguales de artículos distintos.
    * Deduplicar *entre* artículos distintos sería peor que no deduplicar:
      borraría del índice un artículo legítimo cuyo texto coincide con otro
      (remisiones y fórmulas repetidas son habituales en el BOE).

    Returns:
        Tupla (chunks únicos en orden original, número de descartados).
    """
    seen: set[tuple[str, str]] = set()
    unique: list[Chunk] = []
    dropped = 0
    for chunk in chunks:
        key = (chunk.parent_id, content_hash(chunk.text))
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        unique.append(chunk)
    return unique, dropped
