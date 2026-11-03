"""Deduplicación exacta de chunks por hash SHA-256 del texto normalizado.

Los chunks que sobreviven salen con ``order`` renumerado por documento (0, 1,
2… sin huecos): el chunker numera antes de deduplicar y cada descarte dejaba un
hueco en el ``orden`` del payload.

TODO(jairo): casi-duplicados (consolidaciones de normas) con MinHash/LSH y
marcado de versiones ``superseded`` en el payload de Qdrant.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace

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

    Los supervivientes se renumeran (:func:`_renumber_order`): ``order`` es el
    ``orden`` del payload, la posición del fragmento en su documento, y cada
    descarte dejaba un hueco porque el chunker numera antes. El ``chunk_id`` no
    cambia, y con él tampoco el id de punto en Qdrant.

    Returns:
        Tupla (chunks únicos en orden original y con ``order`` 0, 1, 2… por
        documento, número de descartados).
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
    return _renumber_order(unique), dropped


def _renumber_order(chunks: list[Chunk]) -> list[Chunk]:
    """Los mismos chunks con ``order`` 0, 1, 2… dentro de cada documento.

    La posición nueva es el puesto del chunk entre los de su ``doc_id`` según
    el ``order`` que traía (con el de la lista como desempate): se conserva el
    orden relativo y la base 0 del chunker. La lista sale en el orden en que
    entró y no se modifica ningún chunk en sitio: los que cambian de posición
    se copian.
    """
    by_doc: dict[str, list[tuple[int, int]]] = {}
    for index, chunk in enumerate(chunks):
        by_doc.setdefault(chunk.doc_id, []).append((chunk.order, index))
    position: dict[int, int] = {}
    for keys in by_doc.values():
        for new_order, (_, index) in enumerate(sorted(keys)):
            position[index] = new_order
    return [
        chunk if chunk.order == position[index] else replace(chunk, order=position[index])
        for index, chunk in enumerate(chunks)
    ]
