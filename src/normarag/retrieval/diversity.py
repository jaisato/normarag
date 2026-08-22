"""Selección final con diversidad por artículo.

El problema medido (nDCG@10 de 0,63 en las preguntas multi-artículo del golden,
frente a 0,91 en las factuales): el reranker ordena por relevancia individual,
así que una pregunta que necesita los artículos 21 y 24 puede recibir cinco
fragmentos del 21 antes del primer fragmento del 24. Los cinco dicen casi lo
mismo — y con parent-document expansion se colapsan además en un único bloque —
mientras el segundo artículo de la respuesta queda fuera del top-k.

La corrección es un tope de fragmentos por ``parent_id`` en la selección final:
se recorre el ranking en orden y los fragmentos que exceden el tope de su
artículo se saltan, dejando sitio a artículos distintos. Si aun así no se llena
el top-k (consulta monotema con menos artículos que huecos), se rellena con los
saltados en su orden original: el tope diversifica, nunca descarta evidencia
pudiendo entregarla.

**Dónde se nota y dónde no** (medido): las métricas de recuperación a nivel de
artículo NO se mueven con el tope — idénticas al cuarto decimal — y es por
construcción: la evaluación ya deduplica por ``parent_id``, así que el orden de
la primera aparición de cada artículo no cambia. El valor del tope está en la
**composición del contexto** de ``/ask``: entre los 8 fragmentos que ve el LLM
caben más artículos distintos (y con parent-expansion, más bloques). Eso solo
lo puede medir el gate de generación (¿la respuesta multi cita y verifica AMBOS
artículos?), no hit@k. Por eso viene apagado: se activa para medirse ahí, no
para presumir de una métrica que no puede moverse.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from normarag.retrieval.hybrid import RetrievedChunk

logger = logging.getLogger("normarag.retrieval.diversity")


def diversify_by_parent[T: RetrievedChunk](
    chunks: Sequence[T], top_k: int, max_per_parent: int
) -> list[T]:
    """Selecciona ``top_k`` resultados con como mucho ``max_per_parent`` por artículo.

    Conserva el orden del ranking (los primeros de cada artículo entran en su
    posición) y rellena con los excedentes si faltan resultados. Con
    ``max_per_parent <= 0`` no hace nada: es el interruptor de la ablation.
    """
    if max_per_parent <= 0 or not chunks:
        return list(chunks[:top_k])

    por_parent: dict[str, int] = {}
    elegidos: list[T] = []
    saltados: list[T] = []
    for chunk in chunks:
        parent = str(chunk.payload.get("parent_id", "")) or chunk.id
        if por_parent.get(parent, 0) >= max_per_parent:
            saltados.append(chunk)
            continue
        por_parent[parent] = por_parent.get(parent, 0) + 1
        elegidos.append(chunk)
        if len(elegidos) >= top_k:
            return elegidos

    # No se llenó el top-k con el tope: devolver los saltados es mejor que
    # devolver menos evidencia.
    for chunk in saltados:
        elegidos.append(chunk)
        if len(elegidos) >= top_k:
            break
    return elegidos
