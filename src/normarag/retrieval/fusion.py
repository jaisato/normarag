"""Fusión Reciprocal Rank Fusion (RRF) pura.

En producción la fusión la hace Qdrant en el servidor (Query API con
``FusionQuery(RRF)``); esta implementación de referencia sirve para tests,
para la evaluación offline y para documentar el comportamiento esperado:

    score(d) = sum_r 1 / (k + rank_r(d))

con ``rank_r`` empezando en 1 y ``k`` amortiguando la cabeza del ranking.
"""

from __future__ import annotations

from collections.abc import Sequence


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fusiona varios rankings por RRF.

    Args:
        rankings: listas de ids ordenadas de mejor a peor (una por rama).
        k: constante de amortiguación (60 es el valor clásico del paper).

    Returns:
        Lista de pares (id, score) ordenada por score descendente. Ante empate,
        se desempata por orden de primera aparición (estable y determinista).
    """
    if k <= 0:
        raise ValueError("k debe ser positivo")
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    counter = 0
    for ranking in rankings:
        seen_in_ranking: set[str] = set()
        for position, item_id in enumerate(ranking, start=1):
            if item_id in seen_in_ranking:
                continue
            seen_in_ranking.add(item_id)
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + position)
            if item_id not in first_seen:
                first_seen[item_id] = counter
                counter += 1
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))
