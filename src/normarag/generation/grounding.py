"""Criterio de fundamentación, compartido por la API y por la evaluación.

Vive aquí, y no dentro de ``api/app.py``, por una razón concreta: el gate de
generación tiene que medir **el mismo sistema que se despliega**. Si el script de
evaluación reimplementa "¿hay evidencia suficiente?" con su propio criterio, mide
un sistema que no existe, y las dos implementaciones divergen en silencio en
cuanto alguien toque una de las dos.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from normarag.config import Settings
from normarag.generation.prompts import NO_EVIDENCE_ANSWER


class _Scored(Protocol):
    """Lo mínimo que necesita el criterio: un score y su payload."""

    score: float
    payload: dict[str, Any]


def is_grounded(chunks: Sequence[_Scored], settings: Settings, *, reranked: bool) -> bool:
    """Hay evidencia si llegaron chunks y el mejor score supera el umbral.

    El umbral depende de **qué escala** produjo el score, que no es la misma en
    las dos ramas:

    * Con reranker, el score es del cross-encoder, normalizado a [0, 1].
    * Sin reranker (fallback elegante), el score es de la fusión RRF: del orden
      de 1/(60+rango) ≈ 0,016-0,033.

    Con un único umbral, el valor razonable para una rama deja la otra
    inservible: ``0.25`` sobre scores RRF hace que *toda* consulta responda
    "no consta". Y el fallback no es un caso raro — el reranker vive en el grupo
    opcional ``rerank``, que la instalación de desarrollo no incluye.
    """
    if not chunks:
        return False
    threshold = settings.min_score_threshold if reranked else settings.min_score_threshold_rrf
    if threshold > 0 and chunks[0].score < threshold:
        return False
    return True


def answer_is_abstention(answer: str) -> bool:
    """La respuesta generada es la abstención canónica."""
    return answer.strip().startswith(NO_EVIDENCE_ANSWER)
