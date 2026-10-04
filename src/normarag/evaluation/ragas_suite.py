"""Runner RAGAS (grupo opcional ``eval``; imports perezosos).

Ejecuta faithfulness, answer_relevancy, context_precision y context_recall con
un juez configurable vía LiteLLM (``NORMARAG_JUDGE_MODEL`` /
``NORMARAG_JUDGE_API_BASE``). Pensado para eval.yml bajo demanda (``--ragas``),
no para el smoke de cada PR (ese usa retrieval_metrics, sin juez).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from normarag.config import Settings

logger = logging.getLogger("normarag.evaluation.ragas")


@dataclass(slots=True)
class RagasSample:
    """Muestra de evaluación end-to-end para RAGAS."""

    question: str
    answer: str
    contexts: list[str]
    reference: str = ""


def run_ragas(samples: Sequence[RagasSample], settings: Settings) -> dict[str, float]:
    """Evalúa las muestras con RAGAS y devuelve las medias por métrica.

    Raises:
        RuntimeError: si el grupo opcional ``eval`` no está instalado o el juez
            no está configurado correctamente.
    """
    try:
        # Imports perezosos: ragas/datasets solo con el grupo "eval".
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:  # pragma: no cover - depende del entorno
        raise RuntimeError(
            "RAGAS no instalado: pip install -e '.[eval]' para la suite RAGAS"
        ) from exc

    judge_model = settings.judge_model or settings.llm_model
    judge_kwargs: dict[str, str] = {}
    if settings.judge_api_base or settings.llm_api_base:
        judge_kwargs["api_base"] = settings.judge_api_base or settings.llm_api_base
    if settings.judge_api_key:
        judge_kwargs["api_key"] = settings.judge_api_key

    try:
        # ragas >= 0.2: fábrica de LLM compatible con proveedores OpenAI-like.
        from ragas.llms import llm_factory

        judge = llm_factory(model=judge_model, **judge_kwargs)  # type: ignore[arg-type]
    except Exception as exc:  # pragma: no cover - depende de la versión de ragas
        raise RuntimeError(
            f"No se pudo configurar el juez RAGAS ({judge_model}): {exc}. "
            "Revisa NORMARAG_JUDGE_MODEL / NORMARAG_JUDGE_API_BASE."
        ) from exc

    dataset = Dataset.from_dict(
        {
            "question": [s.question for s in samples],
            "answer": [s.answer for s in samples],
            "contexts": [s.contexts for s in samples],
            "ground_truth": [s.reference for s in samples],
        }
    )
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge,
    )
    scores = {name: float(value) for name, value in dict(result).items()}
    logger.info("RAGAS: %s", scores)
    return scores
