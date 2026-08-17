"""Métricas de recuperación clásicas, puras y deterministas (sin deps pesadas).

Estas métricas (hit@k, MRR, nDCG@10) no requieren juez LLM: son el quality gate
rápido de CI en cada PR. RAGAS (faithfulness, context precision/recall...) se
ejecuta en nightly con juez configurable (ver ragas_suite.py).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class GoldenExample:
    """Entrada del golden set: pregunta + ids de artículos relevantes."""

    qid: str
    question: str
    relevant_ids: tuple[str, ...]
    reference_answer: str = ""


@dataclass(slots=True)
class RetrievalReport:
    """Métricas medias de una ejecución sobre el golden set."""

    n_queries: int
    hit_at_k: float
    mrr: float
    ndcg_at_10: float
    k: int
    per_query: dict[str, dict[str, float]] = field(default_factory=dict)


def load_golden(path: Path | str) -> list[GoldenExample]:
    """Carga el golden set desde un JSONL (una entrada por línea)."""
    examples: list[GoldenExample] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        examples.append(
            GoldenExample(
                qid=str(raw["qid"]),
                question=str(raw["question"]),
                relevant_ids=tuple(raw["relevant_ids"]),
                reference_answer=str(raw.get("reference_answer", "")),
            )
        )
    return examples


def hit_at_k(relevant: Sequence[str], retrieved: Sequence[str], k: int) -> float:
    """1.0 si algún relevante aparece en los primeros ``k``; 0.0 si no."""
    relevant_set = set(relevant)
    return 1.0 if any(item in relevant_set for item in retrieved[:k]) else 0.0


def reciprocal_rank(relevant: Sequence[str], retrieved: Sequence[str]) -> float:
    """1/rank del primer relevante (0.0 si no aparece)."""
    relevant_set = set(relevant)
    for position, item in enumerate(retrieved, start=1):
        if item in relevant_set:
            return 1.0 / position
    return 0.0


def ndcg_at_k(relevant: Sequence[str], retrieved: Sequence[str], k: int = 10) -> float:
    """nDCG@k con relevancia binaria.

    DCG = sum(rel_i / log2(i + 1)); el ideal coloca todos los relevantes al
    principio. Devuelve 0.0 si no hay relevantes.
    """
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    dcg = sum(
        1.0 / math.log2(position + 1)
        for position, item in enumerate(retrieved[:k], start=1)
        if item in relevant_set
    )
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(position + 1) for position in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_run(
    golden: Sequence[GoldenExample],
    run: dict[str, Sequence[str]],
    *,
    k: int = 5,
) -> RetrievalReport:
    """Evalúa un run {qid -> ids recuperados ordenados} contra el golden set."""
    if not golden:
        raise ValueError("Golden set vacío")
    per_query: dict[str, dict[str, float]] = {}
    hits: list[float] = []
    rrs: list[float] = []
    ndcgs: list[float] = []
    for example in golden:
        retrieved = list(run.get(example.qid, []))
        h = hit_at_k(example.relevant_ids, retrieved, k)
        rr = reciprocal_rank(example.relevant_ids, retrieved)
        nd = ndcg_at_k(example.relevant_ids, retrieved, 10)
        per_query[example.qid] = {"hit": h, "rr": rr, "ndcg10": nd}
        hits.append(h)
        rrs.append(rr)
        ndcgs.append(nd)
    n = len(golden)
    return RetrievalReport(
        n_queries=n,
        hit_at_k=sum(hits) / n,
        mrr=sum(rrs) / n,
        ndcg_at_10=sum(ndcgs) / n,
        k=k,
        per_query=per_query,
    )


def parents_from_payloads(payloads: Sequence[dict[str, object]]) -> list[str]:
    """Convierte payloads de chunks en una lista de parent_id únicos ordenados.

    Se evalúa a nivel de artículo (parent), no de chunk: recuperar cualquier
    fragmento del artículo correcto cuenta como acierto.
    """
    seen: set[str] = set()
    parents: list[str] = []
    for payload in payloads:
        parent = str(payload.get("parent_id") or payload.get("doc_id") or "")
        if parent and parent not in seen:
            seen.add(parent)
            parents.append(parent)
    return parents
