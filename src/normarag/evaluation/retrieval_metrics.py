"""Métricas de recuperación clásicas, puras y deterministas (sin deps pesadas).

Estas métricas (hit@k, MRR, nDCG@10) no requieren juez LLM: son el quality gate
rápido que ejecuta eval.yml bajo demanda (el CI de cada PR solo corre el
self-test, sin Qdrant). RAGAS (faithfulness, context precision/recall...) se
ejecuta en ese mismo workflow con ``--ragas`` y juez configurable (ver
ragas_suite.py).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

#: Preguntas cuya respuesta correcta es abstenerse: no hay artículo relevante.
#: Se excluyen de las métricas de recuperación (hit@k sobre un conjunto de
#: relevantes vacío no está definido) y se miden aparte, en el gate de
#: generación. Sin ellas, un sistema que responde siempre algo puntúa igual que
#: uno que sabe cuándo callar.
TIPO_NEGATIVA = "negativa"


@dataclass(slots=True)
class GoldenExample:
    """Entrada del golden set: pregunta + ids de artículos relevantes."""

    qid: str
    question: str
    relevant_ids: tuple[str, ...]
    reference_answer: str = ""
    #: "factual" | "lexica" | "multi" | "negativa". Permite desglosar las
    #: métricas: una media global esconde que la rama léxica no funciona.
    tipo: str = "factual"

    @property
    def es_negativa(self) -> bool:
        """La respuesta correcta es abstenerse."""
        return self.tipo == TIPO_NEGATIVA or not self.relevant_ids


@dataclass(slots=True)
class RetrievalReport:
    """Métricas medias de una ejecución sobre el golden set."""

    n_queries: int
    hit_at_k: float
    mrr: float
    ndcg_at_10: float
    k: int
    per_query: dict[str, dict[str, float]] = field(default_factory=dict)
    #: Mismas métricas restringidas a cada ``tipo``, para ver dónde falla.
    por_tipo: dict[str, dict[str, float]] = field(default_factory=dict)
    #: Preguntas negativas, excluidas de las medias de arriba.
    n_negativas: int = 0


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
                tipo=str(raw.get("tipo", "factual")),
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
    dcg = 0.0
    seen: set[str] = set()
    for position, item in enumerate(retrieved[:k], start=1):
        if item in relevant_set and item not in seen:
            dcg += 1.0 / math.log2(position + 1)
        seen.add(item)
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(position + 1) for position in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_run(
    golden: Sequence[GoldenExample],
    run: dict[str, Sequence[str]],
    *,
    k: int = 5,
) -> RetrievalReport:
    """Evalúa un run {qid -> ids recuperados ordenados} contra el golden set.

    Las preguntas negativas (sin artículo relevante) se excluyen de las medias:
    hit@k sobre un conjunto de relevantes vacío no está definido, y promediar
    ceros castigaría al sistema por acertar. Se miden en el gate de generación,
    donde lo que se comprueba es que el sistema se abstenga.
    """
    if not golden:
        raise ValueError("Golden set vacío")
    evaluables = [e for e in golden if not e.es_negativa]
    if not evaluables:
        raise ValueError("El golden set solo contiene preguntas negativas")

    per_query: dict[str, dict[str, float]] = {}
    por_tipo_acc: dict[str, list[tuple[float, float, float]]] = {}
    hits: list[float] = []
    rrs: list[float] = []
    ndcgs: list[float] = []
    for example in evaluables:
        retrieved = list(run.get(example.qid, []))
        h = hit_at_k(example.relevant_ids, retrieved, k)
        rr = reciprocal_rank(example.relevant_ids, retrieved)
        nd = ndcg_at_k(example.relevant_ids, retrieved, 10)
        per_query[example.qid] = {"hit": h, "rr": rr, "ndcg10": nd}
        por_tipo_acc.setdefault(example.tipo, []).append((h, rr, nd))
        hits.append(h)
        rrs.append(rr)
        ndcgs.append(nd)

    n = len(evaluables)
    por_tipo = {
        tipo: {
            "n": float(len(vals)),
            "hit": sum(v[0] for v in vals) / len(vals),
            "mrr": sum(v[1] for v in vals) / len(vals),
            "ndcg10": sum(v[2] for v in vals) / len(vals),
        }
        for tipo, vals in sorted(por_tipo_acc.items())
    }
    return RetrievalReport(
        n_queries=n,
        hit_at_k=sum(hits) / n,
        mrr=sum(rrs) / n,
        ndcg_at_10=sum(ndcgs) / n,
        k=k,
        per_query=per_query,
        por_tipo=por_tipo,
        n_negativas=len(golden) - n,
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
