"""Tests de las métricas de recuperación (hit@k, MRR, nDCG@10)."""

from __future__ import annotations

import math

import pytest

from normarag.evaluation.retrieval_metrics import (
    GoldenExample,
    evaluate_run,
    hit_at_k,
    ndcg_at_k,
    parents_from_payloads,
    reciprocal_rank,
)


def test_hit_at_k() -> None:
    assert hit_at_k(["a"], ["b", "a", "c"], 1) == 0.0
    assert hit_at_k(["a"], ["b", "a", "c"], 2) == 1.0
    assert hit_at_k(["a"], [], 5) == 0.0


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["a"], ["a", "b"]) == 1.0
    assert reciprocal_rank(["a"], ["b", "a"]) == pytest.approx(0.5)
    assert reciprocal_rank(["a"], ["b", "c"]) == 0.0


def test_ndcg_perfecto_y_parcial() -> None:
    assert ndcg_at_k(["a"], ["a", "b", "c"], 10) == pytest.approx(1.0)
    # Relevantes {a, b}; recuperados [a, x, b]:
    # DCG = 1/log2(2) + 1/log2(4) = 1.5 ; IDCG = 1/log2(2) + 1/log2(3)
    expected = 1.5 / (1.0 + 1.0 / math.log2(3))
    assert ndcg_at_k(["a", "b"], ["a", "x", "b"], 10) == pytest.approx(expected)
    assert ndcg_at_k(["a"], ["x", "y"], 10) == 0.0


def test_evaluate_run_promedia() -> None:
    golden = [
        GoldenExample(qid="q1", question="p1", relevant_ids=("d1",)),
        GoldenExample(qid="q2", question="p2", relevant_ids=("d2",)),
    ]
    run = {"q1": ["d1", "x"], "q2": ["x", "y"]}
    report = evaluate_run(golden, run, k=5)
    assert report.n_queries == 2
    assert report.hit_at_k == pytest.approx(0.5)
    assert report.mrr == pytest.approx(0.5)
    assert report.ndcg_at_10 == pytest.approx(0.5)
    assert report.per_query["q1"]["rr"] == 1.0
    assert report.per_query["q2"]["hit"] == 0.0


def test_evaluate_run_golden_vacio() -> None:
    with pytest.raises(ValueError):
        evaluate_run([], {})


def test_parents_from_payloads_dedup_ordenado() -> None:
    payloads = [
        {"parent_id": "D#art-1"},
        {"parent_id": "D#art-1"},
        {"parent_id": "D#art-2"},
        {"doc_id": "E"},
        {},
    ]
    assert parents_from_payloads(payloads) == ["D#art-1", "D#art-2", "E"]
