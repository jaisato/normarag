import math

import pytest

from normarag.evaluation.retrieval_metrics import ndcg_at_k
from normarag.retrieval.fusion import rrf_fuse


def test_repeated_relevant_document_cannot_exceed_perfect_ndcg():
    assert ndcg_at_k(["a"], ["a", "a", "a"]) == 1.0


def test_duplicate_keeps_its_rank_slot_without_extra_relevance_credit():
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k(["a", "b"], ["a", "a", "b"]) == pytest.approx(1.5 / ideal)


def test_rrf_counts_a_document_once_per_ranking_but_across_both_branches():
    scores = dict(rrf_fuse([["a", "a", "b"], ["a"]]))
    assert scores["a"] == pytest.approx(2 / 61)
    assert scores["b"] == pytest.approx(1 / 63)
