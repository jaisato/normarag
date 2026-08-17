#!/usr/bin/env python3
"""Evaluación de recuperación con umbrales (gate de CI).

Ejecuta el golden set contra el retriever híbrido real (Qdrant + embeddings) y
calcula hit@k, MRR y nDCG@10 a nivel de artículo (parent_id). Imprime una tabla
y devuelve exit code 1 si alguna métrica cae por debajo de su umbral.

Modos:

* Normal (por defecto): requiere Qdrant poblado y el grupo de embeddings
  instalado. Es el modo del workflow eval.yml (runner self-hosted).
* ``--self-test``: verifica el cableado de métricas con un run sintético, sin
  servicios externos (útil como smoke en cualquier entorno).

Ejemplos::

    python scripts/eval_retrieval.py --golden evals/golden.jsonl
    python scripts/eval_retrieval.py --self-test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Permite ejecutar el script sin instalar el paquete (repos recién clonados).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from normarag.evaluation.retrieval_metrics import (  # noqa: E402
    GoldenExample,
    RetrievalReport,
    evaluate_run,
    load_golden,
    parents_from_payloads,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", default="evals/golden.jsonl", help="Ruta del golden JSONL")
    parser.add_argument("--k", type=int, default=5, help="k para hit@k")
    parser.add_argument("--top-n", type=int, default=20, help="Resultados pedidos al retriever")
    parser.add_argument("--min-hit", type=float, default=0.60, help="Umbral hit@k")
    parser.add_argument("--min-mrr", type=float, default=0.50, help="Umbral MRR")
    parser.add_argument("--min-ndcg", type=float, default=0.50, help="Umbral nDCG@10")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Verificación sintética del cableado (sin Qdrant ni embeddings)",
    )
    return parser


def run_against_retriever(golden: list[GoldenExample], top_n: int) -> dict[str, list[str]]:
    """Consulta el retriever híbrido real para cada pregunta del golden set."""
    from normarag.config import Settings
    from normarag.retrieval.hybrid import HybridRetriever

    retriever = HybridRetriever(Settings())
    run: dict[str, list[str]] = {}
    for example in golden:
        chunks, _ = retriever.search(example.question, top_k=top_n)
        run[example.qid] = parents_from_payloads([c.payload for c in chunks])
    return run


def synthetic_run(golden: list[GoldenExample]) -> dict[str, list[str]]:
    """Run sintético: el relevante en primera posición (self-test del cableado)."""
    return {ex.qid: [ex.relevant_ids[0], "ruido#art-0"] for ex in golden}


def print_table(report: RetrievalReport, args: argparse.Namespace) -> None:
    line = "-" * 58
    print(line)
    print(f"{'métrica':<14}{'valor':>10}{'umbral':>10}{'estado':>12}")
    print(line)
    rows = [
        (f"hit@{report.k}", report.hit_at_k, args.min_hit),
        ("MRR", report.mrr, args.min_mrr),
        ("nDCG@10", report.ndcg_at_10, args.min_ndcg),
    ]
    for name, value, threshold in rows:
        status = "OK" if value >= threshold else "FALLA"
        print(f"{name:<14}{value:>10.4f}{threshold:>10.2f}{status:>12}")
    print(line)
    print(f"consultas: {report.n_queries}")


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    golden = load_golden(args.golden)

    if args.self_test:
        run = synthetic_run(golden)
    else:
        run = run_against_retriever(golden, args.top_n)

    report = evaluate_run(golden, run, k=args.k)
    print_table(report, args)

    passed = (
        report.hit_at_k >= args.min_hit
        and report.mrr >= args.min_mrr
        and report.ndcg_at_10 >= args.min_ndcg
    )
    if not passed:
        print("GATE: FALLA — alguna métrica está por debajo del umbral", file=sys.stderr)
        return 1
    print("GATE: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
