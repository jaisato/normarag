#!/usr/bin/env python3
"""Evaluación de recuperación con umbrales (quality gate, bajo demanda en eval.yml).

Ejecuta el golden set contra el retriever híbrido real (Qdrant + embeddings) y
calcula hit@k, MRR y nDCG@10 a nivel de artículo (parent_id). Imprime una tabla
y devuelve exit code 1 si alguna métrica cae por debajo de su umbral.

Modos:

* Normal (por defecto): requiere Qdrant poblado y el grupo de embeddings
  instalado. Es el modo del workflow eval.yml (runner self-hosted).
* ``--self-test``: verifica el cableado de métricas con un run sintético, sin
  servicios externos (útil como smoke en cualquier entorno).
* ``--validate-golden``: comprueba contra el índice real que cada ``relevant_id``
  del golden set existe. Un identificador mal escrito degradaría las métricas en
  silencio y parecería un fallo de recuperación.
* ``--ablations``: recorre las configuraciones (denso solo, híbrido, +reranker)
  y emite la tabla en markdown lista para pegar en el README.

Ejemplos::

    python scripts/eval_retrieval.py --golden evals/golden.jsonl
    python scripts/eval_retrieval.py --self-test
    python scripts/eval_retrieval.py --validate-golden
    python scripts/eval_retrieval.py --ablations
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
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument(
        "--self-test",
        action="store_true",
        help="Verificación sintética del cableado (sin Qdrant ni embeddings)",
    )
    modo.add_argument(
        "--validate-golden",
        action="store_true",
        help="Comprueba contra el índice que cada relevant_id del golden existe",
    )
    modo.add_argument(
        "--ablations",
        action="store_true",
        help="Recorre las configuraciones y emite la tabla de ablations en markdown",
    )
    return parser


def _retriever(**overrides):
    """Construye el retriever híbrido con la configuración indicada."""
    from normarag.config import Settings
    from normarag.retrieval.hybrid import HybridRetriever

    return HybridRetriever(Settings(**overrides))


def run_against_retriever(
    golden: list[GoldenExample], top_n: int, **overrides
) -> dict[str, list[str]]:
    """Consulta el retriever híbrido real para cada pregunta del golden set."""
    retriever = _retriever(**overrides)
    run: dict[str, list[str]] = {}
    for example in golden:
        chunks, _ = retriever.search(example.question, top_k=top_n)
        run[example.qid] = parents_from_payloads([c.payload for c in chunks])
    return run


def synthetic_run(golden: list[GoldenExample]) -> dict[str, list[str]]:
    """Run sintético: el relevante en primera posición (self-test del cableado)."""
    return {
        ex.qid: [*ex.relevant_ids, "ruido#art-0"] for ex in golden if ex.relevant_ids
    }


def validate_golden(golden: list[GoldenExample]) -> int:
    """Comprueba que cada ``relevant_id`` existe realmente en la colección.

    Sin red no se pueden verificar los identificadores de artículo al escribirlos,
    y un ``BOE-A-2015-10565#art-211`` mal tecleado no falla: simplemente nunca se
    recupera, y la métrica baja como si el retriever fuera peor de lo que es.
    Este modo convierte ese fallo silencioso en un error explícito.
    """
    from qdrant_client import models

    from normarag.config import Settings
    from normarag.indexing.collection import get_client

    settings = Settings()
    client = get_client(settings)
    esperados = sorted({rid for ex in golden for rid in ex.relevant_ids})
    print(f"Validando {len(esperados)} identificadores de artículo contra "
          f"'{settings.qdrant_collection}'...\n")

    faltantes: list[str] = []
    for parent_id in esperados:
        puntos, _ = client.scroll(
            collection_name=settings.qdrant_collection,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="parent_id", match=models.MatchValue(value=parent_id)
                    )
                ]
            ),
            limit=1,
            with_payload=False,
        )
        if not puntos:
            faltantes.append(parent_id)

    negativas = [ex.qid for ex in golden if ex.es_negativa]
    print(f"preguntas totales:   {len(golden)}")
    print(f"  negativas:         {len(negativas)} (sin artículo relevante, es lo correcto)")
    print(f"identificadores:     {len(esperados)}")
    print(f"  encontrados:       {len(esperados) - len(faltantes)}")
    print(f"  NO encontrados:    {len(faltantes)}")
    if faltantes:
        print("\nEstos identificadores no existen en el índice. O el artículo no está")
        print("ingerido, o el identificador del golden set está mal escrito:")
        for parent_id in faltantes:
            afectadas = [ex.qid for ex in golden if parent_id in ex.relevant_ids]
            print(f"  - {parent_id}  (preguntas: {', '.join(afectadas)})")
        return 1
    print("\nVALIDACIÓN: OK — todos los artículos de referencia están en el índice")
    return 0


#: Configuraciones de la tabla de ablations. Cada una es un cambio de Settings:
#: el diseño del sistema deja cada variante a un flag, que es justo lo que hace
#: la tabla reproducible en vez de un ejercicio manual.
ABLATIONS = [
    ("Denso solo", {"rerank_enabled": False, "sparse_enabled": False}),
    ("Disperso solo (BM25)", {"rerank_enabled": False, "dense_enabled": False}),
    ("Híbrido (RRF)", {"rerank_enabled": False}),
    ("Híbrido + reranker", {"rerank_enabled": True}),
    ("Híbrido + reranker + multi-query", {"rerank_enabled": True, "multi_query_enabled": True}),
    (
        "Híbrido + reranker + diversidad",
        {"rerank_enabled": True, "max_fragments_per_parent": 2},
    ),
    (
        "Híbrido + reranker + descomposición",
        {"rerank_enabled": True, "query_decomposition_enabled": True},
    ),
]


def run_ablations(golden: list[GoldenExample], args: argparse.Namespace) -> int:
    """Recorre las configuraciones y emite la tabla de ablations en markdown."""
    filas: list[tuple[str, RetrievalReport]] = []
    for nombre, overrides in ABLATIONS:
        print(f"Evaluando: {nombre} ...", file=sys.stderr)
        try:
            run = run_against_retriever(golden, args.top_n, **overrides)
        except Exception as exc:  # noqa: BLE001 - una variante rota no aborta la tabla
            print(f"  fallo: {exc}", file=sys.stderr)
            continue
        filas.append((nombre, evaluate_run(golden, run, k=args.k)))

    if not filas:
        print("Ninguna configuración pudo evaluarse", file=sys.stderr)
        return 1

    print(f"\n| Configuración | hit@{args.k} | MRR | nDCG@10 |")
    print("|---|---|---|---|")
    for nombre, report in filas:
        print(
            f"| {nombre} | {report.hit_at_k:.3f} | {report.mrr:.3f} | "
            f"{report.ndcg_at_10:.3f} |"
        )
    print(f"\n<!-- {filas[0][1].n_queries} preguntas evaluables "
          f"+ {filas[0][1].n_negativas} negativas -->")
    return 0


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

    # El desglose por tipo es lo que permite ver que, por ejemplo, la rama léxica
    # no funciona aunque la media global salga bien.
    if len(report.por_tipo) > 1:
        print(f"{'tipo':<14}{'n':>6}{'hit':>10}{'MRR':>10}{'nDCG@10':>12}")
        print(line)
        for tipo, m in report.por_tipo.items():
            print(
                f"{tipo:<14}{int(m['n']):>6}{m['hit']:>10.4f}"
                f"{m['mrr']:>10.4f}{m['ndcg10']:>12.4f}"
            )
        print(line)
    print(f"consultas evaluables: {report.n_queries}  ·  negativas: {report.n_negativas}")


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    golden = load_golden(args.golden)

    if args.validate_golden:
        return validate_golden(golden)
    if args.ablations:
        return run_ablations(golden, args)

    run = synthetic_run(golden) if args.self_test else run_against_retriever(golden, args.top_n)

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
