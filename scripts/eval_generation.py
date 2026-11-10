#!/usr/bin/env python3
"""Gate de generación: abstención + RAGAS sobre el golden set.

Complementa a ``eval_retrieval.py``, que solo mide si se recupera el artículo
correcto. Aquí se mide lo que el sistema **responde**, que es lo que ve el
usuario, en dos niveles:

1. **Abstención y citas** (sin juez LLM, determinista y barato):
   - las preguntas negativas deben responderse con la frase de abstención;
   - las factuales deben citar, y esas citas deben estar *verificadas* contra
     los fragmentos recuperados.
   Esto ya es un gate útil: detecta que el sistema alucina fuentes o que se ha
   vuelto tan conservador que no responde a nada.

2. **RAGAS** (``--ragas``, requiere el grupo ``eval`` y un juez configurado):
   faithfulness, answer_relevancy, context_precision y context_recall.

Ejemplos::

    python scripts/eval_generation.py --golden evals/golden.jsonl
    python scripts/eval_generation.py --ragas --min-faithfulness 0.80
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from normarag.evaluation.retrieval_metrics import GoldenExample, load_golden  # noqa: E402
from normarag.generation.prompts import NO_EVIDENCE_ANSWER  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", default="evals/golden.jsonl")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--min-abstention",
        type=float,
        default=0.80,
        help="Fracción mínima de negativas en las que el sistema debe abstenerse",
    )
    parser.add_argument(
        "--min-citation-rate",
        type=float,
        default=0.70,
        help="Fracción mínima de respuestas factuales con al menos una cita verificada",
    )
    parser.add_argument(
        "--ragas", action="store_true", help="Ejecuta además RAGAS (requiere grupo 'eval')"
    )
    parser.add_argument("--min-faithfulness", type=float, default=0.0)
    parser.add_argument("--out", type=Path, help="Guarda las muestras generadas en JSONL")
    return parser


def _responder(golden: list[GoldenExample], top_k: int) -> list[dict[str, object]]:
    """Genera una respuesta por pregunta con el pipeline real."""
    from normarag.config import Settings
    from normarag.generation.citations import extract_and_verify
    from normarag.generation.context import context_chunks
    from normarag.generation.grounding import answer_is_abstention, is_grounded
    from normarag.generation.llm import AnswerGenerator
    from normarag.retrieval.hybrid import HybridRetriever

    settings = Settings()
    retriever = HybridRetriever(settings)
    generator = AnswerGenerator(settings)

    muestras: list[dict[str, object]] = []
    for i, ejemplo in enumerate(golden, start=1):
        print(f"  [{i}/{len(golden)}] {ejemplo.qid}", file=sys.stderr)
        chunks, reranked = retriever.search(
            ejemplo.question, top_k=top_k, expand_parents=True
        )
        # Se usa exactamente el mismo criterio que la API. Reimplementarlo aquí
        # mediría un sistema distinto del que se despliega, y las dos versiones
        # divergirían en silencio en cuanto alguien tocara una de las dos.
        fundamentado = is_grounded(chunks, settings, reranked=reranked)
        if not fundamentado:
            respuesta = NO_EVIDENCE_ANSWER
            citas: list[object] = []
        else:
            respuesta = generator.answer(ejemplo.question, chunks)
            # Como la API: contra los fragmentos que entraron en el contexto.
            visibles = context_chunks(chunks, settings.context_token_budget)
            citas = list(extract_and_verify(respuesta, visibles))
        muestras.append(
            {
                "qid": ejemplo.qid,
                "tipo": ejemplo.tipo,
                "question": ejemplo.question,
                "answer": respuesta,
                "contexts": [str(c.payload.get("texto", "")) for c in chunks],
                "reference": ejemplo.reference_answer,
                # Dos causas distintas de abstención, y por tanto dos defectos
                # distintos: un umbral mal calibrado no se arregla igual que un
                # modelo que ignora la regla de abstención del prompt. Una sola
                # tasa las confundiría.
                "abstiene_por_umbral": not fundamentado,
                "abstiene_por_modelo": fundamentado and answer_is_abstention(respuesta),
                "se_abstiene": answer_is_abstention(respuesta),
                "n_citas": len(citas),
                "n_citas_verificadas": sum(1 for c in citas if c.verificada),
                # Evidencia recuperada (doc, artículo): permite re-verificar las
                # mismas respuestas offline si cambia el verificador, sin pagar
                # otra vez la recuperación. Exactamente lo que hizo falta cuando
                # el gate destapó el caso de los subapartados.
                "evidencia": [
                    [str(c.payload.get("doc_id", "")), str(c.payload.get("articulo", ""))]
                    for c in chunks
                ],
            }
        )
    return muestras


def _evaluar_abstencion(muestras: list[dict[str, object]], args: argparse.Namespace) -> bool:
    negativas = [m for m in muestras if m["tipo"] == "negativa"]
    factuales = [m for m in muestras if m["tipo"] != "negativa"]

    tasa_abstencion = (
        sum(1 for m in negativas if m["se_abstiene"]) / len(negativas) if negativas else 1.0
    )
    # Una cita sin verificar no cuenta: es justo la alucinación que se quiere cazar.
    tasa_citas = (
        sum(1 for m in factuales if int(m["n_citas_verificadas"]) > 0) / len(factuales)
        if factuales
        else 0.0
    )
    # Falsa abstención: se abstiene en una pregunta que sí tiene respuesta.
    falsas_abstenciones = sum(1 for m in factuales if m["se_abstiene"])

    linea = "-" * 66
    print(linea)
    print(f"{'métrica':<34}{'valor':>10}{'umbral':>10}{'estado':>12}")
    print(linea)
    filas = [
        ("abstención en negativas", tasa_abstencion, args.min_abstention),
        ("respuestas con cita verificada", tasa_citas, args.min_citation_rate),
    ]
    ok = True
    for nombre, valor, umbral in filas:
        estado = "OK" if valor >= umbral else "FALLA"
        ok = ok and valor >= umbral
        print(f"{nombre:<34}{valor:>10.4f}{umbral:>10.2f}{estado:>12}")
    print(linea)
    print(f"negativas: {len(negativas)}  ·  factuales: {len(factuales)}")
    print(f"falsas abstenciones (factuales sin responder): {falsas_abstenciones}")
    # Desglose accionable: si la abstención viene del umbral, se ajusta la
    # configuración; si viene del modelo, se ajusta el prompt.
    print(
        f"  por umbral de score: {sum(1 for m in muestras if m['abstiene_por_umbral'])}"
        f"  ·  por decisión del modelo: "
        f"{sum(1 for m in muestras if m['abstiene_por_modelo'])}"
    )
    # El umbral vigente hace interpretable el número anterior: con 0.0 (el valor
    # de fábrica) toda la abstención recae necesariamente en el modelo.
    from normarag.config import Settings

    s = Settings()
    print(
        f"  umbrales vigentes: con reranker {s.min_score_threshold} · "
        f"sin reranker {s.min_score_threshold_rrf}"
    )
    return ok


def _evaluar_ragas(muestras: list[dict[str, object]], args: argparse.Namespace) -> bool:
    from normarag.config import Settings
    from normarag.evaluation.ragas_suite import RagasSample, run_ragas

    # RAGAS necesita respuesta y contexto: las negativas no aportan (el contexto
    # correcto está vacío) y distorsionarían faithfulness.
    evaluables = [m for m in muestras if m["tipo"] != "negativa" and m["contexts"]]
    if not evaluables:
        print("Sin muestras evaluables por RAGAS", file=sys.stderr)
        return False

    scores = run_ragas(
        [
            RagasSample(
                question=str(m["question"]),
                answer=str(m["answer"]),
                contexts=list(m["contexts"]),  # type: ignore[arg-type]
                reference=str(m["reference"]),
            )
            for m in evaluables
        ],
        Settings(),
    )
    print("\nRAGAS:")
    for nombre, valor in sorted(scores.items()):
        print(f"  {nombre:<26}{valor:>8.4f}")
    faithfulness = scores.get("faithfulness", 0.0)
    if args.min_faithfulness > 0 and faithfulness < args.min_faithfulness:
        print(
            f"\nfaithfulness {faithfulness:.4f} < umbral {args.min_faithfulness}",
            file=sys.stderr,
        )
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    golden = load_golden(args.golden)
    print(f"Generando respuestas para {len(golden)} preguntas...", file=sys.stderr)
    muestras = _responder(golden, args.top_k)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as fh:
            for m in muestras:
                fh.write(json.dumps(m, ensure_ascii=False) + "\n")
        print(f"Muestras guardadas en {args.out}", file=sys.stderr)

    ok = _evaluar_abstencion(muestras, args)
    if args.ragas:
        ok = _evaluar_ragas(muestras, args) and ok

    if not ok:
        print("GATE DE GENERACIÓN: FALLA", file=sys.stderr)
        return 1
    print("GATE DE GENERACIÓN: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
