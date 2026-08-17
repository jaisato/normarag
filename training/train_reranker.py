#!/usr/bin/env python3
"""Fine-tuning del reranker cross-encoder sobre el corpus normativo.

Reutiliza el minado de ``train_embeddings.py``: de cada triplete
(consulta sintética, positivo, hard negative BM25) salen **dos** ejemplos
etiquetados, que es lo que come un cross-encoder:

    (consulta, positivo, 1.0)
    (consulta, negativo, 0.0)

El hard negative importa más aquí que en el entrenamiento del bi-encoder: un
cross-encoder que solo ve negativos aleatorios aprende a distinguir "habla del
mismo tema" de "no habla del mismo tema", que es justo lo que la primera fase de
recuperación ya resuelve. Lo que debe aprender es a separar dos fragmentos que
hablan del mismo tema pero solo uno responde a la pregunta.

Pipeline:

1. **Minado** (sin GPU): ``mine_pairs`` sobre el JSONL de chunks.
2. **Split** por ``parent_id``, no por ejemplo: dos trozos del mismo artículo en
   train y en validación filtrarían información entre particiones.
3. **Entrenamiento** (GPU, grupo ``rerank``): ``CrossEncoder`` con una sola
   etiqueta y pérdida binaria.

Ejemplos::

    # Solo preparar los pares etiquetados (sin GPU ni sentence-transformers):
    python training/train_reranker.py --chunks-file data/chunks.jsonl \
        --pairs-out data/rerank_pairs.jsonl --dry-run

    # Entrenar (requiere pip install -e ".[rerank]"):
    python training/train_reranker.py --chunks-file data/chunks.jsonl \
        --base-model BAAI/bge-reranker-v2-m3 --output-dir models/reranker-normativa

Medir before/after con ``scripts/eval_retrieval.py --ablations`` y añadir la fila
a la tabla del README: un reranker ajustado que no mueve nDCG@10 no vale el coste
de mantenerlo.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_embeddings import CorpusChunk, load_chunks, mine_pairs  # noqa: E402


def build_labeled_pairs(triplets: list[dict[str, str]]) -> list[dict[str, object]]:
    """Convierte tripletes en pares etiquetados para el cross-encoder."""
    pares: list[dict[str, object]] = []
    for triplete in triplets:
        consulta = triplete["query"]
        if triplete.get("positive"):
            pares.append({"query": consulta, "passage": triplete["positive"], "label": 1.0})
        if triplete.get("negative"):
            pares.append({"query": consulta, "passage": triplete["negative"], "label": 0.0})
    return pares


def split_by_parent(
    chunks: list[CorpusChunk], val_fraction: float, seed: int
) -> tuple[set[str], set[str]]:
    """Reparte los ``parent_id`` entre train y validación.

    El split va por artículo, no por ejemplo: dos fragmentos del mismo artículo
    comparten casi todo el texto, así que repartirlos entre particiones daría una
    métrica de validación optimista y falsa.
    """
    parents = sorted({c.parent_id for c in chunks})
    random.Random(seed).shuffle(parents)
    corte = max(1, int(len(parents) * val_fraction)) if len(parents) > 1 else 0
    return set(parents[corte:]), set(parents[:corte])


def train(
    pares_train: list[dict[str, object]],
    pares_val: list[dict[str, object]],
    *,
    base_model: str,
    output_dir: Path,
    epochs: int,
    batch_size: int,
) -> None:
    """Entrena el cross-encoder (import perezoso de torch/sentence-transformers)."""
    try:
        from sentence_transformers import InputExample
        from sentence_transformers.cross_encoder import CrossEncoder
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise SystemExit(
            "sentence-transformers no instalado: pip install -e '.[rerank]'"
        ) from exc

    # num_labels=1 => una única salida con sigmoide: mismo contrato de score que
    # espera CrossEncoderReranker (valores en [0, 1]).
    model = CrossEncoder(base_model, num_labels=1, max_length=512)
    ejemplos = [
        InputExample(texts=[str(p["query"]), str(p["passage"])], label=float(p["label"]))
        for p in pares_train
    ]
    loader = DataLoader(ejemplos, shuffle=True, batch_size=batch_size)

    evaluator = None
    if pares_val:
        try:
            from sentence_transformers.cross_encoder.evaluation import (
                CEBinaryClassificationEvaluator,
            )

            evaluator = CEBinaryClassificationEvaluator(
                sentence_pairs=[[str(p["query"]), str(p["passage"])] for p in pares_val],
                labels=[int(p["label"]) for p in pares_val],
                name="normativa-val",
            )
        except ImportError:
            print("Evaluador no disponible en esta versión; se entrena sin validación",
                  file=sys.stderr)

    model.fit(
        train_dataloader=loader,
        evaluator=evaluator,
        epochs=epochs,
        warmup_steps=int(0.1 * len(loader) * epochs),
        output_path=str(output_dir),
        show_progress_bar=True,
    )
    print(f"Reranker guardado en {output_dir}")
    print("Siguiente paso: medir con 'python scripts/eval_retrieval.py --ablations'")
    print(f"apuntando NORMARAG_RERANK_MODEL={output_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks-file", required=True, type=Path)
    parser.add_argument("--pairs-out", type=Path, help="Guardar los pares etiquetados (JSONL)")
    parser.add_argument("--base-model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--output-dir", type=Path, default=Path("models/reranker-normativa"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--queries-per-chunk", type=int, default=2)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run", action="store_true", help="Solo preparar los pares, sin entrenar"
    )
    args = parser.parse_args(argv)

    chunks = load_chunks(args.chunks_file)
    if not chunks:
        print("No hay chunks válidos en el fichero de entrada", file=sys.stderr)
        return 1

    parents_train, parents_val = split_by_parent(chunks, args.val_fraction, args.seed)
    chunks_train = [c for c in chunks if c.parent_id in parents_train]
    chunks_val = [c for c in chunks if c.parent_id in parents_val]

    pares_train = build_labeled_pairs(
        mine_pairs(chunks_train, queries_per_chunk=args.queries_per_chunk, seed=args.seed)
    )
    pares_val = (
        build_labeled_pairs(
            mine_pairs(chunks_val, queries_per_chunk=1, seed=args.seed)
        )
        if chunks_val
        else []
    )
    print(
        f"Artículos: {len(parents_train)} train / {len(parents_val)} validación\n"
        f"Pares etiquetados: {len(pares_train)} train / {len(pares_val)} validación"
    )

    if args.pairs_out:
        args.pairs_out.parent.mkdir(parents=True, exist_ok=True)
        with args.pairs_out.open("w", encoding="utf-8") as fh:
            for par in pares_train:
                fh.write(json.dumps(par, ensure_ascii=False) + "\n")
        print(f"Pares guardados en {args.pairs_out}")

    if args.dry_run:
        return 0

    train(
        pares_train,
        pares_val,
        base_model=args.base_model,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
