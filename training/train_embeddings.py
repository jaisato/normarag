#!/usr/bin/env python3
"""Fine-tuning de embeddings con sentence-transformers (MNRL) sobre el corpus.

Pipeline:

1. **Minado de pares** (sin GPU): por cada chunk se generan consultas
   sintéticas por plantilla ("¿Qué establece el Artículo N de la Ley X?") como
   positivos, y se mina un *hard negative* con un BM25 propio (puro Python,
   sin dependencias) sobre el resto del corpus.
2. **Entrenamiento** (GPU, grupo ``embed-gpu``): MultipleNegativesRankingLoss
   con tripletes (consulta, positivo, hard negative) sobre un modelo base
   sentence-transformers.

El fichero de entrada es un JSONL de chunks con campos ``parent_id``, ``texto``,
``articulo`` y ``titulo_norma`` (exportable desde Qdrant/Postgres).

Ejemplos::

    # Solo minar pares (sin GPU ni sentence-transformers):
    python training/train_embeddings.py --chunks-file data/chunks.jsonl \
        --pairs-out data/pairs.jsonl --dry-run

    # Entrenar (requiere pip install -e ".[embed-gpu]"):
    python training/train_embeddings.py --chunks-file data/chunks.jsonl \
        --base-model intfloat/multilingual-e5-base --output-dir models/e5-normativa

TODO(jairo): comparar before/after con scripts/eval_retrieval.py y publicar el
modelo en Hugging Face Hub (Jaisato) con model card y tabla de métricas.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_TOKEN_RE = re.compile(r"[a-záéíóúñü0-9]+")

QUERY_TEMPLATES = (
    "¿Qué establece el {articulo} de la norma {titulo}?",
    "{articulo} {titulo}",
    "Contenido del {articulo} de {titulo}",
)


@dataclass(slots=True)
class CorpusChunk:
    """Chunk mínimo para el minado de pares."""

    parent_id: str
    texto: str
    articulo: str
    titulo_norma: str


def tokenize(text: str) -> list[str]:
    """Tokenización simple en minúsculas (suficiente para BM25 de minado)."""
    return _TOKEN_RE.findall(text.lower())


class SimpleBM25:
    """BM25 Okapi mínimo en Python puro (para minar hard negatives)."""

    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._docs = documents
        self._doc_freqs = [Counter(doc) for doc in documents]
        self._avgdl = sum(len(d) for d in documents) / max(1, len(documents))
        df: Counter[str] = Counter()
        for doc in documents:
            df.update(set(doc))
        n = len(documents)
        self._idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    def score(self, query_tokens: list[str], index: int) -> float:
        freqs = self._doc_freqs[index]
        dl = len(self._docs[index])
        score = 0.0
        for term in query_tokens:
            if term not in freqs:
                continue
            idf = self._idf.get(term, 0.0)
            tf = freqs[term]
            denom = tf + self._k1 * (1 - self._b + self._b * dl / self._avgdl)
            score += idf * tf * (self._k1 + 1) / denom
        return score

    def top_indices(self, query_tokens: list[str], n: int) -> list[int]:
        scores = [(self.score(query_tokens, i), i) for i in range(len(self._docs))]
        scores.sort(reverse=True)
        return [i for _, i in scores[:n]]


def load_chunks(path: Path) -> list[CorpusChunk]:
    """Carga los chunks del corpus desde JSONL."""
    chunks: list[CorpusChunk] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        chunks.append(
            CorpusChunk(
                parent_id=str(raw.get("parent_id", "")),
                texto=str(raw.get("texto", "")),
                articulo=str(raw.get("articulo", "")),
                titulo_norma=str(raw.get("titulo_norma", "")),
            )
        )
    return [c for c in chunks if c.texto and c.parent_id]


def mine_pairs(
    chunks: list[CorpusChunk], *, queries_per_chunk: int = 2, seed: int = 42
) -> list[dict[str, str]]:
    """Genera tripletes (query sintética, positivo, hard negative BM25)."""
    rng = random.Random(seed)
    tokenized = [tokenize(c.texto) for c in chunks]
    bm25 = SimpleBM25(tokenized)

    triplets: list[dict[str, str]] = []
    for idx, chunk in enumerate(chunks):
        templates = rng.sample(QUERY_TEMPLATES, k=min(queries_per_chunk, len(QUERY_TEMPLATES)))
        for template in templates:
            query = template.format(
                articulo=chunk.articulo or "artículo", titulo=chunk.titulo_norma or "aplicable"
            )
            # Hard negative: el mejor BM25 que NO pertenece al mismo artículo.
            negative_text = ""
            for candidate in bm25.top_indices(tokenize(query), n=10):
                if chunks[candidate].parent_id != chunk.parent_id:
                    negative_text = chunks[candidate].texto
                    break
            if not negative_text and len(chunks) > 1:
                negative_text = chunks[(idx + 1) % len(chunks)].texto
            triplets.append(
                {"query": query, "positive": chunk.texto, "negative": negative_text}
            )
    return triplets


def train(
    triplets: list[dict[str, str]],
    *,
    base_model: str,
    output_dir: Path,
    epochs: int,
    batch_size: int,
) -> None:
    """Entrena con MultipleNegativesRankingLoss (import lazy de torch/ST)."""
    try:
        # Imports perezosos: solo con el grupo "embed-gpu" instalado.
        from sentence_transformers import InputExample, SentenceTransformer, losses
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise SystemExit(
            "sentence-transformers no instalado: pip install -e '.[embed-gpu]'"
        ) from exc

    model = SentenceTransformer(base_model)
    examples = [
        InputExample(texts=[t["query"], t["positive"], t["negative"]]) for t in triplets
    ]
    loader = DataLoader(examples, shuffle=True, batch_size=batch_size)
    loss = losses.MultipleNegativesRankingLoss(model)
    model.fit(
        train_objectives=[(loader, loss)],
        epochs=epochs,
        warmup_steps=int(0.05 * len(loader) * epochs),
        output_path=str(output_dir),
        show_progress_bar=True,
    )
    print(f"Modelo guardado en {output_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks-file", required=True, type=Path)
    parser.add_argument("--pairs-out", type=Path, help="Guardar los tripletes minados (JSONL)")
    parser.add_argument("--base-model", default="intfloat/multilingual-e5-base")
    parser.add_argument("--output-dir", type=Path, default=Path("models/e5-normativa"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--queries-per-chunk", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run", action="store_true", help="Solo minar pares, sin entrenar (no requiere GPU)"
    )
    args = parser.parse_args(argv)

    chunks = load_chunks(args.chunks_file)
    if not chunks:
        print("No hay chunks válidos en el fichero de entrada", file=sys.stderr)
        return 1
    triplets = mine_pairs(chunks, queries_per_chunk=args.queries_per_chunk, seed=args.seed)
    print(f"Minados {len(triplets)} tripletes de {len(chunks)} chunks")

    if args.pairs_out:
        args.pairs_out.parent.mkdir(parents=True, exist_ok=True)
        with args.pairs_out.open("w", encoding="utf-8") as fh:
            for triplet in triplets:
                fh.write(json.dumps(triplet, ensure_ascii=False) + "\n")
        print(f"Tripletes guardados en {args.pairs_out}")

    if args.dry_run:
        return 0

    train(
        triplets,
        base_model=args.base_model,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
