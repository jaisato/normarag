#!/usr/bin/env python3
"""Stub documentado: fine-tuning del reranker cross-encoder.

TODO(jairo): implementar el entrenamiento del reranker con los mismos tripletes
minados por ``train_embeddings.py``. Plan:

1. Reutilizar ``mine_pairs`` (query sintética, positivo, hard negative BM25) y
   convertir a pares etiquetados: (query, positivo, 1.0) / (query, negativo, 0.0).
2. Entrenar un ``sentence_transformers.CrossEncoder`` partiendo de
   ``BAAI/bge-reranker-v2-m3`` (o un base menor tipo ``mmarco-mMiniLMv2`` si la
   VRAM aprieta), con ``CrossEntropy``/``BCE`` y evaluación con
   ``CERerankingEvaluator`` sobre un split held-out del golden set.
3. Medir before/after con ``scripts/eval_retrieval.py`` (nDCG@10 con y sin
   reranker ajustado) y añadir la fila a la tabla de ablations del README.
4. Publicar en Hugging Face Hub (Jaisato) con model card y métricas.

Presupuesto: el cross-encoder (~568M params) entrena en la GPU de 8 GB con
batch pequeño + gradient accumulation; alternativamente, congelar capas bajas.
"""

from __future__ import annotations

import sys

if __name__ == "__main__":
    sys.exit(
        "train_reranker.py es un stub documentado. TODO(jairo): ver docstring "
        "para el plan de implementación."
    )
