#!/usr/bin/env python3
"""Exporta los chunks del índice a JSONL para el fine-tuning (training/).

El minado de pares (``train_embeddings.py``/``train_reranker.py``) consume un
JSONL con ``parent_id``, ``texto``, ``articulo`` y ``titulo_norma``. Esa es
exactamente la información del payload de Qdrant: este script la vuelca.

Ejemplos::

    python scripts/export_chunks.py --out data/chunks.jsonl
    python scripts/export_chunks.py --out data/chunks.jsonl --max-chunks 2000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--max-chunks",
        type=int,
        help="Tope de chunks a exportar (el minado BM25 en Python puro escala "
        "mal por encima de unos pocos miles)",
    )
    args = parser.parse_args(argv)

    from normarag.config import Settings
    from normarag.indexing.collection import get_client

    settings = Settings()
    client = get_client(settings)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    offset = None
    with args.out.open("w", encoding="utf-8") as fh:
        while True:
            puntos, offset = client.scroll(
                collection_name=settings.qdrant_collection,
                limit=500,
                offset=offset,
                with_payload=["parent_id", "texto", "articulo", "titulo_norma"],
            )
            for punto in puntos:
                payload = punto.payload or {}
                fh.write(
                    json.dumps(
                        {
                            "parent_id": payload.get("parent_id", ""),
                            "texto": payload.get("texto", ""),
                            "articulo": payload.get("articulo", ""),
                            "titulo_norma": payload.get("titulo_norma", ""),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                total += 1
                if args.max_chunks and total >= args.max_chunks:
                    print(f"{total} chunks exportados a {args.out} (tope alcanzado)")
                    return 0
            if offset is None:
                break
    print(f"{total} chunks exportados a {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
