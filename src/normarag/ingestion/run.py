"""CLI de ingesta.

Ejemplos::

    python -m normarag.ingestion.run --date 2026-07-31 --source boe
    python -m normarag.ingestion.run --source arxiv --query "cat:cs.CL AND all:RAG"
    python -m normarag.ingestion.run --date 2026-07-31 --source boe --enqueue
    python -m normarag.ingestion.run --source local --path data/inbox
"""

from __future__ import annotations

import argparse
import json
import logging
import sys


def build_arg_parser() -> argparse.ArgumentParser:
    """Define los argumentos del CLI de ingesta."""
    parser = argparse.ArgumentParser(
        prog="python -m normarag.ingestion.run",
        description="Ingesta de fuentes (BOE / arXiv / ficheros locales) hacia Qdrant + Postgres",
    )
    parser.add_argument("--source", choices=["boe", "arxiv", "local"], default="boe")
    parser.add_argument("--date", help="Fecha del sumario BOE (AAAA-MM-DD); por defecto, hoy")
    parser.add_argument("--query", help="Consulta arXiv (sintaxis search_query)")
    parser.add_argument(
        "--path",
        action="append",
        dest="paths",
        metavar="RUTA",
        help=(
            "Con --source local: fichero PDF/imagen o directorio a ingerir (repetible). "
            "Las paginas sin capa de texto pasan por el OCR si NORMARAG_OCR_ENABLED=true"
        ),
    )
    parser.add_argument(
        "--sections",
        nargs="*",
        help="Códigos de sección BOE (p. ej. 1 2A); por defecto, settings.boe_sections",
    )
    parser.add_argument("--max-docs", type=int, help="Tope de documentos a procesar")
    parser.add_argument(
        "--doc-id",
        action="append",
        dest="doc_ids",
        metavar="BOE-A-AAAA-NNNNN",
        help=(
            "Ingiere un documento por identificador, ignorando la fecha "
            "(repetible). Es la via para normas de referencia que no estan en "
            "ningun sumario reciente, como BOE-A-1978-31229 (Constitucion)"
        ),
    )
    parser.add_argument(
        "--consolidated",
        action="store_true",
        help=(
            "Con --doc-id: usa la API de legislacion consolidada (texto vigente "
            "con las reformas incorporadas) en vez del diario original"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Reprocesa aunque el registro diga que el documento ya esta hecho. "
            "Necesario para repoblar el indice tras un cambio de esquema del "
            "payload o de modelo de embeddings"
        ),
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Registrar y procesar sin generar embeddings ni tocar Qdrant",
    )
    parser.add_argument(
        "--enqueue",
        action="store_true",
        help="Encolar el trabajo en RQ (requiere Redis y un worker activo)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada del CLI. Devuelve el código de salida del proceso."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.source == "local" and not args.paths:
        parser.error("--source local requiere al menos un --path")
    from normarag.config import get_settings
    from normarag.observability import configure_logging, configure_privacy

    # Los logs, a stderr; la salida estándar es para el informe del comando.
    # También instala el excepthook saneado: una excepción que aborte la
    # ingesta no sale con su mensaje (la ruta de un OSError, p. ej.).
    configure_logging(logging.DEBUG if args.verbose else logging.INFO)
    # Qué pueden llevar los logs (NORMARAG_TELEMETRY_CAPTURE_CONTENT). El
    # informe que se imprime al final es la salida del comando, no un log: sí
    # lleva los ids completos.
    configure_privacy(get_settings())

    if args.enqueue:
        from normarag.ingestion.worker import enqueue_ingest

        job_id = enqueue_ingest(
            args.source,
            date_iso=args.date,
            query=args.query,
            sections=args.sections,
            max_docs=args.max_docs,
            skip_index=args.skip_index,
            paths=args.paths,
        )
        print(json.dumps({"enqueued": True, "job_id": job_id}))
        return 0

    from normarag.ingestion.local import LocalPathError
    from normarag.ingestion.pipeline import run_ingest_sync
    from normarag.processing.ocr import OcrUnavailableError

    try:
        report = run_ingest_sync(
            args.source,
            date_iso=args.date,
            query=args.query,
            sections=args.sections,
            max_docs=args.max_docs,
            skip_index=args.skip_index,
            doc_ids=args.doc_ids,
            force=args.force,
            consolidated=args.consolidated,
            paths=args.paths,
        )
    except OcrUnavailableError as exc:
        # Falta el grupo "ocr" o el binario: es un problema de instalación, no
        # de los documentos. Un mensaje de una línea, sin traza, y código 2
        # (uso incorrecto), distinto del 1 que señala documentos con error.
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except LocalPathError as exc:
        # Un --path que no existe, con un formato no admitido o que choca con
        # otro: la respuesta al operador sobre lo que escribió, en una línea.
        # Cualquier otra excepción que aborte la ingesta llega al excepthook de
        # configure_logging, que la registra saneada.
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not report.get("errors") else 1


if __name__ == "__main__":
    sys.exit(main())
