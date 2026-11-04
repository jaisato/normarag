"""CLI de ingesta y de mantenimiento del índice.

Ejemplos::

    python -m normarag.ingestion.run --date 2026-07-31 --source boe
    python -m normarag.ingestion.run --source arxiv --query "cat:cs.CL AND all:RAG"
    python -m normarag.ingestion.run --date 2026-07-31 --source boe --enqueue
    python -m normarag.ingestion.run --source local --path data/inbox
    python -m normarag.ingestion.run --renumber-order            # en seco
    python -m normarag.ingestion.run --renumber-order --apply --doc-id BOE-A-2015-10565
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from normarag.config import Settings


def build_arg_parser() -> argparse.ArgumentParser:
    """Define los argumentos del CLI de ingesta."""
    parser = argparse.ArgumentParser(
        prog="python -m normarag.ingestion.run",
        description=(
            "Ingesta de fuentes (BOE / arXiv / ficheros locales) hacia Qdrant + Postgres, "
            "y mantenimiento del indice (--renumber-order)"
        ),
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
            "ningun sumario reciente, como BOE-A-1978-31229 (Constitucion). "
            "Con --renumber-order, limita la renumeracion a esos documentos"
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
    parser.add_argument(
        "--renumber-order",
        action="store_true",
        help=(
            "Mantenimiento, en vez de ingerir: renumera el 'orden' de los fragmentos ya "
            "indexados a 0..n-1 por documento, en sitio (sin reingerir ni volver a "
            "embeber) y sin cambiar su orden relativo; con --doc-id, solo esos "
            "documentos. Con --apply crea ademas el indice de payload de 'orden' si la "
            "coleccion no lo tiene (una creada antes de que existiera). Sin --apply es "
            "una pasada en seco que solo informa, tambien de si falta ese indice "
            "(orden_index)"
        ),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Con --renumber-order: escribe los cambios (sin el, no toca la coleccion)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def _opciones_de_ingesta(args: argparse.Namespace) -> list[str]:
    """Las opciones de ingesta presentes, que no se combinan con ``--renumber-order``."""
    presentes = {
        "--source": args.source != "boe",
        "--date": args.date is not None,
        "--query": args.query is not None,
        "--path": bool(args.paths),
        "--sections": args.sections is not None,
        "--max-docs": args.max_docs is not None,
        "--consolidated": args.consolidated,
        "--force": args.force,
        "--skip-index": args.skip_index,
        "--enqueue": args.enqueue,
    }
    return [opcion for opcion, presente in presentes.items() if presente]


def _renumerar_orden(settings: Settings, doc_ids: list[str] | None, *, apply: bool) -> int:
    """``--renumber-order``: informe JSON por la salida estándar y código de salida.

    0 si todo va bien (también en seco, y aunque falte el índice de ``orden``:
    el informe lo dice en ``orden_index``); 1 si algún ``--doc-id`` no está en
    la colección; 2 si la colección no existe.
    """
    from normarag.indexing.collection import get_client
    from normarag.indexing.maintenance import renumber_order

    client = get_client(settings)
    if not client.collection_exists(settings.qdrant_collection):
        print(
            f"error: no existe la coleccion '{settings.qdrant_collection}' "
            "(NORMARAG_QDRANT_COLLECTION)",
            file=sys.stderr,
        )
        return 2
    report = renumber_order(client, settings.qdrant_collection, doc_ids=doc_ids, apply=apply)
    print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    return 1 if report.missing_ids else 0


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada del CLI. Devuelve el código de salida del proceso."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.renumber_order:
        ajenas = _opciones_de_ingesta(args)
        if ajenas:
            parser.error(f"--renumber-order no se combina con {', '.join(ajenas)}")
    elif args.apply:
        parser.error("--apply solo vale con --renumber-order")
    elif args.source == "local" and not args.paths:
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
    settings = get_settings()
    configure_privacy(settings)

    if args.renumber_order:
        return _renumerar_orden(settings, args.doc_ids, apply=args.apply)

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
