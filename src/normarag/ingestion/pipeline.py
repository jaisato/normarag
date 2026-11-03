"""Orquestación de la ingesta: descarga -> registro -> procesado -> indexado.

Flujo BOE (idempotente): sumario del día -> por cada documento nuevo o
modificado: descargar XML, guardar crudo, parsear, chunking estructural,
enriquecimiento contextual, dedup y upsert en Qdrant. El estado vive en el
registro (Postgres/SQLite) para que relanzar no duplique trabajo.

Los ficheros locales (``--source local``: PDF e imágenes, con OCR opcional
para los escaneados) recorren el mismo camino desde el crudo en adelante.

Ningún bucle por documento captura ``JobTimeoutException``: es la forma en que
RQ corta un job que agota su ``job_timeout``, y tragársela como el fallo de un
documento dejaba el job corriendo sin límite (el corte solo llega una vez).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import logging
from collections.abc import AsyncIterator, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from rq.timeouts import JobTimeoutException

from normarag import privacy
from normarag.config import Settings
from normarag.ingestion.arxiv import ArxivClient
from normarag.ingestion.boe import BoeClient, BoeSummaryItem, iter_summary_items
from normarag.ingestion.local import SOURCE as LOCAL_SOURCE
from normarag.ingestion.local import FileTooLargeError, discover_local_files, read_local_file
from normarag.ingestion.registry import (
    STATUS_NO_CONTENT,
    STATUS_PROCESSED,
    STATUS_REJECTED,
    IngestionRegistry,
)
from normarag.ingestion.storage import build_raw_store
from normarag.processing.chunker import Chunk, chunk_document
from normarag.processing.contextual import (
    build_context_header,
    enrich_chunks,
    header_reserve_for,
)
from normarag.processing.dedup import content_hash, deduplicate_chunks
from normarag.processing.ocr import (
    PDF_SUFFIXES,
    InvalidDocumentError,
    build_ocr_engine,
    extract_document_text,
    require_image_support,
    require_pdf_support,
)
from normarag.processing.parser import parse_boe_document
from normarag.processing.plaintext import parse_plain_text

logger = logging.getLogger("normarag.ingestion.pipeline")

#: Estados con los que un fichero local no se reprocesa mientras su huella
#: (contenido + configuración de extracción) no cambie: repetir el OCR daría lo
#: mismo. ``error`` (fallo ajeno al fichero: Qdrant, embeddings, almacén...),
#: ``pending`` (pasada interrumpida) y ``parsed`` (``--skip-index``) sí se
#: reintentan.
LOCAL_TERMINAL_STATUSES = (STATUS_PROCESSED, STATUS_NO_CONTENT, STATUS_REJECTED)


def report_for_log(report: Mapping[str, object]) -> dict[str, object]:
    """Un informe (:meth:`IngestReport.as_dict`) tal como puede salir del proceso.

    Los ids de documentos locales llevan el nombre del fichero: salen como su
    seudónimo (``local:<hex>``, :func:`normarag.privacy.safe_id`), que localiza
    el documento en el registro. Es lo que va a los logs y lo que el job de RQ
    devuelve (RQ lo escribe en su log y lo guarda en Redis).
    """
    safe = dict(report)
    for key in ("error_ids", "empty_ids"):
        ids = safe.get(key)
        if isinstance(ids, list | tuple):
            safe[key] = [privacy.safe_id(str(i)) for i in ids]
    return safe


@dataclass(slots=True)
class IngestReport:
    """Resumen de una ejecución de ingesta."""

    source: str
    processed: int = 0
    skipped: int = 0
    errors: int = 0
    total_chunks: int = 0
    #: Documentos parseados que no produjeron ningún chunk. Antes se contaban
    #: como procesados con éxito y desaparecían del índice sin dejar rastro.
    empty: int = 0
    error_ids: list[str] = field(default_factory=list)
    empty_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        """Serializa el informe para el CLI y el resultado del job."""
        return {
            "source": self.source,
            "processed": self.processed,
            "skipped": self.skipped,
            "errors": self.errors,
            "empty": self.empty,
            "total_chunks": self.total_chunks,
            "error_ids": list(self.error_ids),
            "empty_ids": list(self.empty_ids),
        }

    def for_log(self) -> dict[str, object]:
        """El informe tal como puede salir en un log: los ids locales, sin nombre."""
        return report_for_log(self.as_dict())


def _build_indexer(settings: Settings):
    """Construye el indexador Qdrant (import interno para arranque ligero)."""
    from normarag.indexing.upsert import QdrantIndexer

    return QdrantIndexer(settings)


async def _download_in_batches(
    client: BoeClient, items: list[BoeSummaryItem], concurrency: int
) -> AsyncIterator[tuple[BoeSummaryItem, bytes | BaseException]]:
    """Descarga los XML en lotes concurrentes y los entrega en orden.

    Un sumario del BOE tiene decenas o cientos de documentos y se descargaban de
    uno en uno: la ingesta pasaba la mayor parte del tiempo esperando a la red.

    La concurrencia está acotada (por respeto al servicio del BOE y para no
    disparar la memoria: solo un lote vive en memoria a la vez) y el procesado
    posterior sigue siendo secuencial, porque el indexador y el modelo de
    embeddings no son seguros entre hilos.

    Los fallos se devuelven como excepción junto a su ítem en lugar de abortar el
    lote: cada documento se contabiliza por separado en el informe.
    """
    size = max(1, concurrency)
    for start in range(0, len(items), size):
        batch = items[start : start + size]
        results = await asyncio.gather(
            *(client.fetch_document_xml(item.identificador) for item in batch),
            return_exceptions=True,
        )
        for item, result in zip(batch, results, strict=True):
            yield item, result


async def ingest_boe_date(
    date: dt.date,
    settings: Settings,
    *,
    sections: Iterable[str] | None = None,
    max_docs: int | None = None,
    skip_index: bool = False,
    force: bool = False,
) -> IngestReport:
    """Ingesta el BOE de un día concreto.

    Args:
        date: fecha del sumario (AAAA-MM-DD).
        settings: configuración de la aplicación.
        sections: códigos de sección a incluir (por defecto, settings.boe_sections).
        max_docs: tope de documentos (útil en pruebas manuales).
        skip_index: si es True, registra y procesa pero no genera embeddings.
        force: reprocesa aunque el registro diga que el documento ya está hecho.
            Es lo que permite repoblar el índice tras un cambio de esquema del
            payload o de modelo de embeddings: sin esto, el registro considera
            el trabajo terminado y no hay forma de rehacerlo.
    """
    report = IngestReport(source="boe")
    registry = IngestionRegistry(settings.postgres_dsn)
    raw_store = build_raw_store(settings)
    indexer = None if skip_index else _build_indexer(settings)

    client = BoeClient(settings)
    try:
        summary = await client.fetch_summary(date)
        if summary is None:
            logger.info("Sin sumario BOE para %s; nada que ingerir", date.isoformat())
            return report

        items = list(iter_summary_items(summary, sections or settings.boe_sections))
        if max_docs is not None:
            items = items[:max_docs]
        logger.info("Sumario BOE %s: %d documentos candidatos", date.isoformat(), len(items))

        async for item, xml_bytes in _download_in_batches(
            client, items, settings.boe_download_concurrency
        ):
            try:
                if isinstance(xml_bytes, BaseException):
                    raise xml_bytes
                sha = content_hash(xml_bytes.decode("utf-8", errors="replace"))
                if not force and not registry.should_process(item.identificador, sha):
                    report.skipped += 1
                    continue
                registry.register_pending(
                    item.identificador,
                    source="boe",
                    sha256=sha,
                    title=item.titulo,
                    published_at=date.isoformat(),
                )
                raw_store.save("boe", item.identificador, xml_bytes)

                doc = parse_boe_document(xml_bytes)
                # La cabecera contextual se antepone después, así que hay que
                # reservarle sitio ahora: si no, el texto indexado desborda la
                # ventana del modelo de embeddings y se trunca en silencio.
                chunks = chunk_document(
                    doc,
                    min_chars=settings.chunk_min_chars,
                    max_chars=settings.chunk_max_chars,
                    header_reserve=header_reserve_for(doc),
                )
                chunks = enrich_chunks(chunks, doc)
                chunks, dropped = deduplicate_chunks(chunks)
                if dropped:
                    logger.debug("%s: %d chunks duplicados descartados", doc.doc_id, dropped)

                if not chunks:
                    # Sin chunks no hay nada en el índice: no puede contar como
                    # procesado, o el documento no se reintentaría jamás.
                    logger.warning(
                        "%s: el parser no extrajo ningún fragmento indexable",
                        item.identificador,
                    )
                    registry.mark_no_content(
                        item.identificador, "parseado sin fragmentos indexables"
                    )
                    report.empty += 1
                    report.empty_ids.append(item.identificador)
                    continue

                if indexer is not None:
                    indexer.index_chunks(
                        chunks,
                        fuente="boe",
                        tipo_norma="legislacion",
                        rango=doc.rango,
                        titulo_norma=doc.titulo,
                        fecha_publicacion=doc.fecha_publicacion,
                        url_oficial=doc.url_oficial,
                        doc_sha256=sha,
                    )
                    # Barre los puntos de la norma que no ha escrito este upsert:
                    # versiones anteriores y troceados anteriores del mismo texto.
                    indexer.purge_stale_points(doc.doc_id, sha)
                    registry.mark_processed(item.identificador)
                else:
                    registry.mark_parsed(item.identificador)
                report.processed += 1
                report.total_chunks += len(chunks)
            except JobTimeoutException:
                raise
            except Exception as exc:  # noqa: BLE001 - un doc no debe tumbar el lote
                # El id y el título del BOE son públicos; el mensaje de la
                # excepción (SQLAlchemy, Qdrant...) no lo escribe normarag.
                privacy.log_exception(logger, f"Error procesando {item.identificador}", exc)
                registry.mark_error(item.identificador, str(exc))
                report.errors += 1
                report.error_ids.append(item.identificador)
    finally:
        await client.aclose()

    logger.info("Ingesta BOE %s terminada: %s", date.isoformat(), report.for_log())
    return report


async def ingest_boe_documents(
    doc_ids: Iterable[str],
    settings: Settings,
    *,
    skip_index: bool = False,
    force: bool = False,
    consolidated: bool = False,
) -> IngestReport:
    """Ingesta documentos del BOE por su identificador, sin pasar por el sumario.

    El sumario diario solo lista lo publicado ese día, así que por esa vía no hay
    forma de traer una norma de referencia antigua: la Constitución de 1978, la
    Ley 39/2015... que son justo las que un corpus jurídico necesita y las que
    aparecen en el golden set. El endpoint de XML funciona por identificador, sin
    depender de la fecha.

    Con ``consolidated=True`` se usa la API de **legislación consolidada**: el
    texto vigente con las reformas incorporadas, que es la fuente correcta para
    responder Derecho actual. El diario contiene la norma tal como se publicó, y
    la Ley 39/2015, por ejemplo, tiene 13 artículos cuya versión vigente no es
    la de 2015.

    Reutiliza el mismo camino que la ingesta diaria (registro, crudos, parseo,
    chunking, sellado y barrido de huérfanos) para que un documento traído así
    quede exactamente igual que uno del sumario.
    """
    report = IngestReport(source="boe")
    registry = IngestionRegistry(settings.postgres_dsn)
    raw_store = build_raw_store(settings)
    indexer = None if skip_index else _build_indexer(settings)

    identificadores = [d.strip() for d in doc_ids if d.strip()]
    logger.info("Ingesta directa de %d documentos del BOE", len(identificadores))

    client = BoeClient(settings)
    try:
        for doc_id in identificadores:
            try:
                if consolidated:
                    xml_bytes = await client.fetch_consolidated_xml(doc_id)
                else:
                    xml_bytes = await client.fetch_document_xml(doc_id)
                sha = content_hash(xml_bytes.decode("utf-8", errors="replace"))
                if not force and not registry.should_process(doc_id, sha):
                    report.skipped += 1
                    continue
                if consolidated:
                    from normarag.processing.consolidated import parse_consolidated_document

                    doc = parse_consolidated_document(xml_bytes)
                else:
                    doc = parse_boe_document(xml_bytes)
                registry.register_pending(
                    doc_id,
                    source="boe",
                    sha256=sha,
                    title=doc.titulo,
                    published_at=doc.fecha_publicacion,
                )
                raw_store.save(
                    "boe", doc_id, xml_bytes,
                    suffix=".consolidado.xml" if consolidated else ".xml",
                )

                chunks = chunk_document(
                    doc,
                    min_chars=settings.chunk_min_chars,
                    max_chars=settings.chunk_max_chars,
                    header_reserve=header_reserve_for(doc),
                )
                chunks = enrich_chunks(chunks, doc)
                chunks, _ = deduplicate_chunks(chunks)

                if not chunks:
                    logger.warning("%s: el parser no extrajo ningún fragmento", doc_id)
                    registry.mark_no_content(doc_id, "parseado sin fragmentos indexables")
                    report.empty += 1
                    report.empty_ids.append(doc_id)
                    continue

                if indexer is not None:
                    indexer.index_chunks(
                        chunks,
                        fuente="boe",
                        tipo_norma="legislacion",
                        rango=doc.rango,
                        titulo_norma=doc.titulo,
                        fecha_publicacion=doc.fecha_publicacion,
                        url_oficial=doc.url_oficial,
                        doc_sha256=sha,
                        fecha_consolidacion=doc.fecha_consolidacion,
                    )
                    indexer.purge_stale_points(doc.doc_id, sha)
                    registry.mark_processed(doc_id)
                else:
                    registry.mark_parsed(doc_id)
                logger.info("%s: %d fragmentos indexados", doc_id, len(chunks))
                report.processed += 1
                report.total_chunks += len(chunks)
            except JobTimeoutException:
                raise
            except Exception as exc:  # noqa: BLE001 - un doc no debe tumbar el lote
                privacy.log_exception(logger, f"Error procesando {doc_id}", exc)
                registry.mark_error(doc_id, str(exc))
                report.errors += 1
                report.error_ids.append(doc_id)
    finally:
        await client.aclose()

    logger.info("Ingesta directa terminada: %s", report.for_log())
    return report


async def ingest_arxiv_query(
    query: str,
    settings: Settings,
    *,
    max_docs: int = 25,
    skip_index: bool = False,
    force: bool = False,
) -> IngestReport:
    """Ingesta resultados de una búsqueda en arXiv (título + abstract)."""
    from normarag.processing.chunker import split_text

    report = IngestReport(source="arxiv")
    registry = IngestionRegistry(settings.postgres_dsn)
    raw_store = build_raw_store(settings)
    indexer = None if skip_index else _build_indexer(settings)

    client = ArxivClient(settings)
    try:
        entries = await client.search(query, max_results=max_docs)
        for entry in entries:
            doc_key = f"arxiv:{entry.entry_id}"
            try:
                body = f"{entry.title}\n{entry.summary}"
                sha = content_hash(body)
                if not force and not registry.should_process(doc_key, sha):
                    report.skipped += 1
                    continue
                registry.register_pending(
                    doc_key,
                    source="arxiv",
                    sha256=sha,
                    title=entry.title,
                    published_at=entry.published,
                )
                raw_store.save("arxiv", entry.entry_id, body.encode("utf-8"), suffix=".txt")

                header = build_context_header(
                    rango="Artículo científico",
                    titulo=entry.title,
                    doc_id=doc_key,
                    fecha_publicacion=entry.published,
                )
                parent_id = f"{doc_key}#abstract"
                # Mismo criterio que en el BOE: `text` limpio para el payload y el
                # prompt; la cabecera solo en el texto que se vectoriza, con su
                # espacio reservado en el corte.
                body_max = max(1, settings.chunk_max_chars - len(header) - 2)
                chunks = [
                    Chunk(
                        chunk_id=f"{parent_id}#c{idx}",
                        doc_id=doc_key,
                        parent_id=parent_id,
                        article_label="Abstract",
                        article_heading=entry.title,
                        heading_path=(),
                        text=piece,
                        order=idx,
                        indexed_text=f"{header}\n\n{piece}",
                    )
                    for idx, piece in enumerate(
                        split_text(body, settings.chunk_min_chars, body_max)
                    )
                ]
                chunks, _ = deduplicate_chunks(chunks)
                if not chunks:
                    registry.mark_no_content(doc_key, "entrada arXiv sin texto indexable")
                    report.empty += 1
                    report.empty_ids.append(doc_key)
                    continue
                if indexer is not None:
                    indexer.index_chunks(
                        chunks,
                        fuente="arxiv",
                        tipo_norma="articulo_cientifico",
                        rango="preprint",
                        titulo_norma=entry.title,
                        fecha_publicacion=entry.published,
                        url_oficial=entry.url_abs,
                        doc_sha256=sha,
                    )
                    indexer.purge_stale_points(doc_key, sha)
                    registry.mark_processed(doc_key)
                else:
                    registry.mark_parsed(doc_key)
                report.processed += 1
                report.total_chunks += len(chunks)
            except JobTimeoutException:
                raise
            except Exception as exc:  # noqa: BLE001 - un doc no debe tumbar el lote
                # La consulta de arXiv la escribe quien lanza la ingesta.
                privacy.log_exception(
                    logger, f"Error procesando {doc_key}", exc, secrets=[query]
                )
                registry.mark_error(doc_key, str(exc))
                report.errors += 1
                report.error_ids.append(doc_key)
    finally:
        await client.aclose()

    # La consulta de arXiv la escribe quien lanza la ingesta: sale como huella.
    logger.info(
        "Ingesta arXiv %s terminada: %s", privacy.describe_text(query), report.for_log()
    )
    return report


def extraction_settings(settings: Settings) -> dict[str, object]:
    """La parte de la configuración que cambia el texto extraído de un fichero local.

    Con el OCR apagado, idiomas y resolución no influyen (no se rasteriza nada),
    así que no entran: cambiarlos no debe reprocesar todo el buzón.
    """
    if not settings.ocr_enabled:
        return {"ocr": False}
    return {
        "ocr": True,
        "motor": settings.ocr_engine,
        "idiomas": settings.ocr_languages,
        "ppp": settings.ocr_dpi,
        "min_letras_por_pagina": settings.ocr_min_chars_per_page,
    }


def local_fingerprint(content_marker: str, settings: Settings) -> str:
    """Huella de una versión de un fichero local: su contenido + cómo se extrae.

    Es lo que guarda el registro (``should_process``) y el sello de sus puntos
    en Qdrant. Al activar el OCR (o cambiar idiomas o resolución) cambia la
    huella, así que el documento se reprocesa —un PDF mixto, ya ``processed``
    con solo sus páginas de texto, recupera las escaneadas— y el barrido
    retira los fragmentos de la extracción anterior.
    """
    payload = json.dumps(
        {"contenido": content_marker, "extraccion": extraction_settings(settings)},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _ocr_warning(failed_pages: list[int]) -> str:
    if not failed_pages:
        return ""
    return "OCR sin terminar (tiempo agotado) en la(s) página(s) " + ", ".join(
        str(number) for number in failed_pages
    )


def ingest_local_files(
    paths: Iterable[str | Path],
    settings: Settings,
    *,
    skip_index: bool = False,
    force: bool = False,
    recursive: bool = True,
) -> IngestReport:
    """Ingesta PDF e imágenes locales (ficheros sueltos o directorios).

    Cada página aporta su capa de texto; las que no la tienen (escaneos) pasan
    por el OCR si ``NORMARAG_OCR_ENABLED`` está activo, y quedan vacías si no.
    El texto resultante se estructura por artículos cuando los hay (mismos
    patrones que el XML del BOE) o por páginas, y de ahí en adelante el camino
    es el de cualquier otra fuente: registro, crudo, chunking, cabecera
    contextual, dedup, upsert y barrido de versiones anteriores.

    Estados en el registro: ``processed`` (indexado, con un aviso si alguna
    página agotó su tiempo de OCR), ``sin_contenido`` (nada que indexar con la
    configuración actual), ``rechazado`` (ilegible o fuera de los límites de
    tamaño o páginas) y ``error`` (fallo ajeno al fichero). Los tres primeros
    no se repiten mientras no cambie la huella (:func:`local_fingerprint`);
    ``--force`` los rehace igualmente. Cuando un documento pasa a no aportar
    fragmentos, sus puntos anteriores se retiran del índice.

    Es síncrona a propósito: no hay red, y el OCR es CPU puro.

    Raises:
        OcrUnavailableError: si falta el grupo ``ocr`` (y hay PDF que leer o
            OCR que hacer) o el OCR está activo sin binario o sin su idioma. Se
            comprueba **antes** del bucle: un fallo por documento habría dejado
            el registro lleno de errores idénticos.
    """
    report = IngestReport(source=LOCAL_SOURCE)
    files = discover_local_files(paths, recursive=recursive)
    logger.info("Ingesta local: %d fichero(s) admitido(s)", len(files))
    if not files:
        return report

    if any(f.suffix in PDF_SUFFIXES for f in files):
        require_pdf_support()
    engine = build_ocr_engine(settings)
    if engine is not None:
        require_image_support()

    registry = IngestionRegistry(settings.postgres_dsn)
    raw_store = build_raw_store(settings)
    indexer = None if skip_index else _build_indexer(settings)
    max_bytes = settings.local_max_file_mb * 1024 * 1024

    def retire_previous_version(doc_id: str, sha: str) -> None:
        # Un documento que ya no aporta fragmentos no puede seguir respondiendo
        # con los de su versión anterior: sin upsert previo, el barrido retira
        # todos sus puntos (también los que lleven la huella actual, de una
        # pasada anterior con la misma configuración de extracción).
        if indexer is not None:
            indexer.purge_stale_points(doc_id, sha)

    for local_file in files:
        doc_id = local_file.doc_id
        try:
            too_large: FileTooLargeError | None = None
            try:
                content = read_local_file(local_file.path, max_bytes=max_bytes)
                marker = hashlib.sha256(content).hexdigest()
            except FileTooLargeError as exc:
                # Sin leerlo: la huella sale del tamaño, que basta para no volver
                # sobre él mientras no cambie.
                content, marker, too_large = b"", f"tamaño:{exc.size}", exc
            sha = local_fingerprint(marker, settings)
            if not force and not registry.should_process(
                doc_id, sha, terminal_statuses=LOCAL_TERMINAL_STATUSES
            ):
                report.skipped += 1
                continue
            registry.register_pending(
                doc_id, source=LOCAL_SOURCE, sha256=sha, title=local_file.name
            )

            rejection: str | None = None
            if too_large is not None:
                rejection = str(too_large)
            else:
                raw_store.save(LOCAL_SOURCE, local_file.raw_id, content, suffix=local_file.suffix)
                try:
                    extracted = extract_document_text(
                        content,
                        suffix=local_file.suffix,
                        engine=engine,
                        dpi=settings.ocr_dpi,
                        min_chars_per_page=settings.ocr_min_chars_per_page,
                        max_pages=settings.local_max_pages,
                    )
                except InvalidDocumentError as exc:
                    rejection = str(exc) or type(exc).__name__
            if rejection is not None:
                logger.warning("%s rechazado: %s", local_file.log_label, rejection)
                retire_previous_version(doc_id, sha)
                registry.mark_rejected(doc_id, rejection)
                report.errors += 1
                report.error_ids.append(doc_id)
                continue

            aviso = _ocr_warning(extracted.failed_pages)
            if aviso:
                logger.warning("%s: %s", local_file.log_label, aviso)
            if not extracted.text.strip():
                if engine is None:
                    reason = "sin capa de texto y OCR desactivado (NORMARAG_OCR_ENABLED=false)"
                else:
                    reason = "; ".join(filter(None, ["sin texto reconocible", aviso]))
                logger.warning("%s: %s", local_file.log_label, reason)
                retire_previous_version(doc_id, sha)
                registry.mark_no_content(doc_id, reason)
                report.empty += 1
                report.empty_ids.append(doc_id)
                continue

            doc = parse_plain_text(extracted.page_texts, doc_id=doc_id, titulo=local_file.title)
            chunks = chunk_document(
                doc,
                min_chars=settings.chunk_min_chars,
                max_chars=settings.chunk_max_chars,
                header_reserve=header_reserve_for(doc),
            )
            chunks = enrich_chunks(chunks, doc)
            chunks, _ = deduplicate_chunks(chunks)
            if not chunks:
                retire_previous_version(doc_id, sha)
                registry.mark_no_content(doc_id, "texto sin fragmentos indexables")
                report.empty += 1
                report.empty_ids.append(doc_id)
                continue

            if indexer is not None:
                indexer.index_chunks(
                    chunks,
                    fuente=LOCAL_SOURCE,
                    tipo_norma="documento",
                    rango=doc.rango,
                    titulo_norma=doc.titulo,
                    fecha_publicacion=doc.fecha_publicacion,
                    url_oficial=doc.url_oficial,
                    doc_sha256=sha,
                )
                indexer.purge_stale_points(doc.doc_id, sha)
                registry.mark_processed(doc_id, aviso)
            else:
                registry.mark_parsed(doc_id, aviso)
            logger.info(
                "%s: %d página(s), %d por OCR, %d artículo(s), %d fragmentos",
                local_file.log_label,
                len(extracted.pages),
                extracted.ocr_pages,
                len(doc.articles),
                len(chunks),
            )
            report.processed += 1
            report.total_chunks += len(chunks)
        except JobTimeoutException:
            # El job agotó su tiempo: el documento queda ``pending`` y el
            # reintento de RQ lo retoma (los ya terminados se saltan).
            raise
        except Exception as exc:  # noqa: BLE001 - un fichero no debe tumbar el lote
            # La traza se conserva (sin ella no hay forma de depurar un fallo del
            # chunker o de Qdrant), pero saneada: un OSError lleva la ruta del
            # fichero en el mensaje y un error de SQLAlchemy, sus parámetros. El
            # detalle completo queda en el registro, que no es telemetría.
            privacy.log_exception(
                logger,
                f"Error procesando {local_file.log_label}",
                exc,
                secrets=local_file.private_strings,
            )
            registry.mark_error(doc_id, str(exc))
            report.errors += 1
            report.error_ids.append(doc_id)

    logger.info("Ingesta local terminada: %s", report.for_log())
    return report


def run_ingest_sync(
    source: str,
    date_iso: str | None = None,
    *,
    query: str | None = None,
    sections: Iterable[str] | None = None,
    max_docs: int | None = None,
    skip_index: bool = False,
    doc_ids: Iterable[str] | None = None,
    force: bool = False,
    consolidated: bool = False,
    paths: Iterable[str] | None = None,
    settings: Settings | None = None,
) -> dict[str, object]:
    """Punto de entrada síncrono (CLI, jobs RQ y BackgroundTasks de FastAPI).

    Con ``doc_ids`` se ingieren esos documentos por identificador y se ignora la
    fecha: es la vía para traer normas de referencia que no están en ningún
    sumario reciente. Con ``source="local"``, ``paths`` son los ficheros o
    directorios (PDF e imágenes) a ingerir.
    """
    settings = settings or Settings()
    if source == "boe":
        if doc_ids:
            report = asyncio.run(
                ingest_boe_documents(
                    doc_ids,
                    settings,
                    skip_index=skip_index,
                    force=force,
                    consolidated=consolidated,
                )
            )
        else:
            date = dt.date.fromisoformat(date_iso) if date_iso else dt.date.today()
            report = asyncio.run(
                ingest_boe_date(
                    date,
                    settings,
                    sections=sections,
                    max_docs=max_docs,
                    skip_index=skip_index,
                    force=force,
                )
            )
    elif source == "arxiv":
        report = asyncio.run(
            ingest_arxiv_query(
                query or "cat:cs.CL AND all:retrieval augmented generation",
                settings,
                max_docs=max_docs or 25,
                skip_index=skip_index,
                force=force,
            )
        )
    elif source == LOCAL_SOURCE:
        rutas = [p for p in (paths or []) if str(p).strip()]
        if not rutas:
            raise ValueError("La fuente 'local' necesita al menos una ruta (--path)")
        report = ingest_local_files(rutas, settings, skip_index=skip_index, force=force)
    else:
        raise ValueError(f"Fuente no soportada: {source!r} (usa 'boe', 'arxiv' o 'local')")
    return report.as_dict()
