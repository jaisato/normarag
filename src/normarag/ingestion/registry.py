"""Registro de ingesta idempotente en Postgres/SQLite (SQLAlchemy 2.0).

Tabla ``documents``: identificador BOE/arXiv/local, hash del contenido,
estado y fechas. Relanzar una ingesta no duplica trabajo: un documento solo se
procesa si es nuevo, si cambió su hash (consolidación) o si quedó en error. La
ingesta local, donde reprocesar cuesta OCR, tampoco vuelve sobre los
documentos vacíos o rechazados mientras no cambie su huella (contenido +
configuración de extracción).

Tabla ``ingest_runs``: una fila por (fuente, día) con el estado de la ingesta
de ese boletín. Es la memoria del planificador: sin ella solo sabía encolar
"hoy", y un día que fallaba al encolar (o un reinicio a la hora justa) se
perdía para siempre. Con ella, cada ciclo encola todos los días recientes que
no consten como ingeridos.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from sqlalchemy import DateTime, Integer, String, Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from normarag.privacy import capture_content_enabled

STATUS_PENDING = "pending"
STATUS_PROCESSED = "processed"
STATUS_ERROR = "error"
#: Procesado sin indexar (``--skip-index``). No es terminal: sin este estado
#: propio el documento se marcaba ``processed`` y quedaba excluido del índice
#: para siempre, porque su hash no vuelve a cambiar.
STATUS_PARSED = "parsed"
#: Parseado sin producir ningún chunk (XML que el parser no reconoce). Tampoco es
#: terminal: antes se contaba como éxito y el documento nunca llegaba al índice.
STATUS_NO_CONTENT = "sin_contenido"
#: Fichero local que no se puede leer o que supera los límites de la ingesta
#: (corrupto, cifrado, no es una imagen, demasiado grande o con demasiadas
#: páginas). Depende solo del contenido y de la configuración, así que la
#: ingesta local no vuelve sobre él mientras no cambie ninguno de los dos
#: (``--force`` lo reintenta igualmente, p. ej. tras subir un límite). Un fallo
#: ajeno al fichero (Qdrant, embeddings, almacén) sigue siendo ``error``.
STATUS_REJECTED = "rechazado"

#: Estados de la ingesta de un día (tabla ``ingest_runs``). Solo ``processed``
#: es terminal; los demás hacen que el planificador vuelva a encolar el día.
RUN_ENQUEUED = "enqueued"
RUN_RUNNING = "running"
RUN_PROCESSED = "processed"
RUN_ERROR = "error"


#: Longitud máxima del detalle de un estado (error, aviso, motivo).
DETAIL_MAX_CHARS = 2000
#: Surrogates que no son los de un byte de un nombre de fichero (PEP 383 usa
#: U+DC80-U+DCFF): no hay bytes a los que devolverlos.
_FOREIGN_SURROGATE = re.compile("[\ud800-\udc7f\udd00-\udfff]")


def storable_text(text: str, limit: int | None = DETAIL_MAX_CHARS) -> str:
    """El texto tal como se puede guardar en el registro: codificable y acotado.

    El mensaje de una excepción con un nombre de fichero que no es UTF-8 lleva
    *surrogates* (PEP 383), que ni sqlite3 ni psycopg codifican: guardar el
    detalle de ese error lanzaba ``UnicodeEncodeError`` y abortaba el lote. Los
    bytes inválidos pasan a U+FFFD (y un surrogate que no viene de un nombre, a
    «?»). El
    detalle sigue completo: el registro es almacenamiento con acceso
    restringido, no telemetría.
    """
    raw = _FOREIGN_SURROGATE.sub("?", text).encode("utf-8", "surrogateescape")
    clean = raw.decode("utf-8", "replace")
    return clean if limit is None else clean[:limit]


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _as_utc(value: dt.datetime) -> dt.datetime:
    """Normaliza a UTC con zona: SQLite devuelve naive lo que Postgres da aware."""
    return value.replace(tzinfo=dt.UTC) if value.tzinfo is None else value.astimezone(dt.UTC)


@dataclass(frozen=True, slots=True)
class RunState:
    """Estado de la ingesta de un día y su antigüedad, para el planificador."""

    status: str
    age_seconds: float


class Base(DeclarativeBase):
    """Base declarativa del modelo de datos de NormaRAG."""


class DocumentRecord(Base):
    """Estado de ingesta de un documento (idempotencia y auditoría)."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    title: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(16), default=STATUS_PENDING, index=True)
    published_at: Mapped[str] = mapped_column(String(10), default="")
    error_detail: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class IngestRunRecord(Base):
    """Estado de la ingesta programada de un boletín (fuente + día)."""

    __tablename__ = "ingest_runs"

    source: Mapped[str] = mapped_column(String(16), primary_key=True)
    run_date: Mapped[str] = mapped_column(String(10), primary_key=True)
    status: Mapped[str] = mapped_column(String(16), default=RUN_ENQUEUED, index=True)
    job_id: Mapped[str] = mapped_column(String(64), default="")
    processed: Mapped[int] = mapped_column(Integer, default=0)
    errors: Mapped[int] = mapped_column(Integer, default=0)
    detail: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class IngestionRegistry:
    """Fachada sobre ``documents`` e ``ingest_runs`` con las operaciones del pipeline."""

    def __init__(self, dsn: str) -> None:
        # pool_pre_ping descarta conexiones muertas antes de usarlas: sin él, un
        # reinicio de Postgres deja el pool con conexiones que fallan en la
        # primera consulta de la siguiente ingesta.
        # hide_parameters: el mensaje de un error de SQLAlchemy incluye los
        # parámetros de la sentencia (el título, que en un fichero local es su
        # nombre, o un detalle de error con su ruta), y esos errores acaban en
        # el log de la ingesta y en el del worker. Solo se muestran con la
        # captura de contenido activa (ver normarag.privacy).
        self._engine = create_engine(
            dsn,
            future=True,
            pool_pre_ping=True,
            hide_parameters=not capture_content_enabled(),
        )
        Base.metadata.create_all(self._engine)

    def should_process(
        self,
        doc_id: str,
        sha256: str,
        *,
        terminal_statuses: Collection[str] = (STATUS_PROCESSED,),
    ) -> bool:
        """Decide si un documento debe (re)procesarse.

        Procesar si: no existe, cambió el hash (consolidación/corrección) o el
        último intento no terminó en uno de ``terminal_statuses``. Por defecto
        solo ``processed`` es terminal (BOE y arXiv reintentan errores y
        documentos vacíos en cada pasada); la ingesta local añade
        ``sin_contenido`` y ``rechazado``, que con la misma huella darían lo
        mismo tras repetir el OCR.
        """
        with Session(self._engine) as session:
            record = session.get(DocumentRecord, doc_id)
            if record is None:
                return True
            return record.sha256 != sha256 or record.status not in terminal_statuses

    def register_pending(
        self, doc_id: str, *, source: str, sha256: str, title: str = "", published_at: str = ""
    ) -> None:
        """Crea o actualiza el registro dejándolo en estado ``pending``."""
        with Session(self._engine) as session:
            record = session.get(DocumentRecord, doc_id)
            if record is None:
                record = DocumentRecord(id=doc_id, source=source, sha256=sha256)
                session.add(record)
            record.source = source
            record.sha256 = sha256
            record.title = storable_text(title, limit=None)
            record.published_at = published_at
            record.status = STATUS_PENDING
            record.error_detail = ""
            session.commit()

    def mark_processed(self, doc_id: str, detail: str = "") -> None:
        """Marca el documento como procesado con éxito **e indexado**.

        ``detail`` guarda un aviso que no impidió indexarlo (p. ej. páginas cuyo
        OCR agotó su tiempo).
        """
        self._set_status(doc_id, STATUS_PROCESSED, detail)

    def mark_parsed(self, doc_id: str, detail: str = "") -> None:
        """Marca el documento como procesado pero sin indexar (``--skip-index``)."""
        self._set_status(doc_id, STATUS_PARSED, detail)

    def mark_no_content(self, doc_id: str, detail: str = "") -> None:
        """Marca un documento que se parseó sin producir ningún chunk."""
        self._set_status(doc_id, STATUS_NO_CONTENT, detail)

    def mark_error(self, doc_id: str, detail: str) -> None:
        """Marca el documento como fallido, guardando el detalle del error."""
        self._set_status(doc_id, STATUS_ERROR, detail)

    def mark_rejected(self, doc_id: str, detail: str) -> None:
        """Marca un fichero local ilegible o fuera de límites, con el motivo."""
        self._set_status(doc_id, STATUS_REJECTED, detail)

    def _set_status(self, doc_id: str, status: str, detail: str) -> None:
        with Session(self._engine) as session:
            record = session.get(DocumentRecord, doc_id)
            if record is None:
                return
            record.status = status
            record.error_detail = storable_text(detail)
            session.commit()

    def document_ids(self, source: str | None = None) -> list[tuple[str, str]]:
        """Ids y estados de los documentos (de una fuente, si se indica), por id."""
        query = select(DocumentRecord.id, DocumentRecord.status).order_by(DocumentRecord.id)
        if source is not None:
            query = query.where(DocumentRecord.source == source)
        with Session(self._engine) as session:
            return [(str(doc_id), str(status)) for doc_id, status in session.execute(query)]

    def counts_by_status(self) -> dict[str, int]:
        """Resumen de estados (para health checks y monitorización).

        Agrega en la base de datos: la versión anterior se traía la tabla
        ``documents`` entera a memoria para contar en Python.
        """
        with Session(self._engine) as session:
            rows = session.execute(
                select(DocumentRecord.status, func.count())
                .select_from(DocumentRecord)
                .group_by(DocumentRecord.status)
            ).all()
        return {str(status): int(total) for status, total in rows}

    # --- ingesta programada por día (tabla ingest_runs) ----------------------

    def record_run(
        self,
        source: str,
        run_date: dt.date,
        status: str,
        *,
        job_id: str | None = None,
        processed: int | None = None,
        errors: int | None = None,
        detail: str = "",
    ) -> None:
        """Crea o actualiza el estado de la ingesta de un día.

        Los campos opcionales a ``None`` conservan el valor anterior: el worker
        marca ``running`` sin conocer el job id que puso el planificador, y el
        planificador marca ``enqueued`` sin conocer los contadores del worker.
        La fecha de actualización se fuerza siempre, también cuando no cambia
        ningún campo: es lo que mide la antigüedad de un día encolado.
        """
        with Session(self._engine) as session:
            record = session.get(IngestRunRecord, (source, run_date.isoformat()))
            if record is None:
                record = IngestRunRecord(source=source, run_date=run_date.isoformat())
                session.add(record)
            record.status = status
            record.detail = storable_text(detail)
            if job_id is not None:
                record.job_id = job_id
            if processed is not None:
                record.processed = processed
            if errors is not None:
                record.errors = errors
            record.updated_at = _utcnow()
            session.commit()

    def run_statuses(self, source: str, dates: Sequence[dt.date]) -> dict[dt.date, RunState]:
        """Estado y antigüedad (segundos) de los días dados; los desconocidos no aparecen."""
        if not dates:
            return {}
        claves = {d.isoformat(): d for d in dates}
        ahora = _utcnow()
        with Session(self._engine) as session:
            rows = session.execute(
                select(IngestRunRecord).where(
                    IngestRunRecord.source == source,
                    IngestRunRecord.run_date.in_(list(claves)),
                )
            ).scalars()
            return {
                claves[row.run_date]: RunState(
                    status=row.status,
                    age_seconds=max(0.0, (ahora - _as_utc(row.updated_at)).total_seconds()),
                )
                for row in rows
            }

    def last_successful_run_date(self, source: str) -> dt.date | None:
        """Último día cuya ingesta terminó bien (informativo; el backfill mira cada día)."""
        with Session(self._engine) as session:
            ultimo = session.execute(
                select(func.max(IngestRunRecord.run_date)).where(
                    IngestRunRecord.source == source,
                    IngestRunRecord.status == RUN_PROCESSED,
                )
            ).scalar_one_or_none()
        return dt.date.fromisoformat(ultimo) if ultimo else None
