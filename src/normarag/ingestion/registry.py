"""Registro de ingesta idempotente en Postgres/SQLite (SQLAlchemy 2.0).

Tabla ``documents``: identificador BOE/arXiv, hash del contenido, estado y
fechas. Relanzar una ingesta no duplica trabajo: un documento solo se procesa
si es nuevo, si cambió su hash (consolidación) o si quedó en error.
"""

from __future__ import annotations

import datetime as dt

from sqlalchemy import DateTime, String, Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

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


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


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


class IngestionRegistry:
    """Fachada sobre la tabla ``documents`` con las operaciones del pipeline."""

    def __init__(self, dsn: str) -> None:
        # pool_pre_ping descarta conexiones muertas antes de usarlas: sin él, un
        # reinicio de Postgres deja el pool con conexiones que fallan en la
        # primera consulta de la siguiente ingesta.
        self._engine = create_engine(dsn, future=True, pool_pre_ping=True)
        Base.metadata.create_all(self._engine)

    def should_process(self, doc_id: str, sha256: str) -> bool:
        """Decide si un documento debe (re)procesarse.

        Procesar si: no existe, cambió el hash (consolidación/corrección) o el
        último intento terminó en error.
        """
        with Session(self._engine) as session:
            record = session.get(DocumentRecord, doc_id)
            if record is None:
                return True
            return record.sha256 != sha256 or record.status != STATUS_PROCESSED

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
            record.title = title
            record.published_at = published_at
            record.status = STATUS_PENDING
            record.error_detail = ""
            session.commit()

    def mark_processed(self, doc_id: str) -> None:
        """Marca el documento como procesado con éxito **e indexado**."""
        self._set_status(doc_id, STATUS_PROCESSED, "")

    def mark_parsed(self, doc_id: str) -> None:
        """Marca el documento como procesado pero sin indexar (``--skip-index``)."""
        self._set_status(doc_id, STATUS_PARSED, "")

    def mark_no_content(self, doc_id: str, detail: str = "") -> None:
        """Marca un documento que se parseó sin producir ningún chunk."""
        self._set_status(doc_id, STATUS_NO_CONTENT, detail[:2000])

    def mark_error(self, doc_id: str, detail: str) -> None:
        """Marca el documento como fallido, guardando el detalle del error."""
        self._set_status(doc_id, STATUS_ERROR, detail[:2000])

    def _set_status(self, doc_id: str, status: str, detail: str) -> None:
        with Session(self._engine) as session:
            record = session.get(DocumentRecord, doc_id)
            if record is None:
                return
            record.status = status
            record.error_detail = detail
            session.commit()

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
