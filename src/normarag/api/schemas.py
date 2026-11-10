"""Esquemas Pydantic de la API."""

from __future__ import annotations

import datetime as dt

from pydantic import BaseModel, Field, field_validator, model_validator

from normarag.retrieval.filters import RetrievalFilters


class HealthResponse(BaseModel):
    """Respuesta de GET /health."""

    status: str = "ok"
    service: str = "normarag"
    version: str


def _validate_iso_date(value: str | None) -> str | None:
    """Valida una fecha ISO en el esquema, donde el error se traduce a 422.

    Antes el formato se comprobaba dentro de la construcción del filtro de
    Qdrant, ya en el manejador: ``{"fecha_desde": "ayer"}`` provocaba un 500. Y
    una fecha imposible como ``2026-13-45`` pasaba el chequeo de dígitos y se
    aceptaba en silencio.
    """
    if value is None:
        return None
    try:
        return dt.date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise ValueError(f"Fecha inválida (se espera AAAA-MM-DD): {value!r}") from exc


class ReadyResponse(BaseModel):
    """Respuesta de GET /ready: estado real de las dependencias."""

    ready: bool
    service: str = "normarag"
    version: str
    checks: dict[str, str] = Field(
        default_factory=dict, description="Estado por dependencia (qdrant, registro)"
    )


class SearchFilters(BaseModel):
    """Filtros de payload aceptados por /search y /ask."""

    fuente: str | None = None
    tipo_norma: str | None = None
    rango: str | None = None
    doc_id: str | None = Field(
        default=None, description="Identificador exacto del documento (p. ej. BOE-A-2015-10565)"
    )
    fecha_desde: str | None = Field(default=None, description="ISO AAAA-MM-DD (inclusive)")
    fecha_hasta: str | None = Field(default=None, description="ISO AAAA-MM-DD (inclusive)")
    fecha_corte: str | None = Field(
        default=None,
        description="ISO AAAA-MM-DD: atajo para normativa publicada hasta esa fecha (inclusive)",
    )

    _normaliza_fechas = field_validator("fecha_desde", "fecha_hasta", "fecha_corte")(
        _validate_iso_date
    )

    @model_validator(mode="after")
    def _rango_coherente(self) -> SearchFilters:
        if self.fecha_corte and self.fecha_hasta and self.fecha_hasta != self.fecha_corte:
            raise ValueError("fecha_corte no puede combinarse con una fecha_hasta distinta")
        hasta = self.fecha_hasta or self.fecha_corte
        if self.fecha_desde and hasta and self.fecha_desde > hasta:
            raise ValueError("fecha_desde no puede ser posterior a fecha_hasta/fecha_corte")
        return self

    def to_retrieval_filters(self) -> RetrievalFilters:
        """Convierte al dataclass interno de la capa de recuperación."""
        return RetrievalFilters(
            fuente=self.fuente,
            tipo_norma=self.tipo_norma,
            rango=self.rango,
            doc_id=self.doc_id,
            fecha_desde=self.fecha_desde,
            fecha_hasta=self.fecha_hasta or self.fecha_corte,
        )


class SearchRequest(BaseModel):
    """Cuerpo de POST /search."""

    query: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=50)
    filters: SearchFilters | None = None


class ChunkResult(BaseModel):
    """Chunk recuperado con score y metadatos citables."""

    id: str
    score: float
    texto: str = ""
    doc_id: str = ""
    parent_id: str = ""
    articulo: str = ""
    titulo_norma: str = ""
    url_oficial: str = ""
    fecha_publicacion: str = ""
    fuente: str = ""


class SearchResponse(BaseModel):
    """Respuesta de POST /search."""

    query: str
    reranked: bool
    chunks: list[ChunkResult]


class DocumentChunksResponse(BaseModel):
    """Respuesta de GET /documents/{doc_id}."""

    doc_id: str
    titulo_norma: str = ""
    url_oficial: str = ""
    fecha_publicacion: str = ""
    fuente: str = ""
    chunks: list[ChunkResult]
    # Fragmentos indexados de la disposición (``count`` exacto en Qdrant): con
    # ``limit`` y ``offset``, cuántas páginas hay.
    total: int = 0
    # True solo si el ``orden`` de los fragmentos es anómalo (repetidos de una
    # versión sin barrer, negativos...) y la disposición supera el tope del
    # barrido de respaldo (``MAX_FRAGMENTOS_DOCUMENTO``): listado incompleto.
    truncated: bool = False


class AskRequest(BaseModel):
    """Cuerpo de POST /ask y /ask/stream."""

    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=50)
    filters: SearchFilters | None = None


class CitationModel(BaseModel):
    """Cita extraída de la respuesta generada."""

    doc_id: str
    articulo: str | None = None
    url_oficial: str
    verificada: bool = Field(
        default=False,
        description=(
            "True si la cita corresponde a un fragmento realmente recuperado y "
            "presente en el contexto que vio el modelo. False señala una cita "
            "que el modelo se ha inventado o que no sale de la evidencia que "
            "tenía delante (p. ej. un artículo recuperado que no cabía en el "
            "contexto): su URL apunta a un identificador o artículo que no "
            "estaba entre las fuentes consultadas."
        ),
    )


class AskResponse(BaseModel):
    """Respuesta de POST /ask."""

    answer: str
    grounded: bool = Field(description="False si no hubo evidencia suficiente")
    citations: list[CitationModel]
    chunks: list[ChunkResult]
    model: str


class IngestRequest(BaseModel):
    """Cuerpo de POST /admin/ingest."""

    source: str = Field(default="boe", pattern="^(boe|arxiv)$")
    date: str | None = Field(default=None, description="AAAA-MM-DD (fuente boe)")
    query: str | None = Field(default=None, description="Consulta arXiv (fuente arxiv)")
    max_docs: int | None = Field(default=None, ge=1, le=500)
    enqueue: bool = Field(default=False, description="Encolar en RQ en vez de ejecutar en proceso")

    # Una fecha mal escrita se aceptaba con 202 y reventaba después, ya en el job
    # (``date.fromisoformat``): RQ lo reintentaba tres veces durante 20 minutos
    # para acabar igual. Aquí es un 422 inmediato.
    _valida_fecha = field_validator("date")(_validate_iso_date)


class IngestResponse(BaseModel):
    """Respuesta de POST /admin/ingest (202 Accepted)."""

    status: str
    job_id: str | None = None
