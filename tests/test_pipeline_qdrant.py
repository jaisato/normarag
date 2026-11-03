"""Ingesta de punta a punta contra un Qdrant en memoria: ``orden`` sin huecos.

El indexador es el de verdad (``QdrantIndexer``: payload, ids de punto, upsert
y barrido de versiones anteriores) sobre el modo local del cliente oficial, con
embeddings constantes; el BOE va simulado con respx. Cubre lo que no ven los
tests con indexador falso: que los fragmentos que sobreviven a la
deduplicación quedan numerados 0, 1, 2… en su orden, que reingerir sobrescribe
los mismos puntos (el id sale del ``chunk_id``, no de la posición) sin dejar
restos y que ``get_document_page`` recorre el resultado con un solo conteo por
borde de página.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import httpx
import pytest
import respx
from qdrant_client import QdrantClient

from normarag.config import Settings
from normarag.indexing.embedder import EmbeddedBatch, Embedder, SparseVectorData
from normarag.indexing.upsert import QdrantIndexer, point_id_for_chunk
from normarag.ingestion import pipeline
from normarag.ingestion.pipeline import IngestReport, ingest_boe_documents
from normarag.processing.chunker import Chunk, chunk_document
from normarag.processing.contextual import header_reserve_for
from normarag.processing.dedup import content_hash
from normarag.processing.parser import parse_boe_document
from normarag.retrieval.hybrid import HybridRetriever

DOC_ID = "BOE-A-2026-77777"
XML_URL = "https://www.boe.es/diario_boe/xml.php"

PREAMBULO = (
    "La presente ley ordena la tramitación electrónica de los procedimientos de "
    "concesión de ayudas y fija los plazos y las garantías que asisten a las personas "
    "interesadas en cada una de sus fases."
)
OBJETO = (
    "Esta ley tiene por objeto regular el procedimiento de concesión de las ayudas a la "
    "digitalización de las pequeñas y medianas empresas y las obligaciones de información "
    "de las entidades beneficiarias."
)
#: Fórmula que se repite dentro del artículo 2 (la deduplicación descarta las
#: copias) y en el artículo 3 (otro ``parent_id``: se conserva).
REPETIDO = (
    "Las solicitudes se presentarán por medios electrónicos en el registro del órgano "
    "competente, acompañadas de la documentación acreditativa que se determine en la "
    "correspondiente convocatoria anual."
)
SUBSANACION = (
    "Si la solicitud no reúne los requisitos exigidos, se requerirá a la persona "
    "interesada para que la subsane en un plazo de diez días, con indicación de que, si "
    "así no lo hiciera, se la tendrá por desistida."
)
VIGENCIA = (
    "La presente ley entrará en vigor a los veinte días de su publicación en el «Boletín "
    "Oficial del Estado» y será de aplicación a las convocatorias que se aprueben a partir "
    "de esa fecha."
)
PARRAFOS = (PREAMBULO, OBJETO, REPETIDO, SUBSANACION, VIGENCIA)

#: (encabezado del artículo, párrafos). El chunker numera 0-7 antes de
#: deduplicar: preámbulo 0, art. 1 1, art. 2 2-5 (un fragmento por párrafo) y
#: los dos últimos 6 y 7; la deduplicación descarta el 3 y el 5.
ARTICULOS_V1 = [
    ("Artículo 1. Objeto.", [OBJETO]),
    ("Artículo 2. Solicitudes.", [REPETIDO, REPETIDO, SUBSANACION, REPETIDO]),
    ("Artículo 3. Plazos.", [REPETIDO]),
    ("Disposición final única. Entrada en vigor.", [VIGENCIA]),
]
TEXTOS_V1 = [PREAMBULO, OBJETO, REPETIDO, SUBSANACION, REPETIDO, VIGENCIA]
CHUNK_IDS_V1 = [
    f"{DOC_ID}#preambulo#c0",
    f"{DOC_ID}#art-1#c0",
    f"{DOC_ID}#art-2#c0",
    f"{DOC_ID}#art-2#c2",
    f"{DOC_ID}#art-3#c0",
    f"{DOC_ID}#disposicion-final-unica#c0",
]
#: Versión corregida: el artículo 3 desaparece y el 2 se queda en tres párrafos
#: (0-5 antes de deduplicar; se descarta el 4, el «c2» del artículo 2, que en la
#: versión anterior era la subsanación).
ARTICULOS_V2 = [
    ("Artículo 1. Objeto.", [OBJETO]),
    ("Artículo 2. Solicitudes.", [REPETIDO, SUBSANACION, REPETIDO]),
    ("Disposición final única. Entrada en vigor.", [VIGENCIA]),
]
TEXTOS_V2 = [PREAMBULO, OBJETO, REPETIDO, SUBSANACION, VIGENCIA]
CHUNK_IDS_V2 = [
    f"{DOC_ID}#preambulo#c0",
    f"{DOC_ID}#art-1#c0",
    f"{DOC_ID}#art-2#c0",
    f"{DOC_ID}#art-2#c1",
    f"{DOC_ID}#disposicion-final-unica#c0",
]


def _xml(articulos: list[tuple[str, list[str]]]) -> bytes:
    """XML del BOE (la estructura de ``tests/fixtures/boe_documento.xml``)."""
    cuerpo = [f'<p class="parrafo">{escape(PREAMBULO)}</p>']
    for encabezado, parrafos in articulos:
        cuerpo.append(f'<p class="articulo">{escape(encabezado)}</p>')
        cuerpo.extend(f'<p class="parrafo">{escape(p)}</p>' for p in parrafos)
    texto = "\n    ".join(cuerpo)
    return f"""<?xml version="1.0" encoding="utf-8"?>
<documento>
  <metadatos>
    <identificador>{DOC_ID}</identificador>
    <titulo>Ley 9/2026, de 1 de octubre, de tramitación electrónica de ayudas.</titulo>
    <rango>Ley</rango>
    <departamento>Jefatura del Estado</departamento>
    <fecha_publicacion>20261002</fecha_publicacion>
  </metadatos>
  <texto>
    {texto}
  </texto>
</documento>
""".encode()


XML_V1 = _xml(ARTICULOS_V1)
XML_V2 = _xml(ARTICULOS_V2)


class _EmbeddingsConstantes(Embedder):
    """Vectores fijos: aquí no se busca por similitud, solo se indexa."""

    def embed_passages(self, texts: Sequence[str]) -> EmbeddedBatch:
        return EmbeddedBatch(
            dense=[[1.0, 0.0, 0.0, 0.0] for _ in texts],
            sparse=[SparseVectorData(indices=[0], values=[1.0]) for _ in texts],
        )

    def embed_query(self, text: str) -> tuple[list[float], SparseVectorData]:
        raise AssertionError("la ingesta no embebe consultas")


class _SinEmbeddings:
    """Embedder que no debe tocarse: la consulta por doc_id no los necesita."""

    def __getattr__(self, nombre: str) -> Any:
        raise AssertionError(f"get_document_page usó el embedder ({nombre})")


class _Contado:
    """Envoltorio del cliente Qdrant que anota el nombre de cada llamada."""

    def __init__(self, cliente: QdrantClient) -> None:
        self._cliente = cliente
        self.llamadas: list[str] = []

    def __getattr__(self, nombre: str) -> Any:
        metodo = getattr(self._cliente, nombre)

        def anotado(*args: Any, **kwargs: Any) -> Any:
            self.llamadas.append(nombre)
            return metodo(*args, **kwargs)

        return anotado


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    """Corte a un párrafo por fragmento: dos párrafos nunca caben juntos."""
    reserva = max(
        header_reserve_for(parse_boe_document(xml)) for xml in (XML_V1, XML_V2)
    )
    mas_largo = max(len(p) for p in PARRAFOS)
    assert 2 * min(len(p) for p in PARRAFOS) > mas_largo + 1
    return Settings(
        _env_file=None,
        postgres_dsn=f"sqlite:///{tmp_path / 'registro.db'}",
        data_dir=tmp_path,
        dense_dim=4,
        chunk_min_chars=10,
        chunk_max_chars=reserva + mas_largo + 1,
    )


@pytest.fixture()
def qdrant(monkeypatch: pytest.MonkeyPatch) -> Iterator[QdrantClient]:
    """Qdrant en memoria detrás del indexador real que construye la ingesta."""
    cliente = QdrantClient(":memory:")
    monkeypatch.setattr("normarag.indexing.upsert.get_client", lambda settings: cliente)
    monkeypatch.setattr(
        pipeline,
        "_build_indexer",
        lambda settings: QdrantIndexer(settings, embedder=_EmbeddingsConstantes()),
    )
    yield cliente
    cliente.close()


async def _ingerir(settings: Settings, xml: bytes, *, force: bool = False) -> IngestReport:
    with respx.mock:
        respx.get(XML_URL).mock(return_value=httpx.Response(200, content=xml))
        return await ingest_boe_documents([DOC_ID], settings, force=force)


def _puntos(cliente: QdrantClient, settings: Settings) -> dict[str, dict[str, Any]]:
    """Todos los puntos de la colección (id -> payload)."""
    puntos, siguiente = cliente.scroll(
        settings.qdrant_collection, limit=1000, with_payload=True, with_vectors=False
    )
    assert siguiente is None
    return {str(p.id): dict(p.payload or {}) for p in puntos}


def _por_orden(puntos: dict[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    return sorted(puntos.items(), key=lambda item: item[1]["orden"])


def _deduplicar_sin_renumerar(chunks: list[Chunk]) -> tuple[list[Chunk], int]:
    """La deduplicación de antes: descarta los repetidos y deja los huecos en ``order``."""
    vistos: set[tuple[str, str]] = set()
    unicos: list[Chunk] = []
    for chunk in chunks:
        clave = (chunk.parent_id, content_hash(chunk.text))
        if clave not in vistos:
            vistos.add(clave)
            unicos.append(chunk)
    return unicos, len(chunks) - len(unicos)


def _retriever(settings: Settings, cliente: Any) -> HybridRetriever:
    return HybridRetriever(
        settings,
        client=cliente,
        embedder=_SinEmbeddings(),
        reranker=object(),  # type: ignore[arg-type]
    )


def _recorrer(settings: Settings, cliente: QdrantClient, limit: int) -> tuple[list[str], int, int]:
    """Todas las páginas de ``DOC_ID``: ids seguidos, ``total`` y el máximo de conteos de una."""
    contado = _Contado(cliente)
    retriever = _retriever(settings, contado)
    total = retriever.get_document_page(DOC_ID, limit=1).total
    ids: list[str] = []
    conteos = 0
    # Hasta la primera página que empieza más allá del final (vacía).
    for offset in range(0, total + limit, limit):
        contado.llamadas.clear()
        pagina = retriever.get_document_page(DOC_ID, limit=limit, offset=offset)
        conteos = max(conteos, contado.llamadas.count("count"))
        assert (pagina.total, pagina.truncated) == (total, False)
        ids += [c.id for c in pagina.chunks]
    return ids, total, conteos


async def test_los_fragmentos_deduplicados_quedan_numerados_sin_huecos(
    settings: Settings, qdrant: QdrantClient
) -> None:
    doc = parse_boe_document(XML_V1)
    sin_deduplicar = chunk_document(
        doc,
        min_chars=settings.chunk_min_chars,
        max_chars=settings.chunk_max_chars,
        header_reserve=header_reserve_for(doc),
    )
    assert len(sin_deduplicar) == 8  # la premisa: dos copias que descartar

    informe = await _ingerir(settings, XML_V1)

    puntos = _puntos(qdrant, settings)
    assert informe.total_chunks == len(puntos) == len(TEXTOS_V1)
    ordenados = _por_orden(puntos)
    assert [p["orden"] for _, p in ordenados] == list(range(len(TEXTOS_V1)))
    # Los supervivientes, en su orden relativo de siempre.
    assert [p["texto"] for _, p in ordenados] == TEXTOS_V1
    # El id de punto sale del chunk_id, que conserva el índice del trozo dentro
    # del artículo (el «c2» sigue siendo «c2» con orden 3): renumerar solo
    # toca el payload.
    assert [p["chunk_id"] for _, p in ordenados] == CHUNK_IDS_V1
    assert [pid for pid, _ in ordenados] == [point_id_for_chunk(c) for c in CHUNK_IDS_V1]


async def test_reingesta_forzada_sobrescribe_los_mismos_puntos(
    settings: Settings, qdrant: QdrantClient
) -> None:
    await _ingerir(settings, XML_V1)
    antes = _puntos(qdrant, settings)

    segunda = await _ingerir(settings, XML_V1, force=True)

    assert (segunda.processed, segunda.skipped) == (1, 0)
    assert _puntos(qdrant, settings) == antes


async def test_reingerir_renumera_un_documento_indexado_con_huecos(
    settings: Settings, qdrant: QdrantClient
) -> None:
    """Lo indexado antes de renumerar queda contiguo al reingerirlo, sin restos.

    La primera pasada usa la deduplicación de antes. La reingesta (``--force``:
    el XML no ha cambiado) sobrescribe los mismos puntos con ``orden`` 0..n-1;
    la paginación devuelve lo mismo que antes, ahora con un conteo por borde.
    """
    with pytest.MonkeyPatch.context() as parche:
        parche.setattr(pipeline, "deduplicate_chunks", _deduplicar_sin_renumerar)
        await _ingerir(settings, XML_V1)
    con_huecos = _puntos(qdrant, settings)
    assert sorted(p["orden"] for p in con_huecos.values()) == [0, 1, 2, 4, 6, 7]
    antes, total_antes, conteos_antes = _recorrer(settings, qdrant, limit=1)

    await _ingerir(settings, XML_V1, force=True)

    renumerado = _puntos(qdrant, settings)
    assert renumerado.keys() == con_huecos.keys()
    assert [p["orden"] for _, p in _por_orden(renumerado)] == list(range(len(renumerado)))

    def sin_orden(puntos: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {pid: {k: v for k, v in p.items() if k != "orden"} for pid, p in puntos.items()}

    assert sin_orden(renumerado) == sin_orden(con_huecos)
    despues, total_despues, conteos_despues = _recorrer(settings, qdrant, limit=1)
    assert despues == antes
    assert total_despues == total_antes == len(TEXTOS_V1)
    assert conteos_despues <= 2 < conteos_antes


async def test_version_nueva_sustituye_los_puntos_sin_restos(
    settings: Settings, qdrant: QdrantClient
) -> None:
    await _ingerir(settings, XML_V1)
    v1 = _puntos(qdrant, settings)

    informe = await _ingerir(settings, XML_V2)  # sin --force: el XML ha cambiado

    assert informe.processed == 1
    v2 = _puntos(qdrant, settings)
    ordenados = _por_orden(v2)
    assert [p["orden"] for _, p in ordenados] == list(range(len(TEXTOS_V2)))
    assert [p["texto"] for _, p in ordenados] == TEXTOS_V2
    assert [p["chunk_id"] for _, p in ordenados] == CHUNK_IDS_V2
    assert {p["doc_sha256"] for p in v2.values()} == {content_hash(XML_V2.decode())}
    assert v2.keys() == {point_id_for_chunk(c) for c in CHUNK_IDS_V2}
    # Los fragmentos que solo tenía la versión anterior se barren.
    retirados = {point_id_for_chunk(f"{DOC_ID}#{c}") for c in ("art-2#c2", "art-3#c0")}
    assert retirados <= v1.keys()
    assert not retirados & v2.keys()


@pytest.mark.parametrize("limit", [1, 2, 4, 500])
async def test_la_paginacion_recorre_el_documento_renumerado(
    settings: Settings, qdrant: QdrantClient, limit: int
) -> None:
    """Cada fragmento una sola vez y en orden, con ``total`` exacto y sin galope."""
    await _ingerir(settings, XML_V1)
    esperado = [pid for pid, _ in _por_orden(_puntos(qdrant, settings))]

    ids, total, conteos = _recorrer(settings, qdrant, limit)

    assert ids == esperado
    assert len(set(ids)) == len(ids) == total == len(TEXTOS_V1)
    # Sin huecos, cada borde sale del primer conteo: el del documento y uno más.
    assert conteos <= 2
