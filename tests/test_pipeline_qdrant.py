"""Ingesta de punta a punta contra un Qdrant en memoria: ``orden`` sin huecos.

El indexador es el de verdad (``QdrantIndexer``: payload, ids de punto, upsert
y barrido de versiones anteriores) sobre el modo local del cliente oficial, con
embeddings constantes; el BOE va simulado con respx. Cubre lo que no ven los
tests con indexador falso: que los fragmentos que sobreviven a la
deduplicación quedan numerados 0, 1, 2… en su orden, que reingerir sobrescribe
los mismos puntos (el id sale del ``chunk_id``, no de la posición) sin dejar
restos y que ``get_document_page`` recorre el resultado con un solo conteo por
borde de página. Y que el barrido retira lo que el último upsert no escribió
(otra versión, u otro troceado del mismo texto), por lotes de ids y nunca tras
un upsert fallido.

Con ``QDRANT_TEST_URL`` los mismos tests corren contra un Qdrant de verdad, con
sus índices de payload (el entero de ``orden`` incluido) y una colección propia
por test que se borra al terminar::

    docker run -d --name qdrant-pruebas -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.13.4
    QDRANT_TEST_URL=http://localhost:6333 pytest -q tests/test_pipeline_qdrant.py

La variable no lleva el prefijo ``NORMARAG_`` porque ``conftest`` las quita del
entorno antes de cada test.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import httpx
import pytest
import respx
from qdrant_client import QdrantClient, models

from normarag.config import Settings
from normarag.indexing import maintenance
from normarag.indexing.collection import ensure_collection
from normarag.indexing.embedder import EmbeddedBatch, Embedder, SparseVectorData
from normarag.indexing.maintenance import renumber_order
from normarag.indexing.upsert import QdrantIndexer, point_id_for_chunk
from normarag.ingestion import pipeline
from normarag.ingestion.pipeline import IngestReport, ingest_boe_documents, ingest_local_files
from normarag.processing.chunker import Chunk, chunk_document
from normarag.processing.contextual import enrich_chunks, header_reserve_for
from normarag.processing.dedup import content_hash, deduplicate_chunks
from normarag.processing.parser import parse_boe_document
from normarag.retrieval.expansion import expand_to_parents
from normarag.retrieval.hybrid import HybridRetriever, RetrievedChunk, clave_de_orden

DOC_ID = "BOE-A-2026-77777"
XML_URL = "https://www.boe.es/diario_boe/xml.php"
#: Qdrant de verdad para estos tests (vacío: el modo en memoria del cliente).
QDRANT_TEST_URL = os.environ.get("QDRANT_TEST_URL", "")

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
        # Propia de cada test: contra un Qdrant de verdad no se pisan entre sí.
        qdrant_collection=f"normarag-test-{uuid.uuid4().hex[:12]}",
    )


@pytest.fixture()
def qdrant(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> Iterator[QdrantClient]:
    """Qdrant en memoria (o el de ``QDRANT_TEST_URL``) detrás del indexador real de la ingesta."""
    cliente = (
        QdrantClient(url=QDRANT_TEST_URL, check_compatibility=False)
        if QDRANT_TEST_URL
        else QdrantClient(":memory:")
    )
    monkeypatch.setattr("normarag.indexing.upsert.get_client", lambda settings: cliente)
    monkeypatch.setattr(
        pipeline,
        "_build_indexer",
        lambda settings: QdrantIndexer(settings, embedder=_EmbeddingsConstantes()),
    )
    yield cliente
    if QDRANT_TEST_URL and cliente.collection_exists(settings.qdrant_collection):
        cliente.delete_collection(settings.qdrant_collection)
    cliente.close()


async def _ingerir(settings: Settings, xml: bytes, *, force: bool = False) -> IngestReport:
    with respx.mock:
        respx.get(XML_URL).mock(return_value=httpx.Response(200, content=xml))
        if QDRANT_TEST_URL:  # el cliente de Qdrant también habla HTTP con httpx
            respx.route(url__startswith=QDRANT_TEST_URL).pass_through()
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


def _recorrer(
    settings: Settings, cliente: QdrantClient, limit: int, doc_id: str = DOC_ID
) -> tuple[list[str], int, int]:
    """Todas las páginas de ``doc_id``: ids seguidos, ``total`` y el máximo de conteos de una."""
    contado = _Contado(cliente)
    retriever = _retriever(settings, contado)
    total = retriever.get_document_page(doc_id, limit=1).total
    ids: list[str] = []
    conteos = 0
    # Hasta la primera página que empieza más allá del final (vacía).
    for offset in range(0, total + limit, limit):
        contado.llamadas.clear()
        pagina = retriever.get_document_page(doc_id, limit=limit, offset=offset)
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


# --- Barrido de restos: lo que el último upsert no escribió ---------------------


def _ids_esperados(settings: Settings, xml: bytes) -> set[str]:
    """Ids de punto de ``xml`` troceado con ``settings``, por el camino de la ingesta."""
    doc = parse_boe_document(xml)
    chunks = chunk_document(
        doc,
        min_chars=settings.chunk_min_chars,
        max_chars=settings.chunk_max_chars,
        header_reserve=header_reserve_for(doc),
    )
    unicos, _ = deduplicate_chunks(enrich_chunks(chunks, doc))
    return {point_id_for_chunk(c.chunk_id) for c in unicos}


class _CorteEnElUpsert(_Contado):
    """Como ``_Contado``, pero el upsert número ``n`` revienta (Qdrant caído a medias)."""

    def __init__(self, cliente: QdrantClient, n: int) -> None:
        super().__init__(cliente)
        self._n = n

    def __getattr__(self, nombre: str) -> Any:
        anotado = super().__getattr__(nombre)
        if nombre != "upsert":
            return anotado

        def upsert(*args: Any, **kwargs: Any) -> Any:
            if self.llamadas.count("upsert") + 1 == self._n:
                self.llamadas.append("upsert")
                raise ConnectionError("Qdrant no responde")
            return anotado(*args, **kwargs)

        return upsert


def _fragmentos(doc_id: str, numeros: Iterable[int]) -> list[Chunk]:
    """Un fragmento por artículo, con ``chunk_id`` estable por número."""
    return [
        Chunk(
            chunk_id=f"{doc_id}#art-{n}#c0",
            doc_id=doc_id,
            parent_id=f"{doc_id}#art-{n}",
            article_label=f"Artículo {n}",
            article_heading="",
            heading_path=(),
            text=f"Texto del artículo {n}.",
            order=posicion,
        )
        for posicion, n in enumerate(numeros)
    ]


def _indexar(indexer: QdrantIndexer, chunks: list[Chunk], sello: str) -> None:
    indexer.index_chunks(
        chunks,
        fuente="boe",
        tipo_norma="legislacion",
        rango="Ley",
        titulo_norma="Ley de prueba",
        fecha_publicacion="2026-10-02",
        url_oficial="",
        doc_sha256=sello,
    )


@pytest.mark.parametrize(
    ("max_antes", "max_despues"),
    [(None, 5000), (120, None)],
    ids=["a-uno-mas-grueso", "desde-uno-mas-fino"],
)
async def test_volver_a_trocear_el_mismo_texto_no_deja_restos(
    settings: Settings, qdrant: QdrantClient, max_antes: int | None, max_despues: int | None
) -> None:
    """Regresión: ``--force`` sin cambios en el XML y con otros ``NORMARAG_CHUNK_*``.

    Los fragmentos del troceado anterior llevan el sello vigente (el XML es el
    mismo), así que el barrido por sello los dejaba: la búsqueda devolvía el
    artículo dos veces, troceado de las dos maneras.
    """
    antes = settings.model_copy(update={"chunk_max_chars": max_antes or settings.chunk_max_chars})
    despues = settings.model_copy(
        update={"chunk_max_chars": max_despues or settings.chunk_max_chars}
    )
    await _ingerir(antes, XML_V1)
    indexado = _puntos(qdrant, settings)
    esperado = _ids_esperados(despues, XML_V1)
    assert indexado.keys() - esperado, "la premisa: el troceado nuevo no reescribe algunos ids"

    informe = await _ingerir(despues, XML_V1, force=True)

    assert (informe.processed, informe.errors) == (1, 0)
    reindexado = _puntos(qdrant, settings)
    assert reindexado.keys() == esperado
    assert {p["doc_sha256"] for p in reindexado.values()} == {content_hash(XML_V1.decode())}
    assert [p["orden"] for _, p in _por_orden(reindexado)] == list(range(len(esperado)))


async def test_un_upsert_fallido_no_barre_nada(
    settings: Settings, qdrant: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Si un lote del upsert falla, no se borra ni un punto: el documento sigue entero."""
    await _ingerir(settings, XML_V1)
    v1 = _puntos(qdrant, settings)
    cortado = _CorteEnElUpsert(qdrant, n=2)
    monkeypatch.setattr("normarag.indexing.upsert.get_client", lambda settings: cortado)
    por_lotes = settings.model_copy(update={"embed_batch_size": 2})

    fallida = await _ingerir(por_lotes, XML_V2)  # la versión nueva, cortada en su 2.º lote

    assert (fallida.processed, fallida.errors) == (0, 1)
    assert cortado.llamadas.count("upsert") == 2
    assert "delete" not in cortado.llamadas
    restante = _puntos(qdrant, settings)
    assert restante.keys() == v1.keys(), "ningún punto de la versión anterior desaparece"

    # El reintento, ya sin fallos, deja solo la versión nueva.
    monkeypatch.setattr("normarag.indexing.upsert.get_client", lambda settings: qdrant)
    reintento = await _ingerir(por_lotes, XML_V2)
    assert reintento.processed == 1
    assert _puntos(qdrant, settings).keys() == {point_id_for_chunk(c) for c in CHUNK_IDS_V2}


def test_el_indexador_no_barre_tras_un_upsert_a_medias_ni_con_otro_sello(
    settings: Settings, qdrant: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """La guarda es del indexador: no depende de que el pipeline se salte el barrido."""
    normal = QdrantIndexer(settings, embedder=_EmbeddingsConstantes())
    _indexar(normal, _fragmentos("DOC", range(6)), "v1")
    assert normal.purge_stale_points("DOC", "v1") == 0
    cortado = _CorteEnElUpsert(qdrant, n=2)
    monkeypatch.setattr("normarag.indexing.upsert.get_client", lambda settings: cortado)
    indexer = QdrantIndexer(
        settings.model_copy(update={"embed_batch_size": 2}), embedder=_EmbeddingsConstantes()
    )

    with pytest.raises(ConnectionError):
        _indexar(indexer, _fragmentos("DOC", range(4)), "v2")  # el 2.º de dos lotes falla
    assert indexer.purge_stale_points("DOC", "v2") == 0
    _indexar(indexer, _fragmentos("DOC", range(2)), "v3")
    assert indexer.purge_stale_points("DOC", "otro-sello") == 0

    assert "delete" not in cortado.llamadas
    assert len(_puntos(qdrant, settings)) == 6


@pytest.mark.parametrize(
    ("lote", "antes", "despues", "llamadas_scroll", "llamadas_delete"),
    [(None, 2500, range(0, 2400, 2), 3, 2), (7, 50, range(0, 40, 2), 8, 5)],
    ids=["2500-con-el-lote-por-defecto", "50-con-lotes-de-7"],
)
def test_barrido_por_lotes_de_un_documento_grande(
    settings: Settings,
    qdrant: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
    lote: int | None,
    antes: int,
    despues: range,
    llamadas_scroll: int,
    llamadas_delete: int,
) -> None:
    """Ids por páginas y borrado por lotes de ids, sin un filtro ``has_id`` gigante."""
    if lote is not None:
        monkeypatch.setattr("normarag.indexing.upsert.LOTE_BARRIDO", lote)
    indexer = QdrantIndexer(
        settings.model_copy(update={"embed_batch_size": 500}), embedder=_EmbeddingsConstantes()
    )
    _indexar(indexer, _fragmentos("OTRO", range(3)), "x")
    indexer.purge_stale_points("OTRO", "x")
    _indexar(indexer, _fragmentos("GRANDE", range(antes)), "v1")
    assert indexer.purge_stale_points("GRANDE", "v1") == 0
    contado = _Contado(qdrant)
    indexer._client = contado  # type: ignore[assignment]

    _indexar(indexer, _fragmentos("GRANDE", despues), "v1")  # mismo sello: otro troceado
    borrados = indexer.purge_stale_points("GRANDE", "v1")

    assert borrados == antes - len(despues)
    # Primero el upsert entero; después los ids del documento y los borrados.
    upserts = -(-len(despues) // 500)
    assert contado.llamadas == (
        ["upsert"] * upserts + ["scroll"] * llamadas_scroll + ["delete"] * llamadas_delete
    )
    puntos = _puntos_de(qdrant, settings)
    assert {pid for pid, p in puntos.items() if p["doc_id"] == "GRANDE"} == {
        point_id_for_chunk(f"GRANDE#art-{n}#c0") for n in despues
    }
    assert sum(p["doc_id"] == "OTRO" for p in puntos.values()) == 3


def _puntos_de(cliente: QdrantClient, settings: Settings) -> dict[str, dict[str, Any]]:
    """Como ``_puntos``, para colecciones de más de mil puntos."""
    puntos: dict[str, dict[str, Any]] = {}
    siguiente: Any = None
    while True:
        lote, siguiente = cliente.scroll(
            settings.qdrant_collection,
            limit=1000,
            offset=siguiente,
            with_payload=["doc_id", "orden"],
            with_vectors=False,
        )
        puntos.update({str(p.id): dict(p.payload or {}) for p in lote})
        if siguiente is None:
            return puntos


def test_un_documento_local_que_deja_de_aportar_fragmentos_sale_del_indice(
    settings: Settings, qdrant: QdrantClient, tmp_path: Path, pdf_builder: Any
) -> None:
    """Regresión: con la misma huella, el barrido por sello dejaba sus puntos.

    Bajar ``NORMARAG_LOCAL_MAX_PAGES`` no cambia la huella (no cambia el texto
    extraído) pero rechaza el PDF: con ``--force``, el documento se rechaza y
    sus fragmentos, que llevan la huella vigente, seguían respondiendo.
    """
    buzon = tmp_path / "buzon"
    buzon.mkdir()
    (buzon / "convenio.pdf").write_bytes(
        pdf_builder(
            [
                ["Artículo 1. Objeto", "El presente convenio regula las condiciones de trabajo."],
                ["Artículo 2. Vigencia", "El convenio tendrá una vigencia de dos años."],
            ]
        )
    )
    primera = ingest_local_files([buzon], settings)
    assert primera.processed == 1
    assert _puntos(qdrant, settings)

    rechazo = ingest_local_files(
        [buzon], settings.model_copy(update={"local_max_pages": 1}), force=True
    )

    assert (rechazo.processed, rechazo.errors) == (0, 1)
    assert _puntos(qdrant, settings) == {}


# --- Renumerar ``orden`` en sitio: lo indexado antes de renumerar al deduplicar --


#: Valor de ``_documento`` para un fragmento sin la clave ``orden``.
_SIN_ORDEN = object()


class _Escrituras(_Contado):
    """Como ``_Contado``, y guarda las operaciones de cada ``batch_update_points``."""

    def __init__(self, cliente: QdrantClient) -> None:
        super().__init__(cliente)
        self.lotes: list[list[Any]] = []

    def batch_update_points(self, **kwargs: Any) -> Any:
        self.llamadas.append("batch_update_points")
        self.lotes.append(list(kwargs["update_operations"]))
        return self._cliente.batch_update_points(**kwargs)


class _Indices(_Escrituras):
    """Como ``_Escrituras``, y simula los índices de payload que el modo en memoria no tiene.

    ``create_payload_index`` anota el campo y el esquema pedidos (y, contra un
    Qdrant de verdad, lo crea de verdad); ``get_collection`` los lista en
    ``payload_schema`` como haría un servidor.
    """

    def __init__(self, cliente: QdrantClient) -> None:
        super().__init__(cliente)
        self.creados: list[tuple[str, Any]] = []

    def create_payload_index(self, **kwargs: Any) -> Any:
        self.llamadas.append("create_payload_index")
        self.creados.append((kwargs["field_name"], kwargs["field_schema"]))
        # En memoria no hace nada (y avisa, que con filterwarnings=error es una excepción).
        return self._cliente.create_payload_index(**kwargs) if QDRANT_TEST_URL else None

    def get_collection(self, *args: Any, **kwargs: Any) -> Any:
        self.llamadas.append("get_collection")
        info = self._cliente.get_collection(*args, **kwargs)
        esquema = dict(info.payload_schema or {})
        for campo, tipo in self.creados:
            esquema.setdefault(campo, models.PayloadIndexInfo(data_type=tipo, points=0))
        return info.model_copy(update={"payload_schema": esquema})


async def _ingerir_con_huecos(settings: Settings) -> None:
    """``XML_V1`` indexado con la deduplicación de antes: ``orden`` 0, 1, 2, 4, 6 y 7."""
    with pytest.MonkeyPatch.context() as parche:
        parche.setattr(pipeline, "deduplicate_chunks", _deduplicar_sin_renumerar)
        await _ingerir(settings, XML_V1)


def _completos(cliente: QdrantClient, settings: Settings) -> dict[str, tuple[dict[str, Any], Any]]:
    """Todos los puntos de la colección (id -> payload y vectores)."""
    puntos, siguiente = cliente.scroll(
        settings.qdrant_collection, limit=1000, with_payload=True, with_vectors=True
    )
    assert siguiente is None
    return {str(p.id): (dict(p.payload or {}), p.vector) for p in puntos}


def _sin_orden(puntos: dict[str, tuple[dict[str, Any], Any]]) -> dict[str, Any]:
    return {
        pid: ({k: v for k, v in payload.items() if k != "orden"}, vector)
        for pid, (payload, vector) in puntos.items()
    }


def _documento(
    cliente: QdrantClient, settings: Settings, doc_id: str, ordenes: list[Any]
) -> list[str]:
    """Puntos de ``doc_id`` con esos ``orden`` (``_SIN_ORDEN``: sin la clave). Sus ids."""
    ensure_collection(cliente, settings)
    puntos = []
    for i, orden in enumerate(ordenes):
        payload: dict[str, Any] = {
            "doc_id": doc_id,
            "parent_id": f"{doc_id}#art-{i % 3}",
            "texto": f"{doc_id} t{i}",
        }
        if orden is not _SIN_ORDEN:
            payload["orden"] = orden
        puntos.append(
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}-{i}")),
                vector={
                    "dense": [1.0, 0.0, 0.0, 0.0],
                    "sparse": models.SparseVector(indices=[0], values=[1.0]),
                },
                payload=payload,
            )
        )
    cliente.upsert(settings.qdrant_collection, points=puntos, wait=True)
    return [str(p.id) for p in puntos]


def _oraculo(cliente: QdrantClient, settings: Settings, doc_id: str) -> list[str]:
    """Ids de ``doc_id`` ordenados en memoria por la clave de la paginación."""
    puntos = _completos(cliente, settings)
    del_documento = [(pid, p) for pid, (p, _) in puntos.items() if p.get("doc_id") == doc_id]
    del_documento.sort(key=lambda item: clave_de_orden(item[1], item[0]))
    return [pid for pid, _ in del_documento]


async def test_renumerar_cierra_los_huecos_sin_mover_nada_y_solo_toca_orden(
    settings: Settings, qdrant: QdrantClient
) -> None:
    await _ingerir_con_huecos(settings)
    antes = _completos(qdrant, settings)
    orden_antes = [pid for pid, _ in _por_orden({pid: p for pid, (p, _) in antes.items()})]
    escrituras = _Escrituras(qdrant)

    informe = renumber_order(escrituras, settings.qdrant_collection, apply=True)

    assert informe.as_dict() == {
        "dry_run": False,
        "documents": 1,
        "points": 6,
        "documents_changed": 1,
        "points_changed": 3,
        "changes": {DOC_ID: 3},
        "missing_ids": [],
        # La ingesta creó el índice de ``orden``; el modo en memoria no tiene índices.
        "orden_index": "present" if QDRANT_TEST_URL else "missing",
    }
    despues = _completos(qdrant, settings)
    assert [pid for pid, _ in _por_orden({pid: p for pid, (p, _) in despues.items()})] == (
        orden_antes
    )
    assert [p["orden"] for _, p in _por_orden({pid: p for pid, (p, _) in despues.items()})] == (
        list(range(6))
    )
    # Ni el resto del payload ni los vectores cambian.
    assert _sin_orden(despues) == _sin_orden(antes)
    # Una operación por punto que cambia (los de orden 4, 6 y 7), de menor a mayor y en
    # un solo lote; los que ya estaban bien no se reescriben.
    (lote,) = escrituras.lotes
    assert [(op.set_payload.points, op.set_payload.payload) for op in lote] == [
        ([orden_antes[3]], {"orden": 3}),
        ([orden_antes[4]], {"orden": 4}),
        ([orden_antes[5]], {"orden": 5}),
    ]


async def test_renumerar_en_seco_no_cambia_nada(settings: Settings, qdrant: QdrantClient) -> None:
    await _ingerir_con_huecos(settings)
    antes = _completos(qdrant, settings)
    escrituras = _Escrituras(qdrant)

    informe = renumber_order(escrituras, settings.qdrant_collection)

    assert informe.dry_run is True
    assert (informe.documents_changed, informe.points_changed) == (1, 3)
    assert informe.changes == {DOC_ID: 3}
    assert escrituras.lotes == [] and "batch_update_points" not in escrituras.llamadas
    assert "create_payload_index" not in escrituras.llamadas, "en seco tampoco se crean índices"
    assert _completos(qdrant, settings) == antes


async def test_renumerar_con_apply_crea_el_indice_de_orden_si_falta(
    settings: Settings, qdrant: QdrantClient
) -> None:
    """Una colección de antes de que ``orden`` tuviera índice lo recibe con ``--apply``.

    En seco solo se comprueba (``orden_index: missing``); con ``--apply`` se
    crea al terminar de renumerar, con la definición de la ingesta (entero), y
    una segunda pasada lo encuentra (``present``) sin volver a crearlo.
    """
    await _ingerir_con_huecos(settings)
    if QDRANT_TEST_URL:  # la ingesta lo creó: se quita, como en una colección antigua
        qdrant.delete_payload_index(settings.qdrant_collection, "orden", wait=True)
        assert "orden" not in qdrant.get_collection(settings.qdrant_collection).payload_schema
    indices = _Indices(qdrant)

    en_seco = renumber_order(indices, settings.qdrant_collection)

    assert en_seco.orden_index == "missing"
    assert indices.creados == [] and "create_payload_index" not in indices.llamadas

    aplicado = renumber_order(indices, settings.qdrant_collection, apply=True)

    assert aplicado.orden_index == "created"
    assert aplicado.as_dict()["orden_index"] == "created"
    assert indices.creados == [("orden", models.PayloadSchemaType.INTEGER)]
    # Después de las escrituras: el índice se construye ya sobre los enteros.
    assert indices.llamadas.index("create_payload_index") > indices.llamadas.index(
        "batch_update_points"
    )
    if QDRANT_TEST_URL:
        esquema = qdrant.get_collection(settings.qdrant_collection).payload_schema["orden"]
        assert esquema.data_type == models.PayloadSchemaType.INTEGER
        assert int(esquema.points or 0) == len(TEXTOS_V1), "cubre todos los fragmentos"

    otra = renumber_order(indices, settings.qdrant_collection, apply=True)

    assert (otra.orden_index, otra.points_changed) == ("present", 0)
    assert len(indices.creados) == 1, "no se vuelve a crear"


async def test_renumerar_es_idempotente_y_no_toca_lo_ya_contiguo(
    settings: Settings, qdrant: QdrantClient
) -> None:
    await _ingerir_con_huecos(settings)
    renumber_order(qdrant, settings.qdrant_collection, apply=True)
    tras_la_primera = _completos(qdrant, settings)
    escrituras = _Escrituras(qdrant)

    segunda = renumber_order(escrituras, settings.qdrant_collection, apply=True)

    assert (segunda.documents, segunda.points) == (1, 6)
    assert (segunda.documents_changed, segunda.points_changed, segunda.changes) == (0, 0, {})
    assert escrituras.lotes == []
    assert _completos(qdrant, settings) == tras_la_primera
    # Lo que la ingesta ya numera sin huecos tampoco se toca.
    await _ingerir(settings, XML_V1, force=True)
    assert renumber_order(qdrant, settings.qdrant_collection, apply=True).points_changed == 0


@pytest.mark.parametrize("limit", [1, 2, 4])
async def test_tras_renumerar_la_paginacion_da_lo_mismo_con_menos_conteos(
    settings: Settings, qdrant: QdrantClient, limit: int
) -> None:
    await _ingerir_con_huecos(settings)
    antes, total_antes, conteos_antes = _recorrer(settings, qdrant, limit)

    renumber_order(qdrant, settings.qdrant_collection, apply=True)

    despues, total_despues, conteos_despues = _recorrer(settings, qdrant, limit)
    assert despues == antes
    assert total_despues == total_antes == len(TEXTOS_V1)
    assert conteos_despues <= 2 < conteos_antes


def test_renumerar_conserva_el_orden_de_la_paginacion_con_empates_y_anomalias(
    settings: Settings, qdrant: QdrantClient, caplog: pytest.LogCaptureFixture
) -> None:
    """Empates de ``orden`` por ``parent_id`` y por id; negativos, decimales, textos,
    booleanos, nulos y ausentes, donde los pone la paginación (los no numéricos, al final)."""
    ordenes = [3, 3, 3, 3, 0, 10, -2, None, _SIN_ORDEN, "texto", True, "7", 2.5, 3, 40]
    _documento(qdrant, settings, "DOC-E", ordenes)
    ajeno = _documento(qdrant, settings, "DOC-F", [0, 1, 2])
    esperado = _oraculo(qdrant, settings, "DOC-E")

    def en_el_indice_de_orden() -> int:
        """Puntos que recoge el índice entero de ``orden`` (solo en un Qdrant de verdad)."""
        esquema = qdrant.get_collection(settings.qdrant_collection).payload_schema["orden"]
        assert esquema.data_type == models.PayloadSchemaType.INTEGER
        return int(esquema.points or 0)

    if QDRANT_TEST_URL:  # el modo en memoria no tiene índices de payload
        assert en_el_indice_de_orden() == 9 + 3, "solo los enteros: 3, 3, 3, 3, 0, 10, -2, 3, 40"
    with caplog.at_level("WARNING", logger="normarag.retrieval.hybrid"):
        pagina = _retriever(settings, qdrant).get_document_page("DOC-E", limit=100)
    # La premisa: la paginación de antes da ese orden, desde el barrido de respaldo.
    assert [c.id for c in pagina.chunks] == esperado
    assert "barrido acotado" in caplog.text

    informe = renumber_order(qdrant, settings.qdrant_collection, apply=True)

    assert informe.changes == {"DOC-E": len(ordenes) - 1}  # solo el 0 ya era su posición
    puntos = _completos(qdrant, settings)
    nuevos = {pid: p["orden"] for pid, (p, _) in puntos.items() if p["doc_id"] == "DOC-E"}
    assert sorted(nuevos, key=nuevos.__getitem__) == esperado
    assert sorted(nuevos.values()) == list(range(len(ordenes)))
    assert all(type(valor) is int for valor in nuevos.values())
    assert [puntos[pid][0]["orden"] for pid in ajeno] == [0, 1, 2]
    if QDRANT_TEST_URL:
        assert en_el_indice_de_orden() == len(ordenes) + 3, "ahora, todos"
    caplog.clear()  # el aviso de orden anómalo de la premisa
    with caplog.at_level("WARNING", logger="normarag.retrieval.hybrid"):
        ids, total, conteos = _recorrer(settings, qdrant, 4, doc_id="DOC-E")
    assert ids == esperado and total == len(ordenes)
    assert conteos <= 2
    assert "barrido" not in caplog.text, "sin orden anómalo: ya no hace falta el barrido"


def test_ask_recompone_cada_articulo_en_el_orden_de_la_paginacion(
    settings: Settings, qdrant: QdrantClient
) -> None:
    """Con un ``orden`` anómalo, ``/ask`` y ``GET /documents/{doc_id}`` coinciden.

    Los dos caminos leen la misma clave (``indexing.orden``): el artículo que
    recibe el LLM lleva sus fragmentos en el orden en que los pagina la API,
    también con empates, no numéricos y ausentes, y ninguno revienta.
    """
    ordenes = [3, 3, 3, 3, 0, 10, -2, None, _SIN_ORDEN, "texto", True, "7", 2.5, 3, 40]
    _documento(qdrant, settings, "DOC-E", ordenes)
    pagina = _retriever(settings, qdrant).get_document_page("DOC-E", limit=100)
    assert len(pagina.chunks) == len(ordenes)
    por_articulo: dict[str, list[str]] = {}
    for chunk in pagina.chunks:
        por_articulo.setdefault(chunk.payload["parent_id"], []).append(chunk.payload["texto"])
    assert len(por_articulo) == 3

    # El primer fragmento de cada artículo (en el orden de la página) es el
    # «recuperado»; la expansión lo sustituye por el artículo entero.
    recuperados = [
        next(c for c in pagina.chunks if c.payload["parent_id"] == parent_id)
        for parent_id in por_articulo
    ]
    expandidos = expand_to_parents(
        [RetrievedChunk(id=c.id, score=1.0, payload=c.payload) for c in recuperados],
        qdrant,
        settings,
    )

    assert [c.payload["parent_id"] for c in expandidos] == list(por_articulo)
    for chunk in expandidos:
        assert chunk.payload["expandido"] is True
        assert chunk.payload["texto"].split("\n") == por_articulo[chunk.payload["parent_id"]]


async def test_renumerar_solo_los_documentos_pedidos(
    settings: Settings, qdrant: QdrantClient
) -> None:
    await _ingerir_con_huecos(settings)
    _documento(qdrant, settings, "DOC-F", [0, 5, 9])
    antes = _completos(qdrant, settings)

    informe = renumber_order(
        qdrant, settings.qdrant_collection, doc_ids=["DOC-F", " NO-EXISTE ", "DOC-F"], apply=True
    )

    assert (informe.documents, informe.points, informe.changes) == (1, 3, {"DOC-F": 2})
    assert informe.missing_ids == ["NO-EXISTE"]
    despues = _completos(qdrant, settings)
    assert {pid: v for pid, v in despues.items() if v[0]["doc_id"] == DOC_ID} == {
        pid: v for pid, v in antes.items() if v[0]["doc_id"] == DOC_ID
    }, "el documento que no se pidió conserva sus huecos"
    assert sorted(v[0]["orden"] for v in despues.values() if v[0]["doc_id"] == "DOC-F") == [
        0,
        1,
        2,
    ]


async def test_renumerar_lee_y_escribe_por_lotes(
    settings: Settings, qdrant: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(maintenance, "LOTE_LECTURA", 2)
    monkeypatch.setattr(maintenance, "LOTE_ESCRITURA", 2)
    await _ingerir_con_huecos(settings)
    orden_antes = [pid for pid, _ in _por_orden(_puntos(qdrant, settings))]
    escrituras = _Escrituras(qdrant)

    renumber_order(escrituras, settings.qdrant_collection, apply=True)

    # Tres páginas para listar los documentos y otras tres para leer el suyo.
    assert escrituras.llamadas.count("scroll") == 6
    assert [[(op.set_payload.points, op.set_payload.payload) for op in lote]
            for lote in escrituras.lotes] == [
        [([orden_antes[3]], {"orden": 3}), ([orden_antes[4]], {"orden": 4})],
        [([orden_antes[5]], {"orden": 5})],
    ]
