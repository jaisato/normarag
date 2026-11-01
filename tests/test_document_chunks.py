"""HybridRetriever.get_document_page / get_document_chunks contra Qdrant.

Dos dobles: un Qdrant en memoria (modo local del cliente oficial) para la
ordenación y el payload reales, y un cliente falso que devuelve ``(lote,
next_offset)`` página a página para comprobar cómo se encadena el ``scroll``
(terminación, recorte por ``offset``/``limit``, tope y ``truncated``).
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from qdrant_client import QdrantClient, models

from normarag.config import Settings
from normarag.retrieval import hybrid
from normarag.retrieval.hybrid import DocumentPage, HybridRetriever


class _SinEmbeddings:
    """Embedder que no debe tocarse: la consulta por doc_id no los necesita."""

    def __getattr__(self, nombre: str):
        raise AssertionError(f"get_document_chunks usó el embedder ({nombre})")


@pytest.fixture()
def retriever() -> HybridRetriever:
    settings = Settings(_env_file=None)
    client = QdrantClient(":memory:")
    client.create_collection(
        settings.qdrant_collection,
        vectors_config={"v": models.VectorParams(size=2, distance=models.Distance.COSINE)},
    )
    puntos = []
    # 600 fragmentos del mismo documento (más de dos lotes de scroll), insertados
    # en orden inverso, más uno de otro documento y uno con «orden» corrupto.
    for orden in reversed(range(600)):
        puntos.append(
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"doc-a-{orden}")),
                vector={"v": [1.0, 0.0]},
                payload={"doc_id": "DOC-A", "orden": orden, "texto": f"fragmento {orden}"},
            )
        )
    puntos.append(
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, "doc-a-corrupto")),
            vector={"v": [1.0, 0.0]},
            payload={"doc_id": "DOC-A", "orden": "no-numero", "texto": "corrupto"},
        )
    )
    puntos.append(
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, "doc-b-0")),
            vector={"v": [0.0, 1.0]},
            payload={"doc_id": "DOC-B", "orden": 0, "texto": "otro"},
        )
    )
    client.upsert(settings.qdrant_collection, points=puntos)
    return HybridRetriever(
        settings, client=client, embedder=_SinEmbeddings(), reranker=object()  # type: ignore[arg-type]
    )


def test_pagina_ordenada_con_payload_completo(retriever: HybridRetriever) -> None:
    pagina = retriever.get_document_chunks("DOC-A", limit=3, offset=298)
    assert [c.payload["orden"] for c in pagina] == [298, 299, 300]
    assert pagina[0].payload["texto"] == "fragmento 298"


def test_orden_corrupto_va_al_final_sin_romper(retriever: HybridRetriever) -> None:
    ultimos = retriever.get_document_chunks("DOC-A", limit=10, offset=599)
    assert [c.payload["texto"] for c in ultimos] == ["fragmento 599", "corrupto"]


def test_fuera_de_rango_y_documento_inexistente(retriever: HybridRetriever) -> None:
    assert retriever.get_document_chunks("DOC-A", limit=10, offset=601) == []
    assert retriever.get_document_chunks("NO-EXISTE") == []
    assert [c.payload["texto"] for c in retriever.get_document_chunks("DOC-B")] == ["otro"]


def test_pagina_vacia_conserva_cabecera_y_documento_inexistente_no(
    retriever: HybridRetriever,
) -> None:
    fuera = retriever.get_document_page("DOC-A", limit=10, offset=601)
    assert fuera.chunks == []
    assert fuera.truncated is False
    assert fuera.cabecera is not None
    assert fuera.cabecera["doc_id"] == "DOC-A"
    assert retriever.get_document_page("NO-EXISTE").cabecera is None


def test_tope_de_fragmentos_en_memoria(retriever: HybridRetriever, monkeypatch) -> None:
    monkeypatch.setattr(hybrid, "MAX_FRAGMENTOS_DOCUMENTO", 400)
    pagina = retriever.get_document_page("DOC-A", limit=500)
    assert pagina.truncated is True
    assert len(pagina.chunks) == 400
    # El documento pequeño no llega al tope: no se marca.
    assert retriever.get_document_page("DOC-B").truncated is False


class _QdrantFalso:
    """Cliente Qdrant mínimo: ``scroll`` paginado por índice y ``retrieve`` por id.

    Guarda los puntos en el orden de almacenamiento (no el de ``orden``), como
    los devuelve el ``scroll`` real, y anota cada llamada para que los tests
    comprueben cuántas páginas se piden y con qué payload.
    """

    def __init__(self, puntos: list[tuple[str, dict[str, Any]]]) -> None:
        self._puntos = puntos
        self.scrolls: list[dict[str, Any]] = []
        self.retrieves: list[list[str]] = []

    def scroll(
        self,
        *,
        collection_name: str,
        scroll_filter: Any,
        limit: int,
        offset: Any,
        with_payload: Any,
        with_vectors: bool,
    ) -> tuple[list[Any], int | None]:
        assert with_vectors is False
        doc_id = scroll_filter.must[0].match.value
        incluir = list(with_payload.include)
        self.scrolls.append({"limit": limit, "offset": offset, "include": incluir})
        del_documento = [(pid, p) for pid, p in self._puntos if p.get("doc_id") == doc_id]
        inicio = offset or 0
        pagina = del_documento[inicio : inicio + limit]
        registros = [
            SimpleNamespace(id=pid, payload={k: v for k, v in p.items() if k in incluir})
            for pid, p in pagina
        ]
        siguiente = inicio + limit if inicio + limit < len(del_documento) else None
        return registros, siguiente

    def retrieve(
        self, *, collection_name: str, ids: list[str], with_payload: bool, with_vectors: bool
    ) -> list[Any]:
        self.retrieves.append(list(ids))
        por_id = dict(self._puntos)
        # Qdrant no garantiza el orden pedido: se devuelve al revés a propósito.
        return [SimpleNamespace(id=pid, payload=dict(por_id[pid])) for pid in reversed(ids)]


@pytest.fixture()
def retriever_falso(monkeypatch) -> tuple[HybridRetriever, _QdrantFalso]:
    monkeypatch.setattr(hybrid, "_LOTE_SCROLL", 3)
    # Siete fragmentos de DOC guardados desordenados, más uno de otro documento.
    puntos: list[tuple[str, dict[str, Any]]] = [
        (
            f"p{orden}",
            {
                "doc_id": "DOC",
                "orden": orden,
                "parent_id": f"DOC#art-{orden}",
                "texto": f"fragmento {orden}",
                "titulo_norma": "Ley X",
            },
        )
        for orden in (4, 1, 6, 0, 3, 5, 2)
    ]
    puntos.append(("ajeno", {"doc_id": "OTRO", "orden": 0, "texto": "de otro documento"}))
    cliente = _QdrantFalso(puntos)
    retriever = HybridRetriever(
        Settings(_env_file=None),
        client=cliente,
        embedder=_SinEmbeddings(),
        reranker=object(),  # type: ignore[arg-type]
    )
    return retriever, cliente


def test_scroll_falso_termina_y_ordena(retriever_falso) -> None:
    retriever, cliente = retriever_falso
    pagina = retriever.get_document_page("DOC", limit=10)
    assert [c.payload["orden"] for c in pagina.chunks] == [0, 1, 2, 3, 4, 5, 6]
    assert pagina.chunks[0].payload["texto"] == "fragmento 0"  # payload completo, de retrieve
    assert pagina.truncated is False
    assert pagina.cabecera == pagina.chunks[0].payload
    # Siete puntos en lotes de tres: tres scrolls encadenados por next_offset y parada.
    assert [s["offset"] for s in cliente.scrolls] == [None, 3, 6]
    assert [s["limit"] for s in cliente.scrolls] == [3, 3, 3]
    assert all(s["include"] == ["orden", "parent_id"] for s in cliente.scrolls)
    assert cliente.retrieves == [["p0", "p1", "p2", "p3", "p4", "p5", "p6"]]


def test_scroll_falso_recorta_offset_y_limit(retriever_falso) -> None:
    retriever, cliente = retriever_falso
    pagina = retriever.get_document_page("DOC", limit=2, offset=3)
    assert [c.payload["orden"] for c in pagina.chunks] == [3, 4]
    assert cliente.retrieves == [["p3", "p4"]]  # solo la página pasa por retrieve

    fuera = retriever.get_document_page("DOC", limit=2, offset=7)
    assert fuera.chunks == []
    assert fuera.cabecera is not None
    assert fuera.cabecera["doc_id"] == "DOC"
    assert cliente.retrieves[-1] == ["p0"]  # la cabecera sale del primer fragmento

    assert retriever.get_document_page("NADA") == DocumentPage()
    assert len(cliente.retrieves) == 2  # un documento sin puntos no llega a retrieve
    assert retriever.get_document_chunks("DOC", limit=1, offset=6)[0].payload["orden"] == 6


def test_scroll_falso_respeta_el_tope_y_marca_truncated(retriever_falso, monkeypatch) -> None:
    retriever, cliente = retriever_falso
    monkeypatch.setattr(hybrid, "MAX_FRAGMENTOS_DOCUMENTO", 5)
    pagina = retriever.get_document_page("DOC", limit=10)
    assert pagina.truncated is True
    # Los cinco primeros en orden de almacenamiento (4, 1, 6, 0, 3), ya ordenados.
    assert [c.payload["orden"] for c in pagina.chunks] == [0, 1, 3, 4, 6]
    # Dos scrolls: tres puntos y los dos que faltaban hasta el tope; nada más allá.
    assert [s["limit"] for s in cliente.scrolls] == [3, 2]

    # Con el tope igual al tamaño del documento no hay truncamiento ni lectura de más.
    cliente.scrolls.clear()
    monkeypatch.setattr(hybrid, "MAX_FRAGMENTOS_DOCUMENTO", 7)
    assert retriever.get_document_page("DOC", limit=10).truncated is False
    assert [s["limit"] for s in cliente.scrolls] == [3, 3, 1]
