"""HybridRetriever.get_document_chunks contra un Qdrant en memoria (modo local)."""

from __future__ import annotations

import uuid

import pytest
from qdrant_client import QdrantClient, models

from normarag.config import Settings
from normarag.retrieval.hybrid import HybridRetriever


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
