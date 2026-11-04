"""Gestión de la colección Qdrant: named vectors, índices de payload y cuantización.

Esquema de la colección:

* ``dense``: 1024d, distancia coseno (e5-large / BGE-M3), con cuantización
  escalar int8 opcional (``NORMARAG_QUANTIZATION_INT8=true``).
* ``sparse``: vector disperso con modificador IDF (recomendado con BM25).
* Índices de payload sobre los campos de filtrado habituales.

TODO(jairo): snapshots automáticos de la colección hacia el almacén S3 (backup/restore
programado) y ajuste fino de HNSW (m, ef_construct) medido con el golden set.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

from qdrant_client import QdrantClient, models

from normarag.config import Settings

logger = logging.getLogger("normarag.indexing.collection")

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

#: Campos de payload indexados para filtrar con eficiencia.
PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType] = {
    "fuente": models.PayloadSchemaType.KEYWORD,
    "tipo_norma": models.PayloadSchemaType.KEYWORD,
    "rango": models.PayloadSchemaType.KEYWORD,
    "doc_id": models.PayloadSchemaType.KEYWORD,
    "parent_id": models.PayloadSchemaType.KEYWORD,
    "fecha_publicacion": models.PayloadSchemaType.INTEGER,
    # Posición del fragmento en su documento: GET /documents/{doc_id} pagina y
    # cuenta con rangos de ``orden``. Una colección creada antes funciona igual
    # sin él (Qdrant filtra dentro del doc_id) y lo recibe en la siguiente
    # ingesta, porque ``ensure_collection`` crea los índices que falten, o con
    # ``--renumber-order --apply`` (``maintenance.renumber_order``).
    "orden": models.PayloadSchemaType.INTEGER,
    # Sella la versión del documento a la que pertenece cada punto (la huella
    # del registro). El barrido de restos de la ingesta ya no filtra por él: va
    # por ids (``QdrantIndexer.purge_stale_points``).
    "doc_sha256": models.PayloadSchemaType.KEYWORD,
}


def sparse_modifier(settings: Settings) -> models.Modifier:
    """Modificador del vector disperso, que depende del backend de embeddings.

    * ``fastembed`` produce pesos BM25 **sin** el factor IDF, que Qdrant debe
      aplicar en el servidor: ``Modifier.IDF``.
    * ``bge_m3`` produce ``lexical_weights`` que ya son pesos finales aprendidos;
      aplicarles IDF encima los distorsiona: ``Modifier.NONE``.

    El modificador se fija al **crear** la colección, así que cambiar de backend
    obliga a recrearla (no basta con re-embedir).
    """
    if settings.embedding_backend == "bge_m3":
        return models.Modifier.NONE
    return models.Modifier.IDF


def get_client(settings: Settings) -> QdrantClient:
    """Crea el cliente Qdrant (con API key solo si está configurada)."""
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=30,
    )


class CollectionSchemaMismatch(RuntimeError):
    """La colección existente no encaja con la configuración actual."""


def _verify_existing_schema(client: QdrantClient, settings: Settings) -> None:
    """Comprueba que la colección preexistente encaja con la configuración.

    Sin esta comprobación, cambiar ``dense_dim`` o el backend de embeddings sobre
    una colección ya creada fallaba mucho más tarde con un error opaco del upsert
    —o, peor, no fallaba y devolvía resultados basura, porque los dos backends
    escriben en espacios vectoriales distintos—.
    """
    info = client.get_collection(settings.qdrant_collection)
    vectors = info.config.params.vectors
    if isinstance(vectors, dict):
        dense_params = vectors.get(DENSE_VECTOR_NAME)
        if dense_params is not None and dense_params.size != settings.dense_dim:
            raise CollectionSchemaMismatch(
                f"La colección '{settings.qdrant_collection}' tiene vectores densos de "
                f"{dense_params.size}d y la configuración pide {settings.dense_dim}d. "
                "Recrea la colección o ajusta NORMARAG_DENSE_DIM."
            )

    sparse = info.config.params.sparse_vectors or {}
    existing = sparse.get(SPARSE_VECTOR_NAME)
    wanted = sparse_modifier(settings)
    current = getattr(existing, "modifier", None)
    if existing is not None and current is not None and current != wanted:
        raise CollectionSchemaMismatch(
            f"La colección '{settings.qdrant_collection}' se creó con modificador sparse "
            f"'{current}' y el backend '{settings.embedding_backend}' necesita '{wanted}'. "
            "El modificador se fija al crear la colección: hay que recrearla y reindexar."
        )


def ensure_collection(client: QdrantClient, settings: Settings) -> None:
    """Crea la colección y sus índices de payload si no existen (idempotente).

    Si ya existe, valida que su esquema encaje con la configuración actual en vez
    de dejar que la incompatibilidad aflore más tarde.
    """
    if not client.collection_exists(settings.qdrant_collection):
        quantization = None
        if settings.quantization_int8:
            quantization = models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(
                    type=models.ScalarType.INT8, quantile=0.99, always_ram=True
                )
            )
        modifier = sparse_modifier(settings)
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=settings.dense_dim,
                    distance=models.Distance.COSINE,
                    quantization_config=quantization,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(modifier=modifier)
            },
        )
        logger.info(
            "Colección '%s' creada (dense %dd cosine + sparse %s, int8=%s)",
            settings.qdrant_collection,
            settings.dense_dim,
            modifier,
            settings.quantization_int8,
        )
    else:
        _verify_existing_schema(client, settings)

    ensure_payload_indexes(client, settings.qdrant_collection)


def ensure_payload_indexes(
    client: QdrantClient, collection_name: str, fields: Iterable[str] | None = None
) -> None:
    """Crea los índices de payload de :data:`PAYLOAD_INDEXES` que falten (idempotente).

    ``fields`` limita la pasada a esos campos (uno que no esté en
    :data:`PAYLOAD_INDEXES` se ignora): es lo que usa ``--renumber-order
    --apply`` para asegurar solo el de ``orden``. Es la única definición de los
    índices; quien los necesite los crea desde aquí. Crear uno que ya existe no
    es un error en Qdrant, y cualquier otro fallo (dos procesos creándolo a la
    vez) se degrada a un log de depuración, como siempre hizo la ingesta.
    """
    for field_name, schema in PAYLOAD_INDEXES.items():
        if fields is not None and field_name not in fields:
            continue
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=schema,
            )
        except Exception:  # noqa: BLE001 - índice ya existente u otra carrera benigna
            logger.debug("Índice de payload '%s' ya existente", field_name)


def payload_index_exists(client: QdrantClient, collection_name: str, field_name: str) -> bool:
    """``True`` si la colección tiene un índice de payload sobre ``field_name``.

    Lo dice el ``payload_schema`` de la colección. El modo en memoria del
    cliente no tiene índices de payload (``create_payload_index`` no hace
    nada): ahí es siempre ``False``.
    """
    info = client.get_collection(collection_name)
    return field_name in (info.payload_schema or {})
