"""HybridRetriever.get_document_page / get_document_chunks contra Qdrant.

Dos dobles: un Qdrant en memoria (modo local del cliente oficial), con la
semántica real de filtros, ``count`` y payload, y un cliente falso con la misma
semántica para los filtros que se usan (``doc_id`` y rangos de ``orden``). Los
dos se envuelven en ``_Medido``, que anota las llamadas y los puntos que
devuelven: así se comprueba que una página cuesta lo mismo esté donde esté del
documento, sin leerlo entero. El oráculo es la ordenación completa en memoria
de antes: (``orden``, ``parent_id``, id), con los ``orden`` ausentes o no
numéricos al final.
"""

from __future__ import annotations

import logging
import random
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from qdrant_client import QdrantClient, models

from normarag.config import Settings
from normarag.indexing.collection import PAYLOAD_INDEXES, ensure_collection
from normarag.retrieval import hybrid
from normarag.retrieval.hybrid import DocumentPage, HybridRetriever

#: ``orden`` de DOC-H: los huecos que dejaba la deduplicación antes de renumerar
#: (un tramo largo y valores sueltos), que conservan los documentos ya indexados.
_ORDENES_CON_HUECOS = [v for v in range(400) if not 50 <= v < 170 and v not in (230, 231, 300)]
#: Clave de orden de los fragmentos sin ``orden`` numérico en el oráculo.
_AL_FINAL = 2**62
#: Valor de ``_documento`` para un fragmento sin la clave ``orden``.
_SIN_ORDEN = object()


class _SinEmbeddings:
    """Embedder que no debe tocarse: la consulta por doc_id no los necesita."""

    def __getattr__(self, nombre: str):
        raise AssertionError(f"get_document_chunks usó el embedder ({nombre})")


def _retriever(client: Any) -> HybridRetriever:
    return HybridRetriever(
        Settings(_env_file=None),
        client=client,
        embedder=_SinEmbeddings(),
        reranker=object(),  # type: ignore[arg-type]
    )


def _clave_referencia(punto_id: str, payload: dict[str, Any]) -> tuple[int, str, str]:
    """La ordenación de referencia: el ``orden`` como entero; sin número, al final."""
    valor = payload.get("orden")
    try:
        orden = _AL_FINAL if isinstance(valor, bool) else int(valor)
    except (TypeError, ValueError):
        orden = _AL_FINAL
    return (orden, str(payload.get("parent_id", "")), punto_id)


def _oraculo(puntos: list[tuple[str, dict[str, Any]]], doc_id: str = "DOC") -> list[str]:
    """Ids de ``doc_id`` en el orden del documento, ordenando todo en memoria."""
    del_documento = [(pid, p) for pid, p in puntos if p.get("doc_id") == doc_id]
    return [pid for pid, _ in sorted(del_documento, key=lambda item: _clave_referencia(*item))]


class _Medido:
    """Envoltorio de un cliente Qdrant que anota las llamadas y los puntos devueltos."""

    def __init__(self, cliente: Any) -> None:
        self._cliente = cliente
        self.llamadas: list[str] = []
        self.puntos = 0

    def reiniciar(self) -> None:
        self.llamadas.clear()
        self.puntos = 0

    def count(self, **kwargs: Any) -> Any:
        self.llamadas.append("count")
        return self._cliente.count(**kwargs)

    def scroll(self, **kwargs: Any) -> Any:
        self.llamadas.append("scroll")
        lote, siguiente = self._cliente.scroll(**kwargs)
        self.puntos += len(lote)
        return lote, siguiente

    def retrieve(self, **kwargs: Any) -> Any:
        self.llamadas.append("retrieve")
        puntos = self._cliente.retrieve(**kwargs)
        self.puntos += len(puntos)
        return puntos


# --- Qdrant en memoria ----------------------------------------------------------


@pytest.fixture()
def cliente_memoria() -> QdrantClient:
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
    for orden in reversed(_ORDENES_CON_HUECOS):
        puntos.append(
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"doc-h-{orden}")),
                vector={"v": [0.0, 1.0]},
                payload={"doc_id": "DOC-H", "orden": orden, "texto": f"h{orden}"},
            )
        )
    client.upsert(settings.qdrant_collection, points=puntos)
    return client


@pytest.fixture()
def retriever(cliente_memoria: QdrantClient) -> HybridRetriever:
    return _retriever(cliente_memoria)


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
    assert (fuera.total, fuera.truncated) == (601, False)
    assert fuera.cabecera is not None
    assert fuera.cabecera["texto"] == "fragmento 0"  # el primer fragmento del documento
    assert retriever.get_document_page("NO-EXISTE") == DocumentPage()


def test_pagina_mas_alla_del_tope_en_memoria(
    cliente_memoria: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """El tope ya no limita la paginación: la página sale entera, en orden y sola."""
    monkeypatch.setattr(hybrid, "MAX_FRAGMENTOS_DOCUMENTO", 50)
    medido = _Medido(cliente_memoria)
    pagina = _retriever(medido).get_document_page("DOC-A", limit=5, offset=450)
    assert [c.payload["orden"] for c in pagina.chunks] == [450, 451, 452, 453, 454]
    assert (pagina.total, pagina.truncated) == (601, False)
    # Lo único que viaja: la clave del fragmento corrupto (la cola) y la página.
    assert medido.puntos == 1 + 5

    final = _retriever(cliente_memoria).get_document_page("DOC-A", limit=5, offset=598)
    assert [c.payload["texto"] for c in final.chunks] == [
        "fragmento 598",
        "fragmento 599",
        "corrupto",
    ]
    assert final.truncated is False


def test_huecos_de_la_deduplicacion_en_memoria(cliente_memoria: QdrantClient) -> None:
    """Con huecos en ``orden``, la posición ya no es el valor: las páginas siguen exactas."""
    referencia = [f"h{v}" for v in _ORDENES_CON_HUECOS]
    medido = _Medido(cliente_memoria)
    retriever = _retriever(medido)
    for offset in (0, 45, 49, 50, 51, 60, 108, 110, 175, 178, 270, len(referencia) - 1):
        medido.reiniciar()
        pagina = retriever.get_document_page("DOC-H", limit=7, offset=offset)
        assert [c.payload["texto"] for c in pagina.chunks] == referencia[offset : offset + 7]
        assert (pagina.total, pagina.truncated) == (len(referencia), False)
        assert medido.puntos <= 2 * 7 + 2  # la página (dos veces si tiene un hueco dentro)


# --- Cliente falso --------------------------------------------------------------


class _QdrantFalso:
    """Qdrant mínimo con la semántica que usa ``get_document_page``.

    ``scroll`` en el orden de almacenamiento (el real no ordena por payload) con
    ``offset`` por índice, ``count`` exacto y ``retrieve``, que devuelve al
    revés a propósito (Qdrant no garantiza el orden pedido). Los filtros admiten
    ``match`` y ``range`` en ``must`` y ``must_not``; un rango solo casa con
    números (ni texto, ni booleanos, ni nulos), como en Qdrant.
    """

    def __init__(self, puntos: list[tuple[str, dict[str, Any]]]) -> None:
        self.puntos = puntos

    @staticmethod
    def _cumple(payload: dict[str, Any], condicion: Any) -> bool:
        valor = payload.get(condicion.key)
        if condicion.match is not None:
            return bool(valor == condicion.match.value)
        rango = condicion.range
        assert rango.gt is None and rango.lte is None, "solo se esperan gte/lt"
        if isinstance(valor, bool) or not isinstance(valor, int | float):
            return False
        return (rango.gte is None or valor >= rango.gte) and (rango.lt is None or valor < rango.lt)

    def _filtrar(self, filtro: Any) -> list[tuple[str, dict[str, Any]]]:
        return [
            (pid, payload)
            for pid, payload in self.puntos
            if all(self._cumple(payload, c) for c in filtro.must or [])
            and not any(self._cumple(payload, c) for c in filtro.must_not or [])
        ]

    def count(self, *, collection_name: str, count_filter: Any, exact: bool) -> Any:
        assert exact is True
        return SimpleNamespace(count=len(self._filtrar(count_filter)))

    def scroll(
        self,
        *,
        collection_name: str,
        scroll_filter: Any,
        limit: int,
        with_payload: Any,
        with_vectors: bool,
        offset: int | None = None,
    ) -> tuple[list[Any], int | None]:
        assert with_vectors is False
        candidatos = self._filtrar(scroll_filter)
        inicio = offset or 0
        incluir = None if with_payload is True else set(with_payload.include)
        lote = [
            SimpleNamespace(
                id=pid,
                payload={k: v for k, v in p.items() if incluir is None or k in incluir},
            )
            for pid, p in candidatos[inicio : inicio + limit]
        ]
        siguiente = inicio + limit if inicio + limit < len(candidatos) else None
        return lote, siguiente

    def retrieve(
        self, *, collection_name: str, ids: list[str], with_payload: bool, with_vectors: bool
    ) -> list[Any]:
        por_id = dict(self.puntos)
        return [
            SimpleNamespace(id=pid, payload=dict(por_id[pid]))
            for pid in reversed(ids)
            if pid in por_id
        ]


def _documento(ordenes: list[Any], doc_id: str = "DOC") -> list[tuple[str, dict[str, Any]]]:
    """Puntos de ``doc_id`` con esos ``orden`` (``_SIN_ORDEN``: sin la clave), más uno ajeno.

    Se guardan barajados (con semilla): el ``scroll`` devuelve el orden de
    almacenamiento, no el de ``orden``. Cada uno lleva su ``parent_id``, que es
    el desempate de los valores repetidos.
    """
    puntos: list[tuple[str, dict[str, Any]]] = [
        ("ajeno", {"doc_id": "OTRO", "orden": 0, "texto": "de otro documento"})
    ]
    for i, orden in enumerate(ordenes):
        payload: dict[str, Any] = {
            "doc_id": doc_id,
            "parent_id": f"{doc_id}#art-{i:04d}",
            "texto": f"t{i}",
            "titulo_norma": "Ley X",
        }
        if orden is not _SIN_ORDEN:
            payload["orden"] = orden
        puntos.append((f"p{i:04d}", payload))
    random.Random(7).shuffle(puntos)
    return puntos


@pytest.fixture()
def tope_pequeno(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tope de seguridad muy por debajo del tamaño de los documentos de prueba."""
    monkeypatch.setattr(hybrid, "MAX_FRAGMENTOS_DOCUMENTO", 50)


@pytest.mark.usefixtures("tope_pequeno")
def test_pagina_sin_huecos_cuesta_solo_la_pagina() -> None:
    puntos = _documento(list(range(1000)))
    medido = _Medido(_QdrantFalso(puntos))
    pagina = _retriever(medido).get_document_page("DOC", limit=7, offset=700)
    assert [c.id for c in pagina.chunks] == _oraculo(puntos)[700:707]
    assert [c.payload["orden"] for c in pagina.chunks] == list(range(700, 707))
    assert (pagina.total, pagina.truncated) == (1000, False)
    # Conteo del documento, cola (vacía), conteo del borde y la página: 7 puntos.
    assert medido.llamadas == ["count", "scroll", "count", "scroll"]
    assert medido.puntos == 7


@pytest.mark.usefixtures("tope_pequeno")
@pytest.mark.parametrize("limit", [1, 7, 50])
def test_huecos_de_la_deduplicacion(limit: int, caplog: pytest.LogCaptureFixture) -> None:
    """Huecos de cientos de valores: páginas exactas, acotadas y sin recurrir al barrido."""
    ordenes = [v for v in range(1300) if not 100 <= v < 700 and v not in (750, 751, 900)]
    puntos = _documento(ordenes)
    referencia = _oraculo(puntos)
    medido = _Medido(_QdrantFalso(puntos))
    retriever = _retriever(medido)
    with caplog.at_level(logging.WARNING, logger="normarag.retrieval.hybrid"):
        for offset in [*range(0, len(referencia) + limit, 37), 99, 100, 101, 148, 149, 150]:
            medido.reiniciar()
            pagina = retriever.get_document_page("DOC", limit=limit, offset=offset)
            assert [c.id for c in pagina.chunks] == referencia[offset : offset + limit]
            assert (pagina.total, pagina.truncated) == (len(referencia), False)
            assert medido.puntos <= 2 * limit + 2
            # Conteos de galope y bisección: crecen con el logaritmo del hueco, no
            # con el documento (697 fragmentos y un hueco de 600 valores).
            assert len(medido.llamadas) <= 50
    assert "barrido" not in caplog.text


@pytest.mark.usefixtures("tope_pequeno")
def test_cola_sin_orden_numerico_al_final() -> None:
    puntos = _documento([*range(20), _SIN_ORDEN, None, "texto", True])
    referencia = _oraculo(puntos)
    assert referencia[:20] == [f"p{i:04d}" for i in range(20)]
    retriever = _retriever(_QdrantFalso(puntos))
    for offset in range(26):
        for limit in (1, 3, 30):
            pagina = retriever.get_document_page("DOC", limit=limit, offset=offset)
            assert [c.id for c in pagina.chunks] == referencia[offset : offset + limit]
            assert (pagina.total, pagina.truncated) == (24, False)
            assert pagina.cabecera is not None


@pytest.mark.parametrize(
    "ordenes",
    [
        pytest.param([*range(30), -1], id="negativo"),
        pytest.param([*range(30), "5"], id="numero-en-texto"),
        pytest.param([0, 1, 2, 3, 3, *range(4, 30)], id="repetido"),
        pytest.param([0, 1, 2.5, 2, *range(3, 30)], id="decimal"),
    ],
)
def test_orden_anomalo_sale_exacto_del_barrido(
    ordenes: list[Any], caplog: pytest.LogCaptureFixture
) -> None:
    """Lo que los rangos no pueden expresar sale del barrido, con el resultado de siempre."""
    puntos = _documento(ordenes)
    referencia = _oraculo(puntos)
    retriever = _retriever(_QdrantFalso(puntos))
    with caplog.at_level(logging.WARNING, logger="normarag.retrieval.hybrid"):
        for offset in range(len(referencia) + 2):
            pagina = retriever.get_document_page("DOC", limit=4, offset=offset)
            assert [c.id for c in pagina.chunks] == referencia[offset : offset + 4]
            assert (pagina.total, pagina.truncated) == (len(referencia), False)
    assert "barrido acotado" in caplog.text


def test_cola_mayor_que_el_tope_sale_del_barrido_truncada(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hybrid, "MAX_FRAGMENTOS_DOCUMENTO", 3)
    puntos = _documento([*range(10), *[_SIN_ORDEN] * 5])
    pagina = _retriever(_QdrantFalso(puntos)).get_document_page("DOC", limit=20)
    assert pagina.truncated is True
    assert pagina.total == 15
    assert len(pagina.chunks) == 3


def test_documento_sin_ningun_orden_numerico() -> None:
    """Sin bloque numérico, todo es cola: páginas por clave y cabecera de su primero."""
    puntos = _documento([_SIN_ORDEN, "a", None, _SIN_ORDEN])
    referencia = _oraculo(puntos)
    retriever = _retriever(_QdrantFalso(puntos))
    assert [c.id for c in retriever.get_document_page("DOC", limit=3).chunks] == referencia[:3]
    fuera = retriever.get_document_page("DOC", limit=3, offset=4)
    assert fuera.chunks == []
    assert fuera.total == 4
    assert fuera.cabecera is not None
    assert fuera.cabecera["parent_id"] == "DOC#art-0000"  # el primero por la clave de orden


def test_borde_que_agota_los_conteos_sale_del_barrido(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(hybrid, "_MAX_CONTEOS_BORDE", 2)
    puntos = _documento([v for v in range(300) if not 10 <= v < 250])
    referencia = _oraculo(puntos)
    with caplog.at_level(logging.WARNING, logger="normarag.retrieval.hybrid"):
        pagina = _retriever(_QdrantFalso(puntos)).get_document_page("DOC", limit=5, offset=8)
    assert [c.id for c in pagina.chunks] == referencia[8:13]
    assert pagina.truncated is False
    assert "demasiados conteos" in caplog.text


def test_documento_inexistente_cuesta_un_conteo() -> None:
    medido = _Medido(_QdrantFalso(_documento([0, 1])))
    assert _retriever(medido).get_document_page("NADA") == DocumentPage()
    assert medido.llamadas == ["count"]


def test_pagina_vacia_trae_la_cabecera_del_primer_fragmento() -> None:
    puntos = _documento(list(range(12)))
    medido = _Medido(_QdrantFalso(puntos))
    fuera = _retriever(medido).get_document_page("DOC", limit=5, offset=12)
    assert fuera.chunks == []
    assert fuera.total == 12
    assert fuera.cabecera is not None
    assert fuera.cabecera["orden"] == 0
    assert medido.puntos == 1  # solo el fragmento de la cabecera


def test_ensure_collection_anade_el_indice_de_orden_a_una_coleccion_existente() -> None:
    """Una colección ya desplegada recibe el índice de ``orden`` en la siguiente ingesta."""
    parametros = SimpleNamespace(vectors={}, sparse_vectors={})

    class Cliente:
        def __init__(self) -> None:
            self.indices: list[tuple[str, Any]] = []

        def collection_exists(self, nombre: str) -> bool:
            return True

        def get_collection(self, nombre: str) -> Any:
            return SimpleNamespace(config=SimpleNamespace(params=parametros))

        def create_payload_index(
            self, *, collection_name: str, field_name: str, field_schema: Any
        ) -> None:
            self.indices.append((field_name, field_schema))

    cliente = Cliente()
    ensure_collection(cliente, Settings(_env_file=None))  # type: ignore[arg-type]
    assert ("orden", models.PayloadSchemaType.INTEGER) in cliente.indices
    assert PAYLOAD_INDEXES["orden"] == models.PayloadSchemaType.INTEGER
