"""Tests de la API FastAPI con retriever/generador/ingestor mockeados.

Se usa ``dependency_overrides`` (patrón oficial de FastAPI): la suite no
necesita Qdrant, ni LLM, ni Redis.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest
from fastapi.testclient import TestClient

from normarag.api.app import create_app
from normarag.api.deps import get_generator, get_ingest_runner, get_retriever
from normarag.config import Settings, get_settings
from normarag.generation.prompts import NO_EVIDENCE_ANSWER
from normarag.retrieval.hybrid import DocumentPage, RetrievedChunk

ANSWER = "El plazo máximo para resolver es de tres meses [BOE-A-2015-10565, art. 21]."


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        id="11111111-1111-5111-8111-111111111111",
        score=0.91,
        payload={
            "texto": "Norma: Ley 39/2015... El plazo máximo será de tres meses.",
            "doc_id": "BOE-A-2015-10565",
            "parent_id": "BOE-A-2015-10565#art-21",
            "articulo": "Artículo 21",
            "titulo_norma": "Ley 39/2015, de 1 de octubre",
            "url_oficial": "https://www.boe.es/diario_boe/txt.php?id=BOE-A-2015-10565",
            "fecha_publicacion_iso": "2015-10-02",
            "fuente": "boe",
        },
    )


class FakeRetriever:
    def __init__(
        self, chunks: list[RetrievedChunk] | None = None, *, reranked: bool = True
    ) -> None:
        self.chunks = chunks if chunks is not None else [_chunk()]
        self.calls: list[str] = []
        self.reranked = reranked
        # El doble antes descartaba top_k y filters, así que su paso a través de
        # la API no lo verificaba nadie.
        self.last_top_k: int | None = None
        self.last_filters = None
        self.last_expand_parents: bool | None = None
        # Lo que el retriever real señala cuando el documento supera el tope de
        # fragmentos por petición; la API debe propagarlo tal cual.
        self.truncated = False

    def search(self, query, *, top_k=None, filters=None, expand_parents=False):
        self.calls.append(query)
        self.last_top_k = top_k
        self.last_filters = filters
        self.last_expand_parents = expand_parents
        return list(self.chunks), self.reranked

    def get_document_page(self, doc_id: str, *, limit: int = 100, offset: int = 0) -> DocumentPage:
        """Doble de la capa de API: la ordenación y el tope reales se prueban en
        tests/test_document_chunks.py contra el scroll de Qdrant."""
        matched = sorted(
            (c for c in self.chunks if c.payload.get("doc_id") == doc_id),
            key=lambda c: int(c.payload.get("orden", 0)),
        )
        return DocumentPage(
            chunks=matched[offset : offset + limit],
            truncated=self.truncated,
            cabecera=matched[0].payload if matched else None,
            total=len(matched),
        )


class FakeGenerator:
    def answer(self, question, chunks) -> str:
        return ANSWER

    async def stream_answer(self, question, chunks) -> AsyncIterator[str]:
        for token in ["El plazo ", "es de tres meses ", "[BOE-A-2015-10565, art. 21]."]:
            yield token


class FakeIngestRunner:
    def __init__(self) -> None:
        self.ran: list[tuple] = []
        self.enqueued: list[tuple] = []

    def run(self, source, date_iso, query, max_docs) -> None:
        self.ran.append((source, date_iso, query, max_docs))

    def enqueue(self, source, date_iso, query, max_docs) -> str:
        self.enqueued.append((source, date_iso, query, max_docs))
        return "job-42"


@pytest.fixture()
def settings() -> Settings:
    return Settings(_env_file=None, admin_api_key="clave-test", min_score_threshold=0.0)


@pytest.fixture()
def api(settings: Settings):
    """App con dobles inyectados. Devuelve (client, retriever, runner)."""
    app = create_app()
    retriever = FakeRetriever()
    runner = FakeIngestRunner()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever] = lambda: retriever
    app.dependency_overrides[get_generator] = lambda: FakeGenerator()
    app.dependency_overrides[get_ingest_runner] = lambda: runner
    with TestClient(app) as client:
        yield client, retriever, runner


def test_health(api) -> None:
    client, _, _ = api
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "normarag"


def test_search_devuelve_chunks_y_scores(api) -> None:
    client, retriever, _ = api
    response = client.post("/search", json={"query": "plazo para resolver", "top_k": 5})
    assert response.status_code == 200
    body = response.json()
    assert body["reranked"] is True
    assert len(body["chunks"]) == 1
    chunk = body["chunks"][0]
    assert chunk["doc_id"] == "BOE-A-2015-10565"
    assert chunk["score"] == pytest.approx(0.91)
    assert retriever.calls == ["plazo para resolver"]


def test_search_valida_query_corta(api) -> None:
    client, _, _ = api
    response = client.post("/search", json={"query": "ab"})
    assert response.status_code == 422


def test_ask_fundamentada_con_citas(api) -> None:
    client, _, _ = api
    response = client.post("/ask", json={"question": "¿Cuál es el plazo máximo para resolver?"})
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is True
    assert body["answer"] == ANSWER
    assert body["citations"] == [
        {
            "doc_id": "BOE-A-2015-10565",
            "articulo": "21",
            "url_oficial": "https://www.boe.es/diario_boe/txt.php?id=BOE-A-2015-10565",
            # El chunk recuperado es "Artículo 21" del mismo doc_id: la cita se
            # corresponde con evidencia real.
            "verificada": True,
        }
    ]


def test_ask_marca_las_citas_alucinadas(settings: Settings) -> None:
    """Una cita que no corresponde a ningún fragmento recuperado no es verificable.

    Sin este contraste, la API publicaba la alucinación con una URL de boe.es
    construida a partir del identificador inventado, indistinguible de una cita
    real — justo lo contrario de lo que promete el producto.
    """

    class InventaCitas:
        def answer(self, question, chunks) -> str:
            return "El plazo es de un año [BOE-A-2015-99999, art. 300]."

        async def stream_answer(self, question, chunks) -> AsyncIterator[str]:
            yield "irrelevante"

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever] = lambda: FakeRetriever()
    app.dependency_overrides[get_generator] = lambda: InventaCitas()
    with TestClient(app) as client:
        body = client.post("/ask", json={"question": "¿Cuál es el plazo?"}).json()

    assert body["citations"] == [
        {
            "doc_id": "BOE-A-2015-99999",
            "articulo": "300",
            "url_oficial": "https://www.boe.es/diario_boe/txt.php?id=BOE-A-2015-99999",
            "verificada": False,
        }
    ]
    # Sin ninguna cita verificada, la respuesta no puede declararse fundamentada.
    assert body["grounded"] is False


def test_ask_contrasta_cada_cita_de_unos_corchetes_agrupados(settings: Settings) -> None:
    """Regresión: en ``[real; inventada]`` la inventada salía dentro de la cita real
    "verificada", como su artículo, sin contrastar (en /ask y en /ask/stream)."""

    agrupada = "El plazo es de tres meses [BOE-A-2015-10565, art. 21; BOE-A-2015-99999, art. 300]."

    class AgrupaCitas:
        def answer(self, question, chunks) -> str:
            return agrupada

        async def stream_answer(self, question, chunks) -> AsyncIterator[str]:
            yield agrupada

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever] = lambda: FakeRetriever()
    app.dependency_overrides[get_generator] = lambda: AgrupaCitas()
    with TestClient(app) as client:
        body = client.post("/ask", json={"question": "¿Cuál es el plazo?"}).json()
        stream = client.post("/ask/stream", json={"question": "¿Cuál es el plazo?"}).text

    citas = [(c["doc_id"], c["articulo"], c["verificada"]) for c in body["citations"]]
    assert citas == [("BOE-A-2015-10565", "21", True), ("BOE-A-2015-99999", "300", False)]
    done = json.loads(stream.strip().split("\n\n")[-1].removeprefix("data: "))
    assert [(c["doc_id"], c["verificada"]) for c in done["citations"]] == [
        ("BOE-A-2015-10565", True),
        ("BOE-A-2015-99999", False),
    ]


def test_ask_articulo_correcto_pero_documento_no_recuperado(settings: Settings) -> None:
    """Acertar el número de artículo no basta si el documento no se recuperó."""

    class OtroDocumento:
        def answer(self, question, chunks) -> str:
            return "Según [BOE-A-1978-31229, art. 21] procede."

        async def stream_answer(self, question, chunks) -> AsyncIterator[str]:
            yield ""

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever] = lambda: FakeRetriever()
    app.dependency_overrides[get_generator] = lambda: OtroDocumento()
    with TestClient(app) as client:
        body = client.post("/ask", json={"question": "¿Y esto?"}).json()

    assert body["citations"][0]["verificada"] is False
    assert body["grounded"] is False


def test_ask_sobre_documentos_locales_queda_fundamentada(settings: Settings) -> None:
    """Regresión: ``/ask`` nunca marcaba ``grounded`` las respuestas sobre
    documentos de la ingesta local, porque el extractor de citas solo
    reconocía identificadores ``BOE-A-``."""

    def _local(doc_id: str, articulo: str) -> RetrievedChunk:
        return RetrievedChunk(
            id=f"id-{articulo}",
            score=0.9,
            payload={
                "texto": "El convenio tendrá una vigencia de dos años.",
                "doc_id": doc_id,
                "parent_id": f"{doc_id}#x",
                "articulo": articulo,
                "titulo_norma": "Documento local",
                "url_oficial": "",
                "fuente": "local",
            },
        )

    class CitaLocales:
        def answer(self, question, chunks) -> str:
            return (
                "Dos años [local:Convenio-2024-1a2b3c4d, art. 3], prorrogables "
                "[local:informe-9f8e7d6c, pág. 3]."
            )

        async def stream_answer(self, question, chunks) -> AsyncIterator[str]:
            yield "irrelevante"

    chunks = [
        _local("local:convenio-2024-1a2b3c4d", "Artículo 3"),
        _local("local:informe-9f8e7d6c", "Página 3"),
    ]
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever] = lambda: FakeRetriever(chunks)
    app.dependency_overrides[get_generator] = lambda: CitaLocales()
    with TestClient(app) as client:
        body = client.post("/ask", json={"question": "¿Cuánto dura el convenio?"}).json()

    assert body["grounded"] is True
    assert body["citations"] == [
        {
            "doc_id": "local:convenio-2024-1a2b3c4d",
            "articulo": "3",
            "url_oficial": "",
            "verificada": True,
        },
        {
            "doc_id": "local:informe-9f8e7d6c",
            "articulo": "pág. 3",
            "url_oficial": "",
            "verificada": True,
        },
    ]


def test_ask_sin_evidencia(settings: Settings) -> None:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever] = lambda: FakeRetriever(chunks=[])
    app.dependency_overrides[get_generator] = lambda: FakeGenerator()
    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "¿Qué dice la ley marciana?"})
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is False
    assert body["answer"] == NO_EVIDENCE_ANSWER
    assert body["citations"] == []


def test_ask_umbral_de_score(settings: Settings) -> None:
    strict = Settings(_env_file=None, admin_api_key="k", min_score_threshold=0.95)
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: strict
    app.dependency_overrides[get_retriever] = lambda: FakeRetriever()  # score 0.91 < 0.95
    app.dependency_overrides[get_generator] = lambda: FakeGenerator()
    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "¿Plazo para resolver?"})
    assert response.json()["answer"] == NO_EVIDENCE_ANSWER


def test_ask_stream_sse(api) -> None:
    client, _, _ = api
    response = client.post("/ask/stream", json={"question": "¿Plazo para resolver?"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert 'data: {"delta": "El plazo ' in response.text
    assert '"event": "done"' in response.text
    assert "BOE-A-2015-10565" in response.text


def test_ask_stream_emite_evento_error_si_falla_la_generacion(settings: Settings) -> None:
    """Regresión: un fallo a mitad de stream cerraba la conexión en silencio.

    La respuesta ya salió con 200 y las cabeceras enviadas, así que no se puede
    cambiar el código de estado. Sin un evento terminal, el cliente no puede
    distinguir "la respuesta terminó" de "el LLM reventó a media frase" — y en un
    asistente jurídico una respuesta truncada es peor que un error.
    """

    class GeneradorQueRevienta:
        def answer(self, question, chunks) -> str:
            return ANSWER

        async def stream_answer(self, question, chunks) -> AsyncIterator[str]:
            yield "El plazo es de "
            raise RuntimeError("el backend LLM se cayó")

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever] = lambda: FakeRetriever()
    app.dependency_overrides[get_generator] = lambda: GeneradorQueRevienta()
    with TestClient(app) as client:
        response = client.post("/ask/stream", json={"question": "¿Plazo para resolver?"})

    assert response.status_code == 200
    assert "El plazo es de " in response.text
    assert '"event": "error"' in response.text
    assert '"event": "done"' not in response.text


def test_ask_stream_evento_done_lleva_citas_verificadas(api) -> None:
    """El evento terminal debe traer las citas realmente verificadas.

    La aserción anterior comprobaba que el doc_id aparecía en el cuerpo, pero ya
    aparecía dentro de los deltas: pasaba aunque el evento `done` viniera vacío.
    """
    client, _, _ = api
    response = client.post("/ask/stream", json={"question": "¿Plazo para resolver?"})
    done = json.loads(
        [
            line[len("data: ") :]
            for line in response.text.splitlines()
            if line.startswith("data: ") and '"event": "done"' in line
        ][0]
    )
    assert done["grounded"] is True
    assert done["citations"] == [
        {
            "doc_id": "BOE-A-2015-10565",
            "articulo": "21",
            "url_oficial": "https://www.boe.es/diario_boe/txt.php?id=BOE-A-2015-10565",
            "verificada": True,
        }
    ]


def test_filtro_de_fecha_malformado_devuelve_422(api) -> None:
    """Regresión: la fecha se validaba dentro del manejador y daba 500."""
    client, _, _ = api
    response = client.post(
        "/search", json={"query": "silencio administrativo", "filters": {"fecha_desde": "ayer"}}
    )
    assert response.status_code == 422


def test_filtro_de_fecha_imposible_devuelve_422(api) -> None:
    """2026-13-45 pasaba el chequeo de dígitos y se aceptaba en silencio."""
    client, _, _ = api
    response = client.post(
        "/search",
        json={"query": "silencio administrativo", "filters": {"fecha_hasta": "2026-13-45"}},
    )
    assert response.status_code == 422


def test_ask_expande_a_articulo_completo_y_search_no(api) -> None:
    """/ask entrega el artículo entero; /search devuelve lo que hay indexado.

    Los fragmentos pequeños recuperan mejor y los artículos completos responden
    mejor, pero /search existe para inspeccionar el índice: expandir ahí daría
    una imagen falsa de lo que contiene.
    """
    client, retriever, _ = api
    client.post("/search", json={"query": "plazo para resolver"})
    assert retriever.last_expand_parents is False

    client.post("/ask", json={"question": "¿Plazo para resolver?"})
    assert retriever.last_expand_parents is True


def test_ask_stream_tambien_expande(api) -> None:
    client, retriever, _ = api
    client.post("/ask/stream", json={"question": "¿Plazo para resolver?"})
    assert retriever.last_expand_parents is True


def test_filtros_se_pasan_al_retriever(api) -> None:
    """El paso de filtros y top_k a la capa de recuperación no estaba cubierto."""
    client, retriever, _ = api
    client.post(
        "/search",
        json={
            "query": "silencio administrativo",
            "top_k": 3,
            "filters": {"fuente": "boe", "fecha_desde": "2015-01-01"},
        },
    )
    assert retriever.last_top_k == 3
    assert retriever.last_filters is not None
    assert retriever.last_filters.fuente == "boe"
    assert retriever.last_filters.fecha_desde == "2015-01-01"


def test_generacion_vacia_es_502_y_no_se_cachea(settings: Settings) -> None:
    """Regresión del smoke real: el modelo devolvió vacío y se cacheó 24 h.

    Una generación vacía (presupuesto agotado en razonamiento interno, backend
    degradado) es un fallo transitorio, no una respuesta. Servirla como 200 la
    hacía indistinguible de una respuesta legítima, y cachearla convertía el
    incidente en un día entero de respuestas vacías.
    """

    class GeneradorVacio:
        def answer(self, question, chunks) -> str:
            return "   "

        async def stream_answer(self, question, chunks) -> AsyncIterator[str]:
            yield ""

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever] = lambda: FakeRetriever()
    app.dependency_overrides[get_generator] = lambda: GeneradorVacio()
    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "¿Plazo para resolver?"})
    assert response.status_code == 502


@pytest.mark.parametrize(
    "tokens", [[""], ["  ", "\n"], []], ids=["vacio", "espacios", "sin-tokens"]
)
def test_generacion_vacia_en_streaming_termina_en_error(settings: Settings, tokens) -> None:
    """Lo mismo que el 502 de /ask en /ask/stream: ya no se puede cambiar el código
    de estado, pero el evento terminal es ``error`` y no un ``done`` que presentaba
    la respuesta en blanco como completa."""

    class GeneradorVacio:
        def answer(self, question, chunks) -> str:
            return ""

        async def stream_answer(self, question, chunks) -> AsyncIterator[str]:
            for token in tokens:
                yield token

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever] = lambda: FakeRetriever()
    app.dependency_overrides[get_generator] = lambda: GeneradorVacio()
    with TestClient(app) as client:
        response = client.post("/ask/stream", json={"question": "¿Plazo para resolver?"})
    eventos = [json.loads(ln[6:]) for ln in response.text.splitlines() if ln.startswith("data: ")]
    assert response.status_code == 200
    assert eventos[-1]["event"] == "error"
    assert "reintenta" in eventos[-1]["detail"]
    assert not any(e.get("event") == "done" for e in eventos)


def test_solo_se_cachean_respuestas_fundamentadas(settings: Settings, monkeypatch) -> None:
    """Una abstención del modelo puede ser transitoria: no se congela 24 h."""
    guardadas: list[dict] = []

    from normarag.generation.cache import AnswerCache

    monkeypatch.setattr(AnswerCache, "get", lambda self, q, extras="": None)
    monkeypatch.setattr(
        AnswerCache, "set", lambda self, q, r, extras="": guardadas.append(r)
    )

    class SinCitas:
        def answer(self, question, chunks) -> str:
            return "Respuesta sin ninguna cita."

        async def stream_answer(self, question, chunks) -> AsyncIterator[str]:
            yield ""

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever] = lambda: FakeRetriever()
    app.dependency_overrides[get_generator] = lambda: SinCitas()
    with TestClient(app) as client:
        body = client.post("/ask", json={"question": "¿Plazo?"}).json()
    assert body["grounded"] is False
    assert guardadas == [], "una respuesta no fundamentada no debe cachearse"

    # La fundamentada sí se cachea.
    app.dependency_overrides[get_generator] = lambda: FakeGenerator()
    with TestClient(app) as client:
        body = client.post("/ask", json={"question": "¿Plazo?"}).json()
    assert body["grounded"] is True
    assert len(guardadas) == 1


@pytest.mark.parametrize(
    "entrada",
    [
        # Escrita por una versión anterior del esquema: le falta un campo obligatorio.
        {"answer": ANSWER, "citations": [], "chunks": [], "model": "m"},
        # Dañada: JSON válido pero con otro tipo.
        {"answer": None, "grounded": "quizá", "citations": "x", "chunks": [], "model": "m"},
    ],
    ids=["esquema-anterior", "danada"],
)
def test_entrada_de_cache_no_valida_se_regenera_y_no_es_500(
    settings: Settings, monkeypatch, entrada
) -> None:
    """La caché nunca es motivo para no responder: tampoco una entrada que ya no
    valida contra AskResponse, que antes era un 500 en cada /ask de esa pregunta
    hasta que caducara (24 h por defecto)."""
    from normarag.generation.cache import AnswerCache

    guardadas: list[dict] = []
    monkeypatch.setattr(AnswerCache, "get", lambda self, q, extras="": dict(entrada))
    monkeypatch.setattr(AnswerCache, "set", lambda self, q, r, extras="": guardadas.append(r))
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever] = lambda: FakeRetriever()
    app.dependency_overrides[get_generator] = lambda: FakeGenerator()
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/ask", json={"question": "¿Plazo para resolver?"})
    assert response.status_code == 200
    assert response.json()["answer"] == ANSWER
    assert response.json()["grounded"] is True
    # La respuesta nueva sustituye a la entrada inválida.
    assert len(guardadas) == 1


def test_admin_ingest_sin_clave(api) -> None:
    client, _, _ = api
    response = client.post("/admin/ingest", json={"source": "boe"})
    assert response.status_code == 401


def test_admin_ingest_clave_incorrecta(api) -> None:
    client, _, _ = api
    response = client.post(
        "/admin/ingest", json={"source": "boe"}, headers={"X-API-Key": "mala"}
    )
    assert response.status_code == 401


def test_admin_ingest_deshabilitado_sin_config() -> None:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, admin_api_key="")
    with TestClient(app) as client:
        response = client.post(
            "/admin/ingest", json={"source": "boe"}, headers={"X-API-Key": "x"}
        )
    assert response.status_code == 503


def test_admin_ingest_en_proceso_rechazado_por_defecto(api) -> None:
    """La ingesta en proceso es un pipeline de minutos dentro del threadpool.

    Ocupar un hilo de la API durante toda una ingesta degrada el servicio entero,
    así que la vía por defecto tiene que ser la cola.
    """
    client, _, runner = api
    response = client.post(
        "/admin/ingest",
        json={"source": "boe", "date": "2026-07-30"},
        headers={"X-API-Key": "clave-test"},
    )
    assert response.status_code == 409
    assert "enqueue=true" in response.json()["detail"]
    assert runner.ran == []


def test_admin_ingest_en_proceso_si_se_habilita() -> None:
    """Con la bandera explícita sigue disponible para desarrollo."""
    settings = Settings(
        _env_file=None, admin_api_key="clave-test", allow_inline_ingest=True
    )
    runner = FakeIngestRunner()
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_ingest_runner] = lambda: runner
    with TestClient(app) as client:
        response = client.post(
            "/admin/ingest",
            json={"source": "boe", "date": "2026-07-30"},
            headers={"X-API-Key": "clave-test"},
        )
    assert response.status_code == 202
    assert response.json() == {"status": "accepted", "job_id": None}
    # TestClient ejecuta las BackgroundTasks antes de devolver la respuesta.
    assert runner.ran == [("boe", "2026-07-30", None, None)]


def test_admin_ingest_encolado(api) -> None:
    client, _, runner = api
    response = client.post(
        "/admin/ingest",
        json={"source": "arxiv", "query": "cat:cs.CL", "enqueue": True, "max_docs": 10},
        headers={"X-API-Key": "clave-test"},
    )
    assert response.status_code == 202
    assert response.json() == {"status": "enqueued", "job_id": "job-42"}
    assert runner.enqueued == [("arxiv", None, "cat:cs.CL", 10)]


@pytest.mark.parametrize("fecha", ["ayer", "2026-13-45", "2026-02-30"])
def test_ingesta_con_fecha_invalida_da_422_sin_encolar(api, fecha) -> None:
    """Antes se aceptaba (202) y el job reventaba en el worker, con reintentos."""
    client, _, runner = api
    response = client.post(
        "/admin/ingest",
        json={"source": "boe", "date": fecha, "enqueue": True},
        headers={"X-API-Key": "clave-test"},
    )
    assert response.status_code == 422
    assert runner.enqueued == []


def test_las_sondas_no_consumen_la_cuota_de_inferencia() -> None:
    """/health y /ready quedan fuera de la cuota por IP; /search no."""
    pytest.importorskip("slowapi")

    class SondaLista:
        def check(self):
            return True, {"qdrant": "ok", "registro": "ok"}

        def close(self) -> None:
            pass

    settings = Settings(
        _env_file=None, rate_limit="2/minute", min_score_threshold=0.0, metrics_enabled=False
    )
    app = create_app(settings)
    app.state.readiness = SondaLista()
    retriever = FakeRetriever()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever] = lambda: retriever
    with TestClient(app) as client:
        for _ in range(5):
            assert client.get("/health").status_code == 200
            assert client.get("/ready").status_code == 200
        codigos = [
            client.post("/search", json={"query": "plazo para resolver"}).status_code
            for _ in range(3)
        ]
    assert codigos == [200, 200, 429]


def test_admin_ingest_clave_no_ascii_es_401_y_no_500(api) -> None:
    """compare_digest con str no ASCII lanzaba TypeError (500 en vez de 401)."""
    client, _, runner = api
    response = client.post(
        "/admin/ingest",
        json={"source": "boe", "enqueue": True},
        headers={"X-API-Key": "clave-ñ".encode()},
    )
    assert response.status_code == 401
    assert runner.enqueued == []


def test_admin_ingest_clave_configurada_no_ascii() -> None:
    app = create_app()
    runner = FakeIngestRunner()
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, admin_api_key="clave-ñ"
    )
    app.dependency_overrides[get_ingest_runner] = lambda: runner
    with TestClient(app) as client:
        mala = client.post(
            "/admin/ingest", json={"source": "boe", "enqueue": True}, headers={"X-API-Key": "x"}
        )
        buena = client.post(
            "/admin/ingest",
            json={"source": "boe", "enqueue": True},
            headers={"X-API-Key": "clave-ñ".encode()},
        )
    assert mala.status_code == 401
    assert buena.status_code == 202
    assert runner.enqueued == [("boe", None, None, None)]


def test_search_admite_doc_id_y_fecha_corte(api) -> None:
    client, retriever, _ = api
    resp = client.post(
        "/search",
        json={
            "query": "plazo para resolver",
            "filters": {"doc_id": "BOE-A-2015-10565", "fecha_corte": "2020-12-31"},
        },
    )
    assert resp.status_code == 200
    assert retriever.last_filters.doc_id == "BOE-A-2015-10565"
    assert retriever.last_filters.fecha_hasta == "2020-12-31"

    conflicto = client.post(
        "/search",
        json={
            "query": "plazo para resolver",
            "filters": {"fecha_hasta": "2021-01-01", "fecha_corte": "2020-12-31"},
        },
    )
    assert conflicto.status_code == 422


def test_get_document_devuelve_fragmentos_o_404(api) -> None:
    client, retriever, _ = api
    # Añadir un segundo fragmento (artículo 10, orden 2) con parent_id que ordenaría
    # antes de art-2 si se ordenase alfabéticamente por parent_id.
    retriever.chunks = [
        RetrievedChunk(
            id="22222222-2222-5222-8222-222222222222",
            score=0.90,
            payload={
                "texto": "Artículo 10.",
                "doc_id": "BOE-A-2015-10565",
                "parent_id": "BOE-A-2015-10565#art-10",
                "articulo": "Artículo 10",
                "orden": 2,
                "titulo_norma": "Ley 39/2015, de 1 de octubre",
                "url_oficial": "https://www.boe.es/diario_boe/txt.php?id=BOE-A-2015-10565",
                "fecha_publicacion_iso": "2015-10-02",
                "fuente": "boe",
            },
        ),
        RetrievedChunk(
            id="11111111-1111-5111-8111-111111111111",
            score=0.91,
            payload={
                "texto": "Artículo 2.",
                "doc_id": "BOE-A-2015-10565",
                "parent_id": "BOE-A-2015-10565#art-2",
                "articulo": "Artículo 2",
                "orden": 1,
                "titulo_norma": "Ley 39/2015, de 1 de octubre",
                "url_oficial": "https://www.boe.es/diario_boe/txt.php?id=BOE-A-2015-10565",
                "fecha_publicacion_iso": "2015-10-02",
                "fuente": "boe",
            },
        ),
    ]
    ok = client.get("/documents/BOE-A-2015-10565")
    assert ok.status_code == 200
    body = ok.json()
    assert body["doc_id"] == "BOE-A-2015-10565"
    assert body["titulo_norma"] == "Ley 39/2015, de 1 de octubre"
    assert [c["articulo"] for c in body["chunks"]] == ["Artículo 2", "Artículo 10"]
    assert body["total"] == 2
    assert body["truncated"] is False

    pagina2 = client.get("/documents/BOE-A-2015-10565?limit=1&offset=1").json()
    assert [c["articulo"] for c in pagina2["chunks"]] == ["Artículo 10"]

    no_existe = client.get("/documents/BOE-A-1900-00001")
    assert no_existe.status_code == 404

    # Más allá del último fragmento: página vacía de un documento que sí existe.
    fuera = client.get("/documents/BOE-A-2015-10565?limit=10&offset=2")
    assert fuera.status_code == 200
    assert fuera.json()["doc_id"] == "BOE-A-2015-10565"
    assert fuera.json()["titulo_norma"] == "Ley 39/2015, de 1 de octubre"
    assert fuera.json()["chunks"] == []
    assert fuera.json()["total"] == 2
    assert client.get("/documents/BOE-A-1900-00001?offset=5").status_code == 404


def test_get_document_propaga_truncated(api) -> None:
    """Un documento por encima del tope de fragmentos llega al cliente como ``truncated``."""
    client, retriever, _ = api
    retriever.truncated = True
    body = client.get("/documents/BOE-A-2015-10565").json()
    assert body["truncated"] is True
    assert len(body["chunks"]) == 1


def test_ui_helpers_filtros_y_documento_por_id(respx_mock):
    import importlib.util
    import json as _json
    from pathlib import Path

    import httpx

    ui_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
    spec = importlib.util.spec_from_file_location("normarag_ui_app", ui_path)
    assert spec and spec.loader
    ui_app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ui_app)

    ask_route = respx_mock.post(f"{ui_app.API_URL}/ask").mock(
        return_value=httpx.Response(
            200,
            json={
                "answer": "Plazo de 3 meses [BOE-A-2015-10565, art. 21].",
                "citations": [
                    {
                        "doc_id": "BOE-A-2015-10565",
                        "articulo": "21",
                        "url_oficial": "https://www.boe.es/buscar/act.php?id=BOE-A-2015-10565",
                    }
                ],
                "chunks": [
                    {
                        "doc_id": "BOE-A-2015-10565",
                        "titulo_norma": "Ley 39/2015",
                        "articulo": "Artículo 21",
                        "score": 0.912,
                    }
                ],
            },
        )
    )
    ans, src = ui_app.ask_api(
        "¿Cuál es el plazo?",
        "boe",
        5,
        doc_id="BOE-A-2015-10565",
        fecha_corte="2020-12-31",
    )
    assert "Plazo de 3 meses" in ans
    assert "BOE-A-2015-10565, art. 21" in src
    sent_payload = _json.loads(ask_route.calls.last.request.content)
    assert sent_payload["filters"] == {
        "fuente": "boe",
        "doc_id": "BOE-A-2015-10565",
        "fecha_corte": "2020-12-31",
    }

    doc_route = respx_mock.get(f"{ui_app.API_URL}/documents/BOE-A-2015-10565").mock(
        return_value=httpx.Response(
            200,
            json={
                "doc_id": "BOE-A-2015-10565",
                "total_chunks": 2,
                "chunks": [{"chunk_id": "BOE-A-2015-10565#art-1#c0", "articulo": "Artículo 1"}],
            },
        )
    )
    out = ui_app.get_document_api("BOE-A-2015-10565", limit=50, offset=0)
    assert '"total_chunks": 2' in out
    assert doc_route.calls.last.request.url.params["limit"] == "50"

    local = respx_mock.get(f"{ui_app.API_URL}/documents/local%3Aconvenio-1a2b3c4d").mock(
        return_value=httpx.Response(200, json={"doc_id": "local:convenio-1a2b3c4d"})
    )
    assert "local:convenio-1a2b3c4d" in ui_app.get_document_api("local:convenio-1a2b3c4d")
    assert local.called
    # El doc_id que escribe el usuario es un único segmento de la ruta: antes
    # "../ready" (httpx resuelve los "..") pedía GET /ready a la API, y "?"/"#"
    # cambiaban la consulta.
    escapado = respx_mock.get(url__regex=r"/documents/[^/?#]+\?").mock(
        return_value=httpx.Response(404, json={"detail": "Documento no encontrado en el índice"})
    )
    for doc_id in ("../ready", "BOE-A-2015-1/../../metrics", "x?limit=9#y"):
        ui_app.get_document_api(doc_id)
        enviada = escapado.calls.last.request.url
        ruta = enviada.raw_path.split(b"?")[0]
        assert ruta.startswith(b"/documents/") and ruta.count(b"/") == 2, ruta
        assert enviada.params["limit"] == "100"
    # "." y ".." no se escapan y httpx los resuelve (".." pedía GET / a la API): no
    # son ids y no llegan a la API (respx falla si se pide una ruta sin simular).
    for doc_id in (".", " .. "):
        assert ui_app.get_document_api(doc_id).startswith("Indica un doc_id")


def test_cita_a_un_fragmento_que_no_cabia_en_el_contexto_no_esta_verificada() -> None:
    """Regresión: las citas se verificaban contra todo lo recuperado.

    Con la expansión a artículo padre, dos o tres bloques llenan el presupuesto
    y el resto no llega al modelo. Una cita a uno de esos artículos (de memoria,
    no de la evidencia) salía ``verificada`` y la respuesta, ``grounded``.
    """
    visible = _chunk()
    oculto = RetrievedChunk(
        id="22222222-2222-5222-8222-222222222222",
        score=0.80,
        payload={**_chunk().payload, "articulo": "Artículo 24",
                 "parent_id": "BOE-A-2015-10565#art-24", "texto": "Silencio. " * 2000},
    )
    settings = Settings(
        _env_file=None, admin_api_key="clave-test", min_score_threshold=0.0,
        context_token_budget=200,
    )

    class CitaElOculto:
        def answer(self, question, chunks) -> str:
            return "El silencio es estimatorio [BOE-A-2015-10565, art. 24]."

        async def stream_answer(self, question, chunks) -> AsyncIterator[str]:
            yield "El silencio es estimatorio [BOE-A-2015-10565, art. 24]."

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever] = lambda: FakeRetriever([visible, oculto])
    app.dependency_overrides[get_generator] = lambda: CitaElOculto()
    with TestClient(app) as client:
        body = client.post("/ask", json={"question": "¿silencio administrativo?"}).json()
        stream = client.post("/ask/stream", json={"question": "¿silencio administrativo?"})
    assert body["citations"] == [
        {"doc_id": "BOE-A-2015-10565", "articulo": "24",
         "url_oficial": "https://www.boe.es/diario_boe/txt.php?id=BOE-A-2015-10565",
         "verificada": False}
    ]
    assert body["grounded"] is False
    # El fragmento sigue en la respuesta como resultado de la búsqueda.
    assert [c["articulo"] for c in body["chunks"]] == ["Artículo 21", "Artículo 24"]
    eventos = [json.loads(ln[6:]) for ln in stream.text.splitlines() if ln.startswith("data: ")]
    done = eventos[-1]
    assert done["grounded"] is False and done["citations"][0]["verificada"] is False
