"""Tests de la carga perezosa de los backends de embeddings (sin modelos reales).

Se inyecta un ``fastembed`` (y un ``FlagEmbedding``) falso en ``sys.modules``:
los tests ejercitan la sincronización de la carga, no los modelos.
"""

from __future__ import annotations

import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

from normarag.config import Settings
from normarag.indexing.embedder import BgeM3Backend, FastEmbedBackend, build_embedder


class _Vec:
    def __init__(self, valores: list[float]) -> None:
        self._valores = valores

    def tolist(self) -> list[float]:
        return list(self._valores)


class _Sparse:
    def __init__(self) -> None:
        self.indices = _Vec([1.0, 7.0])
        self.values = _Vec([0.5, 0.25])


def _fake_fastembed(monkeypatch: pytest.MonkeyPatch, *, retardo: float = 0.05) -> dict[str, int]:
    """Instala un fastembed falso; devuelve el contador de instancias por clase."""
    instancias = {"dense": 0, "sparse": 0}
    contador_lock = threading.Lock()

    class TextEmbedding:
        def __init__(self, model_name: str) -> None:
            with contador_lock:
                instancias["dense"] += 1

        def embed(self, textos):
            for texto in textos:
                yield _Vec([float(len(texto)), 1.0])

    class SparseTextEmbedding:
        def __init__(self, model_name: str, language: str = "") -> None:
            # El retardo va aquí a propósito: es el hueco entre "denso listo" y
            # "disperso listo" que la versión sin cerrojo dejaba abierto.
            time.sleep(retardo)
            with contador_lock:
                instancias["sparse"] += 1

        def embed(self, textos):
            for _ in textos:
                yield _Sparse()

        def query_embed(self, texto):
            yield _Sparse()

    modulo = types.ModuleType("fastembed")
    modulo.TextEmbedding = TextEmbedding  # type: ignore[attr-defined]
    modulo.SparseTextEmbedding = SparseTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", modulo)
    return instancias


def _settings(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


def test_peticiones_simultaneas_en_frio_cargan_una_sola_vez(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regresión: dos fallos de la carga sin cerrojo.

    * Doble carga: N hilos entraban a la vez y cada uno instanciaba e5-large.
    * Modelo a medias: el denso se asignaba antes que el disperso, así que un
      hilo veía el denso listo, se saltaba la carga y fallaba con el disperso
      aún a ``None`` (500 en la petición).
    """
    instancias = _fake_fastembed(monkeypatch)
    backend = FastEmbedBackend(_settings())

    with ThreadPoolExecutor(max_workers=8) as pool:
        resultados = list(pool.map(lambda _: backend.embed_query("consulta"), range(16)))

    assert instancias == {"dense": 1, "sparse": 1}
    dense, sparse = resultados[0]
    assert dense == [15.0, 1.0]  # len("query: consulta"): el prefijo se aplica
    assert sparse.indices == [1, 7] and sparse.values == [0.5, 0.25]
    assert all(r[0] == dense for r in resultados)


def test_embed_passages_tambien_es_seguro(monkeypatch: pytest.MonkeyPatch) -> None:
    instancias = _fake_fastembed(monkeypatch)
    backend = FastEmbedBackend(_settings())
    with ThreadPoolExecutor(max_workers=4) as pool:
        lotes = list(pool.map(lambda _: backend.embed_passages(["a", "bb"]), range(8)))
    assert instancias == {"dense": 1, "sparse": 1}
    assert all(len(lote.dense) == 2 and len(lote.sparse) == 2 for lote in lotes)
    # El prefijo de pasaje se aplica al denso y no al disperso.
    assert lotes[0].dense[0][0] == float(len("passage: a"))


def test_warmup_carga_antes_de_la_primera_peticion(monkeypatch: pytest.MonkeyPatch) -> None:
    instancias = _fake_fastembed(monkeypatch, retardo=0.0)
    backend = FastEmbedBackend(_settings())
    assert instancias == {"dense": 0, "sparse": 0}
    backend.warmup()
    assert instancias == {"dense": 1, "sparse": 1}
    backend.warmup()
    backend.embed_query("x")
    assert instancias == {"dense": 1, "sparse": 1}, "warmup y uso no recargan"


def test_modelo_sparse_sin_parametro_language(monkeypatch: pytest.MonkeyPatch) -> None:
    """Modelos sparse que no aceptan ``language`` (SPLADE): segundo intento."""
    instancias = _fake_fastembed(monkeypatch, retardo=0.0)
    modulo = sys.modules["fastembed"]
    original = modulo.SparseTextEmbedding  # type: ignore[attr-defined]

    class SinLanguage(original):  # type: ignore[misc, valid-type]
        def __init__(self, model_name: str) -> None:  # noqa: D107
            super().__init__(model_name)

    monkeypatch.setattr(modulo, "SparseTextEmbedding", SinLanguage)
    backend = FastEmbedBackend(_settings())
    backend.warmup()
    assert instancias["sparse"] == 1


def test_un_fallo_de_carga_no_deja_el_backend_a_medias(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si el disperso falla, el siguiente intento vuelve a cargar los dos."""
    instancias = _fake_fastembed(monkeypatch, retardo=0.0)
    modulo = sys.modules["fastembed"]
    intentos = {"n": 0}
    original = modulo.SparseTextEmbedding  # type: ignore[attr-defined]

    class FallaUnaVez(original):  # type: ignore[misc, valid-type]
        def __init__(self, model_name: str, language: str = "") -> None:  # noqa: D107
            intentos["n"] += 1
            if intentos["n"] == 1:
                raise OSError("disco lleno")
            super().__init__(model_name, language)

    monkeypatch.setattr(modulo, "SparseTextEmbedding", FallaUnaVez)
    backend = FastEmbedBackend(_settings())
    with pytest.raises(OSError):
        backend.embed_query("x")
    dense, _ = backend.embed_query("x")  # ahora sí
    assert dense[1] == 1.0
    assert instancias["sparse"] == 1 and intentos["n"] == 2


def test_bge_m3_tambien_carga_una_sola_vez(monkeypatch: pytest.MonkeyPatch) -> None:
    instancias = {"n": 0}

    class BGEM3FlagModel:
        def __init__(self, model_name: str, use_fp16: bool) -> None:
            time.sleep(0.02)
            instancias["n"] += 1
            self.model_name = model_name

        def encode(self, textos, **kwargs):
            return {
                "dense_vecs": [_Vec([1.0, 2.0]) for _ in textos],
                "lexical_weights": [{"3": 0.5} for _ in textos],
            }

    modulo = types.ModuleType("FlagEmbedding")
    modulo.BGEM3FlagModel = BGEM3FlagModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "FlagEmbedding", modulo)

    backend = build_embedder(_settings(embedding_backend="bge_m3"))
    assert isinstance(backend, BgeM3Backend)
    with ThreadPoolExecutor(max_workers=6) as pool:
        resultados = list(pool.map(lambda _: backend.embed_query("q"), range(12)))
    assert instancias["n"] == 1
    dense, sparse = resultados[0]
    assert dense == [1.0, 2.0]
    assert sparse.indices == [3] and sparse.values == [0.5]
    # e5 configurado por defecto: el backend BGE-M3 lo sustituye por bge-m3.
    assert backend._model.model_name == "BAAI/bge-m3"
    backend.warmup()
    assert instancias["n"] == 1
