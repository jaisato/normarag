"""Tests del fallo rápido por grupos opcionales ausentes (api/extras.py)."""

from __future__ import annotations

import pytest

from normarag.api import extras
from normarag.api.app import create_app
from normarag.config import Settings


def _instalados(monkeypatch: pytest.MonkeyPatch, *modulos: str) -> None:
    presentes = set(modulos)
    monkeypatch.setattr(extras, "_importable", lambda m: m in presentes)


def _settings(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


def test_con_todo_instalado_no_falta_nada(monkeypatch: pytest.MonkeyPatch) -> None:
    _instalados(monkeypatch, "slowapi", "prometheus_client", "sentence_transformers", "fastembed")
    assert extras.missing_extras(_settings()) == []


def test_lista_todo_lo_que_falta_y_el_ajuste_que_lo_exige(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """La imagen histórica: solo embed-cpu. Faltan tres grupos, no uno."""
    _instalados(monkeypatch, "fastembed")
    faltan = extras.missing_extras(_settings())
    assert len(faltan) == 3
    texto = "\n".join(faltan)
    for grupo, ajuste in (
        ("ratelimit", "NORMARAG_RATE_LIMIT_ENABLED"),
        ("obs", "NORMARAG_METRICS_ENABLED"),
        ("rerank", "NORMARAG_RERANK_ENABLED"),
    ):
        assert grupo in texto and ajuste in texto


def test_una_capacidad_desactivada_no_exige_su_grupo(monkeypatch: pytest.MonkeyPatch) -> None:
    _instalados(monkeypatch, "fastembed")
    settings = _settings(rate_limit_enabled=False, metrics_enabled=False, rerank_enabled=False)
    assert extras.missing_extras(settings) == []


def test_flagembedding_vale_como_reranker(monkeypatch: pytest.MonkeyPatch) -> None:
    """El reranker tiene dos implementaciones; cualquiera de las dos sirve."""
    _instalados(monkeypatch, "slowapi", "prometheus_client", "FlagEmbedding", "fastembed")
    assert extras.missing_extras(_settings()) == []


def test_el_backend_de_embeddings_configurado_es_el_que_se_exige(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _instalados(monkeypatch, "slowapi", "prometheus_client", "sentence_transformers")
    assert extras.missing_extras(_settings()) == [
        "embed-cpu (fastembed) <- NORMARAG_EMBEDDING_BACKEND=fastembed"
    ]
    faltan = extras.missing_extras(_settings(embedding_backend="bge_m3"))
    assert faltan == ["embed-gpu (FlagEmbedding) <- NORMARAG_EMBEDDING_BACKEND=bge_m3"]


_TODOS = ("slowapi", "prometheus_client", "sentence_transformers", "fastembed")


def test_el_ocr_activo_exige_el_grupo_python_y_el_binario(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dos mitades que pip no instala juntas: pypdfium2 (grupo ``ocr``) y tesseract."""
    _instalados(monkeypatch, *_TODOS)
    monkeypatch.setattr(extras, "_binary_available", lambda command: False)
    assert extras.missing_extras(_settings(ocr_enabled=True)) == [
        "ocr (pypdfium2) <- NORMARAG_OCR_ENABLED=true",
        "ocr (binario tesseract en el PATH) <- NORMARAG_OCR_ENABLED=true",
    ]


def test_con_el_ocr_completo_no_falta_nada(monkeypatch: pytest.MonkeyPatch) -> None:
    _instalados(monkeypatch, *_TODOS, "pypdfium2")
    monkeypatch.setattr(extras, "_binary_available", lambda command: command == "tesseract")
    assert extras.missing_extras(_settings(ocr_enabled=True)) == []


def test_el_ocr_apagado_no_exige_nada(monkeypatch: pytest.MonkeyPatch) -> None:
    """Por defecto el OCR está apagado: la imagen sin el grupo arranca igual que antes."""
    _instalados(monkeypatch, *_TODOS)
    monkeypatch.setattr(extras, "_binary_available", lambda command: False)
    assert extras.missing_extras(_settings()) == []


def test_binary_available_consulta_el_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        extras.shutil, "which", lambda command: "/usr/bin/x" if command == "x" else None
    )
    assert extras._binary_available("x") is True
    assert extras._binary_available("tesseract") is False


def test_un_modulo_que_no_se_puede_inspeccionar_cuenta_como_ausente(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util

    def _revienta(nombre: str):
        raise ValueError(f"{nombre}.__spec__ is None")

    monkeypatch.setattr(importlib.util, "find_spec", _revienta)
    assert extras._importable("slowapi") is False


def test_sin_require_extras_la_app_arranca_degradada(monkeypatch: pytest.MonkeyPatch) -> None:
    """El comportamiento de desarrollo se conserva: aviso, no fallo."""
    _instalados(monkeypatch)
    app = create_app(_settings(require_extras=False))
    assert app.title == "NormaRAG API"


def test_con_require_extras_la_app_no_arranca_si_falta_un_grupo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Producción: mejor un contenedor que no arranca que una API sin cuota."""
    _instalados(monkeypatch, "fastembed", "prometheus_client", "sentence_transformers")
    with pytest.raises(RuntimeError) as excinfo:
        create_app(_settings(require_extras=True))
    mensaje = str(excinfo.value)
    assert "ratelimit (slowapi)" in mensaje
    assert "EXTRAS=embed-cpu,ratelimit,obs,rerank" in mensaje


def test_con_require_extras_y_todo_instalado_arranca(monkeypatch: pytest.MonkeyPatch) -> None:
    _instalados(monkeypatch, "fastembed", "prometheus_client", "sentence_transformers", "slowapi")
    # slowapi no está instalado de verdad en la suite: la cuota se desactiva para
    # que ratelimit.install no intente importarlo; la comprobación ya pasó.
    app = create_app(_settings(require_extras=True, rate_limit_enabled=False))
    assert app.title == "NormaRAG API"
