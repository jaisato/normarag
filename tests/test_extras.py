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


def test_las_trazas_exigen_el_grupo_otel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Apagadas (por defecto) no exigen nada; activas, el SDK y el exportador."""
    _instalados(monkeypatch, *_TODOS)
    assert extras.missing_extras(_settings()) == []
    assert extras.missing_extras(_settings(tracing_enabled=True)) == [
        "otel (opentelemetry-sdk, opentelemetry-exporter-otlp-proto-http) "
        "<- NORMARAG_TRACING_ENABLED=true"
    ]
    _instalados(monkeypatch, *_TODOS, "opentelemetry.sdk")
    assert len(extras.missing_extras(_settings(tracing_enabled=True))) == 1, "falta el exportador"
    _instalados(
        monkeypatch, *_TODOS, "opentelemetry.sdk", "opentelemetry.exporter.otlp.proto.http"
    )
    assert extras.missing_extras(_settings(tracing_enabled=True)) == []


def test_el_almacen_s3_exige_el_grupo_s3(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Con el almacén local no se exige nada; con ``s3`` (o ``minio``, su nombre
    anterior), boto3. La imagen lo lleva por el grupo ``s3`` de su EXTRAS por
    defecto, no por ser una dependencia de litellm."""
    _instalados(monkeypatch, *_TODOS)
    assert extras.missing_extras(_settings()) == []
    falta = "s3 (boto3) <- NORMARAG_RAW_STORE_BACKEND=s3"
    assert extras.missing_extras(_settings(raw_store_backend="s3")) == [falta]
    with caplog.at_level("WARNING", logger="normarag.config"):  # el aviso de "minio"
        assert extras.missing_extras(_settings(raw_store_backend="minio")) == [falta]
    _instalados(monkeypatch, *_TODOS, "boto3")
    assert extras.missing_extras(_settings(raw_store_backend="s3")) == []


def test_con_require_extras_el_backend_s3_sin_boto3_no_arranca(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """La misma imagen sirve a la API y al worker: mejor saberlo en el arranque de
    la API que en el primer crudo que el worker no puede guardar."""
    _instalados(monkeypatch, "fastembed", "prometheus_client", "sentence_transformers", "slowapi")
    with pytest.raises(RuntimeError, match=r"s3 \(boto3\) <- NORMARAG_RAW_STORE_BACKEND=s3"):
        create_app(_settings(require_extras=True, raw_store_backend="s3", rate_limit_enabled=False))


def test_la_api_no_exige_el_ocr_aunque_este_activo(monkeypatch: pytest.MonkeyPatch) -> None:
    """La API no reconoce documentos: sin pypdfium2 ni tesseract arranca igual.

    Antes ``missing_extras`` exigía el grupo y el binario con
    ``NORMARAG_OCR_ENABLED=true``, y compose pasa la misma configuración a api,
    worker y scheduler. El OCR lo comprueba el worker (test_worker.py).
    """
    _instalados(monkeypatch, *_TODOS)
    monkeypatch.setattr("shutil.which", lambda command: None)
    assert extras.missing_extras(_settings(ocr_enabled=True)) == []
    extras.ensure_extras(_settings(ocr_enabled=True, require_extras=True))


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
    assert "EXTRAS=embed-cpu,ratelimit,obs,rerank,s3" in mensaje


def test_con_require_extras_y_todo_instalado_arranca(monkeypatch: pytest.MonkeyPatch) -> None:
    _instalados(monkeypatch, "fastembed", "prometheus_client", "sentence_transformers", "slowapi")
    # slowapi no está instalado de verdad en la suite: la cuota se desactiva para
    # que ratelimit.install no intente importarlo; la comprobación ya pasó.
    app = create_app(_settings(require_extras=True, rate_limit_enabled=False))
    assert app.title == "NormaRAG API"
