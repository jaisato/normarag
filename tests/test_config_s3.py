"""Ajustes del almacén S3 de los crudos: nombres neutros y compatibilidad.

Los ajustes se llaman ``s3_*`` (variables ``NORMARAG_S3_*``) y el backend,
``s3``. Lo de antes sigue valiendo: las variables ``NORMARAG_MINIO_*``, las
palabras clave ``Settings(minio_*=...)`` y ``NORMARAG_RAW_STORE_BACKEND=minio``.
Las claves de prueba se generan al ejecutar: ningún literal con forma de secreto.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

import pytest
from pydantic import ValidationError

from normarag import config
from normarag.config import RENAMED_S3_SETTINGS, Settings

#: Sufijo de la variable de cada ajuste renombrado (NORMARAG_S3_<sufijo>).
SUFIJOS = {nuevo: nuevo.removeprefix("s3_").upper() for nuevo in RENAMED_S3_SETTINGS.values()}
DEFECTOS = {
    "s3_endpoint": "http://localhost:9000",
    "s3_access_key": "normarag",
    "s3_secret_key": "normarag-secret",
    "s3_bucket": "normarag-raw",
}


def _valor() -> str:
    return f"valor-{uuid.uuid4().hex[:12]}"


def _ajustes_s3(settings: Settings) -> dict[str, str]:
    return {campo: getattr(settings, campo) for campo in DEFECTOS}


@pytest.fixture
def avisos(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """Los avisos de configuración obsoleta se escriben una vez por proceso:
    cada test empieza sin ninguno escrito."""
    vacio: set[str] = set()
    monkeypatch.setattr(config, "_deprecations_logged", vacio)
    return vacio


# --- Variables de entorno -----------------------------------------------------
def test_sin_variables_quedan_los_valores_por_defecto() -> None:
    settings = Settings(_env_file=None)
    assert _ajustes_s3(settings) == DEFECTOS
    assert settings.raw_store_backend == "local"


@pytest.mark.parametrize("prefijo", ["NORMARAG_S3_", "NORMARAG_MINIO_"], ids=["nuevos", "antiguos"])
def test_los_cuatro_ajustes_se_leen_con_los_nombres_nuevos_y_con_los_antiguos(
    monkeypatch: pytest.MonkeyPatch, prefijo: str
) -> None:
    esperado = {campo: _valor() for campo in DEFECTOS}
    for campo, valor in esperado.items():
        monkeypatch.setenv(prefijo + SUFIJOS[campo], valor)
    assert _ajustes_s3(Settings(_env_file=None)) == esperado


@pytest.mark.parametrize("campo", sorted(DEFECTOS))
def test_con_los_dos_nombres_manda_el_nuevo(monkeypatch: pytest.MonkeyPatch, campo: str) -> None:
    nuevo, antiguo = _valor(), _valor()
    monkeypatch.setenv(f"NORMARAG_S3_{SUFIJOS[campo]}", nuevo)
    monkeypatch.setenv(f"NORMARAG_MINIO_{SUFIJOS[campo]}", antiguo)
    assert getattr(Settings(_env_file=None), campo) == nuevo


def test_el_nombre_nuevo_manda_aunque_este_vacio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Definida es definida: como en cualquier otro ajuste, vacía no es «ausente»."""
    monkeypatch.setenv("NORMARAG_S3_SECRET_KEY", "")
    monkeypatch.setenv("NORMARAG_MINIO_SECRET_KEY", _valor())
    assert Settings(_env_file=None).s3_secret_key == ""


@pytest.mark.parametrize("nombre", ["S3_BUCKET", "MINIO_BUCKET", "s3_bucket", "minio_bucket"])
def test_sin_el_prefijo_no_se_lee_ninguna_variable(
    monkeypatch: pytest.MonkeyPatch, nombre: str
) -> None:
    """Los alias de validation_alias no llevan env_prefix: van completos para que
    un S3_BUCKET o un MINIO_BUCKET del entorno (de otra herramienta) no se cuelen,
    y populate_by_name no convierte el nombre del campo en una variable."""
    monkeypatch.setenv(nombre, _valor())
    assert Settings(_env_file=None).s3_bucket == DEFECTOS["s3_bucket"]


def test_si_las_dos_variables_difieren_en_el_entorno_el_log_lo_dice(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, avisos: set[str]
) -> None:
    """Un compose.override.yaml con NORMARAG_MINIO_BUCKET ya no manda (compose pasa
    NORMARAG_S3_BUCKET): no es un error, pero la antigua se ignora y el log lo dice,
    una vez por proceso, con los nombres y sin los valores."""
    nuevo, antiguo, secreto = _valor(), _valor(), _valor()
    monkeypatch.setenv("NORMARAG_S3_BUCKET", nuevo)
    monkeypatch.setenv("NORMARAG_MINIO_BUCKET", antiguo)
    monkeypatch.setenv("NORMARAG_S3_SECRET_KEY", _valor())
    monkeypatch.setenv("NORMARAG_MINIO_SECRET_KEY", secreto)
    with caplog.at_level(logging.WARNING, logger="normarag.config"):
        assert Settings(_env_file=None).s3_bucket == nuevo
        Settings(_env_file=None)
    mensajes = [r.getMessage() for r in caplog.records if r.name == "normarag.config"]
    assert len(mensajes) == 2, mensajes
    assert any("NORMARAG_MINIO_BUCKET y NORMARAG_S3_BUCKET" in m for m in mensajes)
    assert any("NORMARAG_MINIO_SECRET_KEY y NORMARAG_S3_SECRET_KEY" in m for m in mensajes)
    texto = "\n".join(mensajes)
    assert nuevo not in texto and antiguo not in texto and secreto not in texto


@pytest.mark.parametrize("antigua", ["NORMARAG_MINIO_BUCKET", None], ids=["igual", "solo-nueva"])
def test_sin_choque_no_hay_aviso(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    avisos: set[str],
    antigua: str | None,
) -> None:
    valor = _valor()
    monkeypatch.setenv("NORMARAG_S3_BUCKET", valor)
    if antigua:
        monkeypatch.setenv(antigua, valor)
    with caplog.at_level(logging.WARNING, logger="normarag.config"):
        Settings(_env_file=None)
    assert not caplog.records


# --- Fichero .env ---------------------------------------------------------------
def test_un_env_anterior_con_los_nombres_minio_sigue_valiendo(tmp_path: Path) -> None:
    bucket, secreto = _valor(), _valor()
    env = tmp_path / ".env"
    env.write_text(
        f"NORMARAG_MINIO_BUCKET={bucket}\nNORMARAG_MINIO_SECRET_KEY={secreto}\n"
        "NORMARAG_RAW_STORE_BACKEND=s3\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=env)
    assert (settings.s3_bucket, settings.s3_secret_key) == (bucket, secreto)
    assert settings.raw_store_backend == "s3"


def test_en_el_mismo_env_con_los_dos_nombres_manda_el_nuevo(tmp_path: Path) -> None:
    nuevo, antiguo = _valor(), _valor()
    env = tmp_path / ".env"
    env.write_text(f"NORMARAG_MINIO_BUCKET={antiguo}\nNORMARAG_S3_BUCKET={nuevo}\n")
    assert Settings(_env_file=env).s3_bucket == nuevo


def test_entre_fuentes_el_entorno_pesa_mas_que_el_env_se_llame_como_se_llame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """La precedencia de siempre (palabra clave > entorno > .env) no cambia por el
    alias: una variable exportada sobreescribe el fichero, con el nombre que sea."""
    del_entorno, del_fichero = _valor(), _valor()
    env = tmp_path / ".env"
    env.write_text(f"NORMARAG_S3_BUCKET={del_fichero}\n")
    monkeypatch.setenv("NORMARAG_MINIO_BUCKET", del_entorno)
    assert Settings(_env_file=env).s3_bucket == del_entorno


def test_el_env_example_usa_los_nombres_nuevos() -> None:
    """El ejemplo que se copia a .env: nombres NORMARAG_S3_* y backend local."""
    ejemplo = Path(__file__).resolve().parent.parent / ".env.example"
    activas = [
        linea for linea in ejemplo.read_text(encoding="utf-8").splitlines()
        if linea.startswith("NORMARAG_")
    ]
    assert not [linea for linea in activas if linea.startswith("NORMARAG_MINIO_")]
    settings = Settings(_env_file=ejemplo)
    assert settings.raw_store_backend == "local"
    assert settings.s3_bucket == DEFECTOS["s3_bucket"]
    assert settings.s3_endpoint == DEFECTOS["s3_endpoint"]


# --- Palabras clave de Settings ---------------------------------------------
def test_por_palabra_clave_valen_los_nombres_de_los_campos() -> None:
    esperado = {campo: _valor() for campo in DEFECTOS}
    assert _ajustes_s3(Settings(_env_file=None, **esperado)) == esperado


@pytest.mark.parametrize(("antiguo", "nuevo"), sorted(RENAMED_S3_SETTINGS.items()))
def test_las_palabras_clave_minio_siguen_valiendo_con_un_aviso(antiguo: str, nuevo: str) -> None:
    """Con extra="ignore", sin el puente pydantic las descartaría en silencio."""
    valor = _valor()
    with pytest.warns(DeprecationWarning, match=f"{antiguo}=.*usa {nuevo}="):
        settings = Settings(_env_file=None, **{antiguo: valor})
    assert getattr(settings, nuevo) == valor


def test_con_las_dos_palabras_clave_manda_la_nueva() -> None:
    nuevo, antiguo = _valor(), _valor()
    with pytest.warns(DeprecationWarning):
        settings = Settings(_env_file=None, s3_bucket=nuevo, minio_bucket=antiguo)
    assert settings.s3_bucket == nuevo


@pytest.mark.parametrize("palabra", ["s3_bucket", "minio_bucket"])
def test_la_palabra_clave_pesa_mas_que_el_entorno(
    monkeypatch: pytest.MonkeyPatch, recwarn: pytest.WarningsRecorder, palabra: str
) -> None:
    """Como en cualquier ajuste, también con los dos nombres de variable del campo
    (con pydantic-settings < 2.12, la variable pisaba la palabra clave) y con el
    nombre antiguo, que el puente pasa como ``s3_bucket``."""
    monkeypatch.setenv("NORMARAG_S3_BUCKET", _valor())
    monkeypatch.setenv("NORMARAG_MINIO_BUCKET", _valor())
    valor = _valor()
    assert Settings(_env_file=None, **{palabra: valor}).s3_bucket == valor
    categorias = [w.category for w in recwarn]
    assert categorias == ([DeprecationWarning] if palabra.startswith("minio") else [])


# --- Backend ----------------------------------------------------------------
def test_el_backend_s3_se_acepta_sin_avisos(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, avisos: set[str]
) -> None:
    monkeypatch.setenv("NORMARAG_RAW_STORE_BACKEND", "s3")
    with caplog.at_level(logging.WARNING, logger="normarag.config"):
        assert Settings(_env_file=None).raw_store_backend == "s3"
    assert not caplog.records


def test_el_backend_minio_se_normaliza_a_s3_con_un_solo_aviso(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, avisos: set[str]
) -> None:
    """Un .env anterior con NORMARAG_RAW_STORE_BACKEND=minio no tumba nada: es s3,
    y el log lo dice una vez por proceso (el worker crea unos ajustes por job)."""
    monkeypatch.setenv("NORMARAG_RAW_STORE_BACKEND", "minio")
    with caplog.at_level(logging.WARNING, logger="normarag.config"):
        primeros = Settings(_env_file=None)
        segundos = Settings(_env_file=None, raw_store_backend="minio")
    assert primeros.raw_store_backend == segundos.raw_store_backend == "s3"
    [aviso] = [r for r in caplog.records if r.name == "normarag.config"]
    assert aviso.levelno == logging.WARNING
    assert "NORMARAG_RAW_STORE_BACKEND=minio" in aviso.getMessage()
    assert "cambia el valor a s3" in aviso.getMessage()


def test_un_backend_desconocido_sigue_siendo_un_error() -> None:
    with pytest.raises(ValidationError, match="raw_store_backend"):
        Settings(_env_file=None, raw_store_backend="disco")


# --- La clave secreta no sale en el repr --------------------------------------
@pytest.mark.parametrize("variable", ["NORMARAG_S3_SECRET_KEY", "NORMARAG_MINIO_SECRET_KEY"])
def test_la_clave_secreta_no_sale_en_el_repr_con_ningun_nombre(
    monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    secreto = _valor()
    monkeypatch.setenv(variable, secreto)
    settings = Settings(_env_file=None)
    assert settings.s3_secret_key == secreto
    assert secreto not in repr(settings) and secreto not in str(settings)
    assert "s3_bucket=" in repr(settings), "el resto de ajustes sí se ve"
