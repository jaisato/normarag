"""Tests de normarag.privacy: redacción de PII, huellas e identificadores seguros."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pytest

from normarag import privacy
from normarag.ingestion.local import LocalFile, local_doc_id


@pytest.fixture()
def captura() -> None:
    """Captura de contenido activa (el conftest la apaga al terminar)."""
    privacy.set_capture_content(True)


@pytest.mark.parametrize(
    ("texto", "marcador", "dato"),
    [
        ("escribe a ana.garcia@example.com hoy", "[EMAIL]", "ana.garcia@example.com"),
        ("o a j.perez+rrhh@correo.gob.es", "[EMAIL]", "j.perez+rrhh@correo.gob.es"),
        ("mi DNI es 12345678Z", "[DNI]", "12345678Z"),
        ("DNI 12.345.678-z", "[DNI]", "12.345.678-z"),
        ("con DNI 87654321 X", "[DNI]", "87654321 X"),
        ("NIE X1234567L", "[NIE]", "X1234567L"),
        ("NIE y-1234567-x", "[NIE]", "y-1234567-x"),
        ("IBAN ES91 2100 0418 4502 0005 1332", "[IBAN]", "ES91 2100 0418 4502 0005 1332"),
        ("cuenta es9121000418450200051332", "[IBAN]", "es9121000418450200051332"),
        ("IBAN GB29 NWBK 6016 1331 9268 19", "[IBAN]", "GB29 NWBK 6016 1331 9268 19"),
        ("llama al 612 345 678", "[TELEFONO]", "612 345 678"),
        ("o al 91 123 45 67", "[TELEFONO]", "91 123 45 67"),
        ("o al +34 612345678", "[TELEFONO]", "+34 612345678"),
        ("o al 0034-612-34-56-78", "[TELEFONO]", "0034-612-34-56-78"),
        ("o a Londres, +44 20 7946 0958", "[TELEFONO]", "+44 20 7946 0958"),
    ],
)
def test_redacta_la_pii_basica(texto: str, marcador: str, dato: str) -> None:
    redactado = privacy.redact_pii(texto)
    assert marcador in redactado
    assert dato not in redactado


@pytest.mark.parametrize(
    "texto",
    [
        "Ley 39/2015, de 1 de octubre (BOE-A-2015-10565), art. 21.3",
        "una sanción de 600.000.000 euros según el Real Decreto 931/2017",
        "el plazo es de 3 meses (artículo 24) y la cuantía, 6.000 euros",
        "expediente 2024/123456 y ab12 para cada caso",
    ],
)
def test_no_redacta_referencias_normativas_ni_importes(texto: str) -> None:
    """Falsos positivos que harían ilegible un fragmento jurídico capturado."""
    assert privacy.redact_pii(texto) == texto


def test_la_huella_es_estable_truncada_y_normalizada() -> None:
    huella = privacy.fingerprint("¿Plazo  para RESOLVER?")
    assert len(huella) == privacy.FINGERPRINT_CHARS
    assert huella == privacy.fingerprint("¿plazo para resolver?")
    assert huella != privacy.fingerprint("¿plazo para recurrir?")
    esperado = hashlib.sha256("¿plazo para resolver?".encode()).hexdigest()
    assert huella == esperado[: privacy.FINGERPRINT_CHARS]


def test_atributos_de_texto_sin_captura_solo_longitud_y_huella() -> None:
    attrs = privacy.text_attributes("mi DNI es 12345678Z", limit=100)
    assert attrs == {"length": 19, "hash": privacy.fingerprint("mi DNI es 12345678Z")}
    lista = privacy.texts_attributes(["uno", "dos tres"], limit=100)
    assert lista == {"count": 2, "lengths": [3, 8]}


@pytest.mark.usefixtures("captura")
def test_atributos_de_texto_con_captura_redactados_y_truncados() -> None:
    attrs = privacy.text_attributes("mi DNI es 12345678Z " + "x" * 50, limit=20)
    assert attrs["text"] == "mi DNI es [DNI] xxxx…"
    lista = privacy.texts_attributes(["IBAN ES91 2100 0418 4502 0005 1332"], limit=100)
    assert lista["previews"] == ["IBAN [IBAN]"]


def test_safe_id_quita_el_nombre_de_los_ids_locales() -> None:
    doc_id = local_doc_id("clientes/Nómina Ana García 12345678Z.pdf")
    huella = doc_id.rsplit("-", 1)[1]
    assert "ana-garcia" in doc_id, "el id lleva el nombre: por eso no puede salir"
    assert privacy.safe_id(doc_id) == f"local:{huella}"
    assert privacy.safe_id(f"{doc_id}#art-14#c0") == f"local:{huella}#art-14#c0"
    # Los ids públicos no cambian.
    assert privacy.safe_id("BOE-A-2015-10565#a21#c0") == "BOE-A-2015-10565#a21#c0"
    assert privacy.safe_id("arxiv:2401.00001") == "arxiv:2401.00001"


@pytest.mark.usefixtures("captura")
def test_safe_id_con_captura_conserva_el_id_redactado() -> None:
    doc_id = local_doc_id("Nómina 12345678Z.pdf")
    seguro = privacy.safe_id(doc_id)
    assert seguro.startswith("local:nomina-[DNI]-")
    assert "12345678z" not in seguro


def test_describe_path_es_un_hash_comprobable() -> None:
    ruta = "/app/data/inbox/Ana García/nómina.pdf"
    descripcion = privacy.describe_path(Path(ruta))
    assert descripcion == "ruta:" + hashlib.sha256(ruta.encode()).hexdigest()[:8]
    assert privacy.describe_path(None) == "ruta:?"


@pytest.mark.usefixtures("captura")
def test_describe_path_con_captura_redacta() -> None:
    assert privacy.describe_path("/inbox/Ana 12345678Z/x.pdf") == "/inbox/Ana [DNI]/x.pdf"


def test_describe_text() -> None:
    assert privacy.describe_text("rag jurídico") == (
        f"<12 caracteres, huella {privacy.fingerprint('rag jurídico')}>"
    )
    privacy.set_capture_content(True)
    assert privacy.describe_text("dni 12345678Z") == "'dni [DNI]'"


def test_la_etiqueta_de_log_de_un_fichero_local_no_lleva_su_nombre(tmp_path: Path) -> None:
    relativa = "Ana García/Nómina 12345678Z.pdf"
    fichero = LocalFile(path=tmp_path / relativa, doc_id=local_doc_id(relativa), relative=relativa)
    etiqueta = fichero.log_label
    assert etiqueta == f"{privacy.safe_id(fichero.doc_id)} (.pdf)"
    for dato in ("Ana", "Nómina", "nomina", "12345678Z", str(tmp_path)):
        assert dato not in etiqueta
    privacy.set_capture_content(True)
    assert fichero.log_label.endswith("(Ana García/Nómina [DNI].pdf)")


def test_exception_text_retira_lo_conocido_y_redacta_la_pii() -> None:
    ruta = "/app/data/inbox/Ana García/nómina.pdf"
    try:
        try:
            raise PermissionError(13, "Permission denied", ruta)
        except PermissionError as exc:
            raise RuntimeError("al leer el fichero de ana@example.com") from exc
    except RuntimeError as exc:
        texto = privacy.exception_text(exc, secrets=[ruta, "x"])
    assert "PermissionError" in texto and "RuntimeError" in texto, "la traza se conserva"
    assert ruta not in texto and privacy.REMOVED in texto
    assert "ana@example.com" not in texto and "[EMAIL]" in texto


def test_exception_text_con_captura_conserva_el_texto_redactado() -> None:
    privacy.set_capture_content(True)
    try:
        raise ValueError("consulta: plazo para recurrir, DNI 12345678Z")
    except ValueError as exc:
        texto = privacy.exception_text(exc, secrets=["plazo para recurrir"])
    assert "plazo para recurrir" in texto
    assert "12345678Z" not in texto


def test_log_exception_no_usa_exc_info(caplog: pytest.LogCaptureFixture) -> None:
    """Con ``exc_info`` el formateador imprimiría el mensaje original."""
    log = logging.getLogger("normarag.test")
    try:
        raise RuntimeError("SECRETO_CENTINELA")
    except RuntimeError as exc:
        with caplog.at_level(logging.ERROR, logger="normarag.test"):
            privacy.log_exception(log, "Fallo", exc, secrets=["SECRETO_CENTINELA"])
    [registro] = caplog.records
    assert registro.exc_info is None
    assert "Fallo" in caplog.text and "RuntimeError" in caplog.text
    assert "SECRETO_CENTINELA" not in caplog.text
