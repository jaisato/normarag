"""Tests de normarag.privacy: redacción de PII, huellas e identificadores seguros."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from urllib.parse import quote_plus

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


#: Los centinelas van en datos, no en el código: los marcos de una traza
#: saneada llevan las líneas de código, y en un test serían falsos positivos.
RUTA = "/app/data/inbox/CENTINELA_CARPETA/CENTINELA_NOMBRE.pdf"
MENSAJE = "CENTINELA_MENSAJE"
CONTEXTO = "CENTINELA_CONTEXTO"


def _lanzar(exc: BaseException) -> BaseException:
    """``exc`` con su traza, como llega a un ``except``."""
    try:
        raise exc
    except BaseException as capturada:  # noqa: BLE001
        return capturada


def test_exception_text_sin_captura_no_lleva_mensajes_ajenos() -> None:
    """Tipos, marcos y la cadena; ni un mensaje de excepción ajena, aunque nadie
    haya dicho qué textos retirar."""

    def leer() -> None:
        raise PermissionError(13, "Permission denied", RUTA)

    try:
        try:
            leer()
        except PermissionError as exc:
            raise RuntimeError(f"{MENSAJE} al leer {RUTA!r}") from exc
    except RuntimeError as exc:
        texto = privacy.exception_text(exc)
    assert "CENTINELA" not in texto
    assert "PermissionError: [Errno 13] Permission denied" in texto, "el errno sí sale"
    assert "RuntimeError: <mensaje omitido>" in texto
    assert "direct cause of the following exception" in texto, "la cadena se conserva"
    assert ', in leer' in texto and "raise PermissionError" in texto, "los marcos, también"


def test_exception_text_respeta_from_none_y_el_contexto() -> None:
    try:
        try:
            raise ValueError(CONTEXTO)
        except ValueError:
            raise KeyError(MENSAJE)  # noqa: B904 - el contexto es lo que se prueba
    except KeyError as exc:
        texto = privacy.exception_text(exc)
    assert "During handling of the above exception" in texto
    assert "ValueError: <mensaje omitido>" in texto and "KeyError: <mensaje omitido>" in texto

    try:
        try:
            raise ValueError(CONTEXTO)
        except ValueError:
            raise KeyError(MENSAJE) from None
    except KeyError as exc:
        texto = privacy.exception_text(exc)
    assert "ValueError" not in texto, "from None suprime el contexto, como en Python"
    assert "CENTINELA" not in texto


def test_exception_text_un_oserror_sale_sin_rutas_y_con_su_errno() -> None:
    """``OSError.__str__`` escribe ``repr(filename)``: con comillas o bytes que no
    son UTF-8, la ruta sale escapada y no casa con el texto conocido."""
    nombres = [
        "/inbox/CENTINELA_DIR/Nomina \"CENTINELA_A\" O'CENTINELA_B.pdf",
        os.fsdecode(b"/inbox/CENTINELA_DIR/N\xf3mina CENTINELA_LATIN1.pdf"),
    ]
    for nombre in nombres:
        exc = _lanzar(PermissionError(13, "Permission denied", nombre, None, nombre + ".bak"))
        texto = privacy.exception_text(exc)
        assert "CENTINELA" not in texto and "Errno 13] Permission denied" in texto
    # Un texto propio en lugar del del sistema (una biblioteca puede ponerlo): solo el número.
    exc = _lanzar(OSError(5, f"fallo al leer {RUTA}"))
    assert privacy.exception_text(exc).endswith("OSError: [Errno 5]")
    # Sin errno (``FileNotFoundError(ruta)``), como cualquier otra.
    exc = _lanzar(FileNotFoundError(RUTA))
    assert privacy.exception_text(exc).endswith("FileNotFoundError: <mensaje omitido>")


def test_exception_text_conserva_los_mensajes_seguros_y_el_estado_http() -> None:
    class ErrorPropio(privacy.SafeMessageError):
        pass

    class ErrorDelProveedor(Exception):
        status_code = 400

    assert privacy.exception_text(_lanzar(ErrorPropio("arXiv respondió 503"))).endswith(
        "ErrorPropio: arXiv respondió 503"
    )
    texto = privacy.exception_text(_lanzar(ErrorDelProveedor(f"CENTINELA {RUTA}")))
    assert texto.endswith("ErrorDelProveedor: <mensaje omitido> (estado HTTP 400)")


def test_exception_text_grupos_de_excepciones() -> None:
    grupo = _lanzar(
        ExceptionGroup("CENTINELA_GRUPO", [ValueError("CENTINELA_1"), OSError(5, "x", "CENTINELA")])
    )
    texto = privacy.exception_text(grupo)
    assert "CENTINELA" not in texto
    assert "ExceptionGroup: <mensaje omitido>" in texto
    assert "ValueError: <mensaje omitido>" in texto and "OSError: [Errno 5]" in texto


def test_exception_text_no_se_cuelga_con_una_cadena_circular() -> None:
    primera, segunda = ValueError("CENTINELA_1"), KeyError("CENTINELA_2")
    primera.__context__, segunda.__context__ = segunda, primera
    texto = privacy.exception_text(primera)
    assert texto.count("<mensaje omitido>") == 2


@pytest.mark.parametrize(
    "eco",
    [
        # openai.APIStatusError: f"Error code: {status} - {body}", con body un dict.
        lambda prompt: f"Error code: 400 - {({'error': {'prompt': prompt}})}",
        # LiteLLM y otros: el cuerpo del error en JSON (ensure_ascii o no).
        lambda prompt: json.dumps({"messages": [{"content": prompt}]}),
        lambda prompt: json.dumps({"messages": [{"content": prompt}]}, ensure_ascii=False),
        lambda prompt: repr(prompt.encode()),
    ],
)
def test_scrub_retira_los_textos_conocidos_escapados(eco) -> None:
    """Los textos conocidos se retiran también escapados, saltos de línea incluidos
    (segunda capa: con la captura apagada el mensaje ya no sale)."""
    pregunta = "CENTINELA_CONSULTA: me han despedido.\n¿Qué me corresponde? O'Neil dijo \"no\""
    fragmento = "CENTINELA_FRAGMENTO: nómina.\nSalario base: 2.100 euros."
    prompt = f"Contexto:\n{fragmento}\n\nPregunta: {pregunta}"
    texto = privacy.scrub(eco(prompt), [pregunta, fragmento])
    assert "CENTINELA" not in texto
    assert privacy.REMOVED in texto


def test_scrub_retira_una_ruta_que_no_es_utf8_y_la_url_codificada() -> None:
    ruta = os.fsdecode(b"/inbox/N\xf3mina CENTINELA.pdf")
    url = f"GET /x?q={quote_plus(ruta, errors='surrogateescape')}"
    for mensaje in (repr(ruta), repr(os.fsencode(ruta)), url):
        assert "CENTINELA" not in privacy.scrub(mensaje, [ruta])


def test_exception_text_con_captura_conserva_el_texto_redactado() -> None:
    privacy.set_capture_content(True)
    try:
        raise ValueError("consulta: plazo para recurrir, DNI 12345678Z")
    except ValueError as exc:
        texto = privacy.exception_text(exc, secrets=["plazo para recurrir"])
    assert "plazo para recurrir" in texto
    assert "12345678Z" not in texto


def test_error_type_como_la_telemetria_de_fastapi() -> None:
    from fastapi.telemetry._api import _exception_type

    for exc in (RuntimeError("x"), privacy.SafeMessageError("x"), json.JSONDecodeError("x", "", 0)):
        assert privacy.error_type(exc) == _exception_type(exc)
    assert privacy.error_type(RuntimeError()) == "RuntimeError"
    assert privacy.error_type(privacy.SafeMessageError()) == "normarag.privacy.SafeMessageError"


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
