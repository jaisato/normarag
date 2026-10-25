"""Tests de normarag.privacy: redacción de PII, huellas e identificadores seguros."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import shutil
import subprocess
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
        # IBAN con la cuenta agrupada 4-4-2-10, o con «ES» separado.
        ("IBAN ES91 2100 0418 45 0200051332", "[IBAN]", "0200051332"),
        ("IBAN ES 91 2100 0418 4502 0005 1332", "[IBAN]", "0418 4502"),
        # Cuenta (CCC) de 20 cifras sin «ES», con sus dígitos de control.
        ("cuenta 2100 0418 45 0200051332", "[CUENTA]", "0200051332"),
        ("cuenta 21000418450200051332", "[CUENTA]", "21000418450200051332"),
        ("cuenta 2100-0418-4502-0005-1332", "[CUENTA]", "0418-4502"),
        # DNI de 7 cifras, con espacios de millar y pegado al texto.
        ("DNI 1234567L (sin cero inicial)", "[DNI]", "1234567"),
        ("con DNI nº 12 345 678 Z", "[DNI]", "345 678"),
        ("DNI12345678Z", "[DNI]", "12345678"),
        ("dni 1.234.567-l", "[DNI]", "234.567"),
        # NIE del formato antiguo (8 cifras).
        ("NIE X12345678L", "[NIE]", "12345678"),
        ("NIE Z 1234567 R", "[NIE]", "1234567"),
        # Email con letras acentuadas.
        ("escribe a josé.garcía@correo.es", "[EMAIL]", "garc"),
        ("o a MARÍA.NÚÑEZ@CORREO.GOB.ES", "[EMAIL]", "NÚÑEZ"),
        # Teléfono con puntos, detrás del prefijo o de «tel.», «móvil»...
        ("tel. 612.345.678", "[TELEFONO]", "345.678"),
        ("+34 612.345.678", "[TELEFONO]", "345.678"),
        ("Teléfono: 912.345.678", "[TELEFONO]", "345.678"),
        # IBAN con puntos y teléfono con el primer grupo entre paréntesis.
        ("IBAN ES91.2100.0418.4502.0005.1332", "[IBAN]", "0418.4502"),
        ("es91.2100.0418.45.0200051332", "[IBAN]", "0200051332"),
        ("llamad al +34 (612) 345 678", "[TELEFONO]", "345 678"),
        ("o al 0034 (912) 34 56 78", "[TELEFONO]", "34 56 78"),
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
        # Importes con un «y» o una «a» detrás: no es la letra de control.
        "importes de 1.234.567 y 2.345.678 euros",
        "artículo 1234567 a)",
        # Un importe con puntos sin «tel.» ni prefijo delante no es un teléfono.
        "una partida de 612.345.678 euros",
        # Veinte cifras cuyos dígitos de control no cuadran no son una cuenta.
        "los ejercicios 2021 2022 2023 2024 2025",
        "el expediente 12345678901234567890",
        # Paréntesis y puntos sin el prefijo +34 no son un teléfono ni un IBAN.
        "artículo 612 (612) 345 678 del texto refundido",
        "un importe de 1.234.567.890.123 euros",
        # Seudónimos hexadecimales de este módulo: 7 cifras y una letra dentro
        # del hash no son un DNI (antes salía «ruta:cedf[DNI]»).
        "ruta:cedf2572542c y ruta:c9ed380f30d3 (local:cb4b0a839480)",
        "ruta:78bfd3062065 y ruta:32e667e2cf92",
    ],
)
def test_no_redacta_referencias_normativas_ni_importes(texto: str) -> None:
    """Falsos positivos que harían ilegible un fragmento jurídico capturado."""
    assert privacy.redact_pii(texto) == texto


CLAVE = "clave-del-despliegue-de-prueba"


def _hmac(datos: bytes, caracteres: int, clave: str = CLAVE) -> str:
    return hmac.new(clave.encode(), datos, hashlib.sha256).hexdigest()[:caracteres]


def test_la_huella_es_un_hmac_truncado_y_normalizado_con_la_clave_del_despliegue() -> None:
    privacy.set_hash_key(CLAVE)
    huella = privacy.fingerprint("¿Plazo  para RESOLVER?")
    assert len(huella) == privacy.FINGERPRINT_CHARS
    assert huella == privacy.fingerprint("¿plazo para resolver?")
    assert huella != privacy.fingerprint("¿plazo para recurrir?")
    assert huella == _hmac("¿plazo para resolver?".encode(), privacy.FINGERPRINT_CHARS)
    # Sin la clave, el sha256 de la consulta ya no la delata (diccionario).
    assert huella != hashlib.sha256("¿plazo para resolver?".encode()).hexdigest()[:16]
    privacy.set_hash_key("otra-clave")
    assert privacy.fingerprint("¿plazo para resolver?") != huella


def test_sin_clave_la_huella_es_de_este_proceso() -> None:
    """Sin NORMARAG_TELEMETRY_HASH_KEY, una clave aleatoria por proceso (estable
    dentro de él) que no coincide con la de ningún despliegue."""
    privacy.set_hash_key(None)
    assert not privacy.hash_key_configured()
    huella = privacy.fingerprint("plazo")
    assert privacy.fingerprint("plazo") == huella, "estable dentro del proceso"
    privacy.set_hash_key(CLAVE)
    assert privacy.hash_key_configured()
    privacy.set_hash_key(None)
    assert privacy.fingerprint("plazo") not in (huella, _hmac(b"plazo", 16)), "otra clave nueva"


def test_configure_privacy_fija_la_clave_o_avisa(caplog: pytest.LogCaptureFixture) -> None:
    from normarag.config import Settings
    from normarag.observability import configure_privacy

    with caplog.at_level(logging.WARNING, logger="normarag.observability"):
        configure_privacy(Settings(_env_file=None, telemetry_hash_key=CLAVE))
    assert privacy.hash_key_configured() and "TELEMETRY_HASH_KEY" not in caplog.text
    assert CLAVE not in repr(Settings(_env_file=None, telemetry_hash_key=CLAVE))
    with caplog.at_level(logging.WARNING, logger="normarag.observability"):
        configure_privacy(Settings(_env_file=None))
    assert not privacy.hash_key_configured()
    assert "NORMARAG_TELEMETRY_HASH_KEY no está definida" in caplog.text


def test_atributos_de_texto_sin_captura_solo_longitud_y_huella() -> None:
    attrs = privacy.text_attributes("mi DNI es 12345678Z", limit=100)
    assert attrs == {"length": 19, "hash": privacy.fingerprint("mi DNI es 12345678Z")}
    lista = privacy.texts_attributes(["uno", "dos tres"], limit=100)
    assert lista == {"count": 2, "lengths": [3, 8]}


def test_preview_redacta_solo_lo_que_cabe_mas_un_margen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fragmento de 5 000 caracteres capturado en 300 no pasa entero por los
    patrones; un DNI que cruza el corte se reconoce entero."""
    redactados: list[int] = []
    original = privacy.redact_pii

    def contar(texto: str) -> str:
        redactados.append(len(texto))
        return original(texto)

    monkeypatch.setattr(privacy, "redact_pii", contar)
    texto = "x" * 95 + " DNI 12345678Z " + "y" * 5000
    vista = privacy.preview(texto, 100)
    assert redactados == [100 + privacy._REDACTION_MARGIN]
    assert vista.endswith("…") and len(vista) == 101
    assert "1234" not in vista, "ni medio DNI"
    # Si la redacción lo deja por debajo del límite, se sigue marcando el corte.
    assert privacy.preview("DNI 12345678Z " * 20, 100).endswith("…")
    assert privacy.preview("DNI 12345678Z", 100) == "DNI [DNI]"


@pytest.mark.usefixtures("captura")
def test_atributos_de_texto_con_captura_redactados_y_truncados() -> None:
    attrs = privacy.text_attributes("mi DNI es 12345678Z " + "x" * 50, limit=20)
    assert attrs["text"] == "mi DNI es [DNI] xxxx…"
    lista = privacy.texts_attributes(["IBAN ES91 2100 0418 4502 0005 1332"], limit=100)
    assert lista["previews"] == ["IBAN [IBAN]"]


def test_safe_id_quita_el_nombre_de_los_ids_locales() -> None:
    privacy.set_hash_key(CLAVE)
    doc_id = local_doc_id("clientes/Nómina CENTINELA_NOMBRE 12345678Z.pdf")
    assert "centinela-nombre" in doc_id, "el id lleva el nombre: por eso no puede salir"
    seudonimo = "local:" + _hmac(doc_id.encode(), privacy.PSEUDONYM_CHARS)
    assert privacy.safe_id(doc_id) == seudonimo
    assert privacy.safe_id(f"{doc_id}#art-14#c0") == f"{seudonimo}#art-14#c0"
    assert doc_id.rsplit("-", 1)[1] not in seudonimo, "ni el hash sin clave del id"
    # Los ids públicos no cambian.
    assert privacy.safe_id("BOE-A-2015-10565#a21#c0") == "BOE-A-2015-10565#a21#c0"
    assert privacy.safe_id("arxiv:2401.00001") == "arxiv:2401.00001"


@pytest.mark.usefixtures("captura")
def test_safe_id_con_captura_conserva_el_id_redactado() -> None:
    doc_id = local_doc_id("Nómina 12345678Z.pdf")
    seguro = privacy.safe_id(doc_id)
    assert seguro.startswith("local:nomina-[DNI]-")
    assert "12345678z" not in seguro


def test_describe_path_es_un_hmac_de_la_ruta_normalizada() -> None:
    privacy.set_hash_key(CLAVE)
    ruta = "/app/data/inbox/CENTINELA_CARPETA/nómina.pdf"
    descripcion = privacy.describe_path(Path(ruta))
    assert descripcion == "ruta:" + _hmac(ruta.encode(), privacy.PSEUDONYM_CHARS)
    for variante in (ruta.replace("/inbox/", "/inbox//"), ruta.replace("/inbox/", "/inbox/./")):
        assert privacy.describe_path(variante) == descripcion, "normalizada como pathlib"
    assert privacy.describe_path("/app/data/inbox/") == privacy.describe_path("/app/data/inbox")
    assert privacy.describe_path(None) == "ruta:?"


@pytest.mark.skipif(shutil.which("openssl") is None, reason="requiere openssl")
def test_la_receta_del_readme_con_openssl_da_el_mismo_seudonimo() -> None:
    """``printf %s RUTA | openssl dgst -sha256 -hmac "$NORMARAG_TELEMETRY_HASH_KEY"``."""
    privacy.set_hash_key(CLAVE)
    ruta = "/app/data/inbox/CENTINELA_CARPETA/nómina.pdf"
    salida = subprocess.run(
        ["openssl", "dgst", "-sha256", "-hmac", CLAVE],
        input=ruta.encode(),
        capture_output=True,
        check=True,
    ).stdout.decode()
    assert privacy.describe_path(ruta) == "ruta:" + salida.split("= ")[-1].strip()[:12]


def test_la_orden_de_seudonimos_del_operador(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``python -m normarag.privacy``: ruta, id y huella con la clave del despliegue,
    y el documento del registro detrás de un ``local:<hex>`` de un log."""
    from normarag.ingestion.registry import IngestionRegistry

    dsn = f"sqlite:///{tmp_path / 'registro.db'}"
    monkeypatch.setenv("NORMARAG_POSTGRES_DSN", dsn)
    monkeypatch.chdir(tmp_path)  # sin un .env del desarrollador
    assert privacy.main(["ruta", "/app/data/inbox"]) == 2, "sin clave no sirve"
    assert "NORMARAG_TELEMETRY_HASH_KEY" in capsys.readouterr().err

    monkeypatch.setenv("NORMARAG_TELEMETRY_HASH_KEY", CLAVE)
    doc_id = local_doc_id("clientes/Nomina CENTINELA.pdf")
    registro = IngestionRegistry(dsn)
    registro.register_pending(doc_id, source="local", sha256="x", title="t")
    registro.mark_error(doc_id, "detalle")
    registro.register_pending("BOE-A-2015-10565", source="boe", sha256="y")

    assert privacy.main(["ruta", "/app/data/inbox"]) == 0
    assert capsys.readouterr().out == (
        f"ruta:{_hmac(b'/app/data/inbox', 12)}\t/app/data/inbox\n"
    )
    assert privacy.main(["huella", "¿Plazo  para recurrir?"]) == 0
    assert capsys.readouterr().out.startswith(_hmac("¿plazo para recurrir?".encode(), 16))
    assert privacy.main(["id", doc_id]) == 0
    seudonimo = capsys.readouterr().out.split("\t")[0]
    assert seudonimo == "local:" + _hmac(doc_id.encode(), 12)

    assert privacy.main(["buscar", f"{seudonimo}#art-3"]) == 0
    assert capsys.readouterr().out == f"{seudonimo}\t{doc_id}\terror\n"
    assert privacy.main(["buscar", "local:000000000000"]) == 1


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
    secreto = MENSAJE  # en un dato, no en la línea de código del marco
    try:
        raise RuntimeError(secreto)
    except RuntimeError as exc:
        with caplog.at_level(logging.ERROR, logger="normarag.test"):
            privacy.log_exception(log, "Fallo", exc, secrets=[secreto])
    [registro] = caplog.records
    assert registro.exc_info is None
    assert "Fallo" in caplog.text and "RuntimeError" in caplog.text
    assert secreto not in caplog.text


@pytest.mark.parametrize(
    ("texto", "sobrerredactado"),
    [
        # Lo que la redacción se lleva de más (README > Observabilidad y privacidad).
        ("expediente 612345678", "expediente [TELEFONO]"),
        ("importe 700000000 euros", "importe [TELEFONO] euros"),
        ("ISBN 978-84-340-2345-6", "ISBN 978-[TELEFONO]-6"),
        # Un importe con «y» o «a» detrás cuando la letra es justo la de control.
        ("pagó 4.000.005 y luego", "pagó [DNI] luego"),
    ],
)
def test_lo_que_se_sobrerredacta_esta_documentado(texto: str, sobrerredactado: str) -> None:
    """Falsos positivos conocidos: el README los enumera. Si alguno deja de
    redactarse, hay que quitarlo de allí."""
    assert privacy.redact_pii(texto) == sobrerredactado
    assert privacy._DNI_LETTERS[4000005 % 23] == "Y"


def test_scrub_no_toca_los_marcos_ni_parte_de_una_palabra() -> None:
    """Con la consulta «rag», los marcos salían como ``norma[retirado]/...``: además
    de desfigurar la traza, delataba qué se había consultado. Los marcos son rutas
    y líneas de código; un texto corto solo se retira como palabra entera."""
    try:
        privacy.fingerprint(None)  # type: ignore[arg-type] - falla en un marco de normarag
    except AttributeError as exc:
        texto = privacy.exception_text(exc, secrets=["rag", "text", "fingerprint"])
    assert f"normarag{os.sep}privacy.py" in texto and "in fingerprint" in texto
    assert "text.split()" in texto, "la línea de código, intacta"
    assert privacy.REMOVED not in texto

    class ErrorPropio(privacy.SafeMessageError):
        pass

    mensaje = "la consulta rag no vale; normarag, paragraph y drag quedan"
    texto = privacy.exception_text(_lanzar(ErrorPropio(mensaje)), secrets=["rag"])
    assert texto.endswith(
        "ErrorPropio: la consulta [retirado] no vale; normarag, paragraph y drag quedan"
    )
    # Un texto largo se sigue retirando aunque vaya pegado a otro.
    largo = "CENTINELA_CONSULTA_LARGA"
    texto = privacy.exception_text(_lanzar(ErrorPropio(f"x{largo}y")), secrets=[largo])
    assert texto.endswith("ErrorPropio: x[retirado]y")


def test_scrub_ignora_los_textos_de_menos_de_tres_caracteres() -> None:
    assert privacy.scrub("ab a abc", ["ab", "a", ""]) == "ab a abc"
    assert privacy.scrub("abc xabc", ["abc"]) == "[retirado] xabc"


def test_los_seudonimos_no_se_redactan_como_dni() -> None:
    """Un seudónimo de ruta o de id debe salir intacto del saneado de PII: es lo
    que el operador busca con ``python -m normarag.privacy``. Con la regla anterior
    del DNI, un porcentaje apreciable de hashes perdía su parte central."""
    rotos = [
        texto
        for i in range(3000)
        if privacy.redact_pii(texto := f"ruta:{_hmac(str(i).encode(), 12)}") != texto
    ]
    assert rotos == []
