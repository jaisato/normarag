"""Tests del conector de ficheros locales (ingestion/local.py): descubrimiento, ids y lectura."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import pytest

from normarag.ingestion.local import (
    DOC_ID_MAX_CHARS,
    SOURCE,
    FileTooLargeError,
    discover_local_files,
    local_doc_id,
    printable_name,
    read_local_file,
)
from normarag.processing.ocr import InvalidDocumentError

# --- identificador ---------------------------------------------------------------


def test_local_doc_id_es_estable_legible_y_distingue_carpetas() -> None:
    doc_id = local_doc_id("Convenio Colectivo 2024 (Áreas).pdf")

    assert doc_id == local_doc_id("Convenio Colectivo 2024 (Áreas).pdf"), "mismo id siempre"
    assert doc_id.startswith(f"{SOURCE}:convenio-colectivo-2024-areas-")
    assert len(doc_id.rsplit("-", 1)[1]) == 8
    assert doc_id != local_doc_id("otra/Convenio Colectivo 2024 (Áreas).pdf"), (
        "dos ficheros con el mismo nombre en carpetas distintas de la raíz no se pisan"
    )


def test_el_id_no_depende_de_donde_este_la_raiz(tmp_path: Path) -> None:
    """Regresión: el id salía de la ruta absoluta.

    El mismo buzón visto desde el host (``data/inbox``) y desde el contenedor
    (``/app/data/inbox``), o movido a otra carpeta, daba ids distintos: el
    mismo documento se indexaba dos veces.
    """
    for raiz in (tmp_path / "host" / "data" / "inbox", tmp_path / "app" / "data" / "inbox"):
        (raiz / "2024").mkdir(parents=True)
        (raiz / "2024" / "convenio.pdf").write_bytes(b"%PDF")

    desde_host = discover_local_files([tmp_path / "host" / "data" / "inbox"])
    desde_contenedor = discover_local_files([tmp_path / "app" / "data" / "inbox"])

    assert [f.doc_id for f in desde_host] == [f.doc_id for f in desde_contenedor]
    assert desde_host[0].relative == "2024/convenio.pdf"
    assert desde_host[0].doc_id == local_doc_id("2024/convenio.pdf")


def test_local_doc_id_cabe_en_la_columna_del_registro() -> None:
    """``documents.id`` es String(64) en Postgres (SQLite no lo haría cumplir)."""
    doc_id = local_doc_id("x" * 200 + ".pdf")
    assert len(doc_id) <= DOC_ID_MAX_CHARS
    assert not doc_id.rsplit("-", 1)[0].endswith("-")


def test_local_doc_id_sin_nombre_util_usa_un_generico() -> None:
    assert local_doc_id("日本語.pdf").startswith(f"{SOURCE}:documento-")


def test_un_nombre_que_no_es_utf8_no_tumba_el_descubrimiento(tmp_path: Path) -> None:
    """Regresión: ``str(ruta).encode("utf-8")`` fallaba con los *surrogates* de un
    nombre en Latin-1, fuera del try por fichero, y tumbaba el lote entero."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    nombre = os.fsdecode(b"resoluci\xf3n.pdf")  # "resolución" en Latin-1
    (inbox / nombre).write_bytes(b"%PDF")
    (inbox / "otro.pdf").write_bytes(b"%PDF")

    encontrados = discover_local_files([inbox])

    assert len(encontrados) == 2
    raro = next(f for f in encontrados if f.path.name == nombre)
    assert raro.doc_id.startswith(f"{SOURCE}:resolucin-")
    # Lo que va al registro, al payload y a los logs es UTF-8 válido.
    assert raro.name == "resoluci�n.pdf" and raro.title == "resoluci�n"
    raro.name.encode("utf-8")
    assert printable_name("normal.pdf") == "normal.pdf"


# --- descubrimiento ----------------------------------------------------------------


def _inbox(tmp_path: Path) -> Path:
    inbox = tmp_path / "inbox"
    (inbox / "sub").mkdir(parents=True)
    for nombre in ("b.pdf", "A.PNG", "nota.txt", ".oculto.pdf", "sub/c.tiff", "sub/d.docx"):
        (inbox / nombre).write_bytes(b"x")
    return inbox


def test_discover_recorre_el_directorio_y_filtra_por_formato(tmp_path: Path) -> None:
    inbox = _inbox(tmp_path)
    encontrados = discover_local_files([inbox])

    assert [f.path.relative_to(inbox.resolve()).as_posix() for f in encontrados] == [
        "A.PNG",
        "b.pdf",
        "sub/c.tiff",
    ]
    assert [f.suffix for f in encontrados] == [".png", ".pdf", ".tiff"]
    assert all(f.doc_id == local_doc_id(f.relative) for f in encontrados)
    assert encontrados[0].raw_id == encontrados[0].doc_id.removeprefix("local:")
    assert ":" not in encontrados[0].raw_id


def test_discover_sin_recursion_ignora_los_subdirectorios(tmp_path: Path) -> None:
    inbox = _inbox(tmp_path)
    assert [f.path.name for f in discover_local_files([inbox], recursive=False)] == [
        "A.PNG",
        "b.pdf",
    ]


def test_discover_no_entra_en_directorios_ocultos(tmp_path: Path) -> None:
    inbox = _inbox(tmp_path)
    (inbox / ".git" / "objetos").mkdir(parents=True)
    (inbox / ".git" / "objetos" / "escaneo.pdf").write_bytes(b"x")
    (inbox / ".Trash").mkdir()
    (inbox / ".Trash" / "borrado.png").write_bytes(b"x")

    nombres = [f.path.name for f in discover_local_files([inbox])]

    assert "escaneo.pdf" not in nombres and "borrado.png" not in nombres


def test_discover_ignora_enlaces_que_salen_de_la_raiz(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Un enlace en el buzón no puede traer ficheros de otra parte del servidor."""
    inbox = _inbox(tmp_path)
    fuera = tmp_path / "fuera"
    (fuera / "carpeta").mkdir(parents=True)
    (fuera / "secreto.png").write_bytes(b"x")
    (fuera / "carpeta" / "otro.pdf").write_bytes(b"x")
    (inbox / "enlace.png").symlink_to(fuera / "secreto.png")
    (inbox / "carpeta-enlazada").symlink_to(fuera / "carpeta", target_is_directory=True)
    (inbox / "interno.pdf").symlink_to(inbox / "b.pdf")  # dentro de la raíz: vale

    with caplog.at_level(logging.WARNING, logger="normarag.ingestion.local"):
        encontrados = discover_local_files([inbox])

    rutas = {f.path for f in encontrados}
    assert (fuera / "secreto.png").resolve() not in rutas
    assert (fuera / "carpeta" / "otro.pdf").resolve() not in rutas, "no sigue enlaces a dirs"
    assert (inbox / "b.pdf").resolve() in rutas
    assert len(encontrados) == 3, "el enlace interno no duplica b.pdf"
    assert "fuera de" in caplog.text


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="requiere enlaces simbólicos")
def test_un_enlace_en_bucle_se_ignora_sin_abortar_el_lote(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """``resolve()`` lanza RuntimeError (Python 3.12) u OSError con un enlace que
    apunta a sí mismo: abortaba el descubrimiento y el mensaje llevaba la ruta."""
    inbox = _inbox(tmp_path) / "CENTINELA_CARPETA"
    inbox.mkdir()
    (inbox / "bueno.pdf").write_bytes(b"%PDF")
    bucle = inbox / "bucle CENTINELA.pdf"
    bucle.symlink_to(bucle)

    with caplog.at_level(logging.WARNING, logger="normarag.ingestion.local"):
        encontrados = discover_local_files([inbox])

    assert [f.path.name for f in encontrados] == ["bueno.pdf"]
    assert "no se puede resolver" in caplog.text and "ruta:" in caplog.text
    assert "CENTINELA" not in caplog.text


def test_discover_no_repite_un_fichero_pasado_dos_veces(tmp_path: Path) -> None:
    inbox = _inbox(tmp_path)
    encontrados = discover_local_files([inbox / "b.pdf", inbox, str(inbox / "b.pdf")])
    assert [f.path.name for f in encontrados] == ["A.PNG", "b.pdf", "c.tiff"]


def test_dos_raices_con_la_misma_ruta_relativa_son_un_error(tmp_path: Path) -> None:
    """Tendrían el mismo id: el segundo pisaría al primero en el índice."""
    for raiz in ("a", "b"):
        (tmp_path / raiz).mkdir()
        (tmp_path / raiz / "convenio.pdf").write_bytes(b"x")
    with pytest.raises(ValueError, match="mismo identificador"):
        discover_local_files([tmp_path / "a", tmp_path / "b"])
    # Desde una raíz común, las rutas relativas (y los ids) ya difieren.
    assert len(discover_local_files([tmp_path])) == 2


def test_discover_fichero_suelto_con_formato_no_admitido_es_error(tmp_path: Path) -> None:
    inbox = _inbox(tmp_path)
    with pytest.raises(ValueError, match=r"Formato no admitido.*\.pdf"):
        discover_local_files([inbox / "nota.txt"])


def test_discover_ruta_inexistente_es_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_local_files([tmp_path / "no-existe"])


def test_discover_directorio_sin_ficheros_admitidos_avisa_y_devuelve_vacio(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    vacio = tmp_path / "vacio"
    vacio.mkdir()
    (vacio / "leeme.txt").write_text("hola", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="normarag.ingestion.local"):
        assert discover_local_files([vacio]) == []
    assert "Sin ficheros admitidos" in caplog.text


# --- lectura -----------------------------------------------------------------------


def test_read_local_file_comprueba_el_tamano_antes_de_leer(tmp_path: Path) -> None:
    fichero = tmp_path / "grande.pdf"
    fichero.write_bytes(b"x" * 2048)

    assert read_local_file(fichero, max_bytes=4096) == b"x" * 2048
    with pytest.raises(FileTooLargeError) as excinfo:
        read_local_file(fichero, max_bytes=1024)
    assert excinfo.value.size == 2048
    assert isinstance(excinfo.value, InvalidDocumentError)
    assert "NORMARAG_LOCAL_MAX_FILE_MB" in str(excinfo.value)


def test_read_local_file_no_sigue_enlaces(tmp_path: Path) -> None:
    """Entre el descubrimiento y la lectura el fichero podría cambiarse por un enlace."""
    (tmp_path / "real.pdf").write_bytes(b"x")
    (tmp_path / "enlace.pdf").symlink_to(tmp_path / "real.pdf")
    with pytest.raises(OSError):
        read_local_file(tmp_path / "enlace.pdf", max_bytes=1024)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requiere FIFOs (POSIX)")
def test_read_local_file_no_se_bloquea_con_una_fifo(tmp_path: Path) -> None:
    """Sin O_NONBLOCK, abrir una FIFO sin escritor dejaba al worker esperando."""
    fifo = tmp_path / "trampa.pdf"
    os.mkfifo(fifo)
    with pytest.raises(InvalidDocumentError, match="no es un fichero regular"):
        read_local_file(fifo, max_bytes=1024)


def test_el_error_de_ids_repetidos_no_nombra_los_ficheros(tmp_path: Path) -> None:
    """Son ficheros encontrados en el buzón, no rutas que escribió el operador: el
    mensaje los nombra por su seudónimo, y es seguro (sale igual en el log del worker)."""
    from normarag import privacy
    from normarag.ingestion.local import DuplicateLocalIdError

    privacy.set_hash_key("clave-del-despliegue-de-prueba")
    for raiz in ("Ana CENTINELA", "Luis CENTINELA"):
        (tmp_path / raiz).mkdir()
        (tmp_path / raiz / "Nomina CENTINELA.pdf").write_bytes(b"x")
    with pytest.raises(DuplicateLocalIdError) as fallo:
        discover_local_files([tmp_path / "Ana CENTINELA", tmp_path / "Luis CENTINELA"])
    mensaje = str(fallo.value)
    assert "centinela" not in mensaje.lower() and str(tmp_path) not in mensaje
    assert re.fullmatch(
        r"ruta:[0-9a-f]{12} y ruta:[0-9a-f]{12} tendrían el mismo identificador "
        r"\(local:[0-9a-f]{12}\): .*",
        mensaje,
    )
    assert isinstance(fallo.value, ValueError) and isinstance(fallo.value, privacy.SafeMessageError)
    assert privacy.exception_text(fallo.value).endswith(mensaje), "el mensaje sobrevive al saneado"
