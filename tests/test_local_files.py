"""Tests del conector de ficheros locales (ingestion/local.py): descubrimiento e ids."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from normarag.ingestion.local import (
    DOC_ID_MAX_CHARS,
    SOURCE,
    discover_local_files,
    local_doc_id,
)


def test_local_doc_id_es_estable_legible_y_distingue_carpetas(tmp_path: Path) -> None:
    fichero = tmp_path / "Convenio Colectivo 2024 (Áreas).pdf"
    doc_id = local_doc_id(fichero)

    assert doc_id == local_doc_id(fichero), "misma ruta => mismo id entre ejecuciones"
    assert doc_id.startswith(f"{SOURCE}:convenio-colectivo-2024-areas-")
    assert len(doc_id.rsplit("-", 1)[1]) == 8
    assert doc_id != local_doc_id(tmp_path / "otra" / fichero.name), (
        "dos ficheros con el mismo nombre en carpetas distintas no se pisan"
    )
    assert local_doc_id(Path("~") / fichero.name) == local_doc_id(Path.home() / fichero.name)


def test_local_doc_id_cabe_en_la_columna_del_registro(tmp_path: Path) -> None:
    """``documents.id`` es String(64) en Postgres (SQLite no lo haría cumplir)."""
    doc_id = local_doc_id(tmp_path / ("x" * 200 + ".pdf"))
    assert len(doc_id) <= DOC_ID_MAX_CHARS
    assert not doc_id.rsplit("-", 1)[0].endswith("-")


def test_local_doc_id_sin_nombre_util_usa_un_generico(tmp_path: Path) -> None:
    doc_id = local_doc_id(tmp_path / "日本語.pdf")
    assert doc_id.startswith(f"{SOURCE}:documento-")


def _inbox(tmp_path: Path) -> Path:
    inbox = tmp_path / "inbox"
    (inbox / "sub").mkdir(parents=True)
    for nombre in ("b.pdf", "A.PNG", "nota.txt", ".oculto.pdf", "sub/c.tiff", "sub/d.docx"):
        (inbox / nombre).write_bytes(b"x")
    return inbox


def test_discover_recorre_el_directorio_y_filtra_por_formato(tmp_path: Path) -> None:
    inbox = _inbox(tmp_path)
    encontrados = discover_local_files([inbox])

    assert [f.path.relative_to(inbox).as_posix() for f in encontrados] == [
        "A.PNG",
        "b.pdf",
        "sub/c.tiff",
    ]
    assert [f.suffix for f in encontrados] == [".png", ".pdf", ".tiff"]
    assert all(f.doc_id == local_doc_id(f.path) for f in encontrados)
    assert encontrados[0].raw_id == encontrados[0].doc_id.removeprefix("local:")
    assert ":" not in encontrados[0].raw_id


def test_discover_sin_recursion_ignora_los_subdirectorios(tmp_path: Path) -> None:
    inbox = _inbox(tmp_path)
    assert [f.path.name for f in discover_local_files([inbox], recursive=False)] == [
        "A.PNG",
        "b.pdf",
    ]


def test_discover_no_repite_un_fichero_pasado_dos_veces(tmp_path: Path) -> None:
    inbox = _inbox(tmp_path)
    encontrados = discover_local_files([inbox / "b.pdf", inbox, str(inbox / "b.pdf")])
    assert [f.path.name for f in encontrados] == ["A.PNG", "b.pdf", "c.tiff"]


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
