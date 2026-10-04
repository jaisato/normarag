"""Tests de la extracción de texto de PDF e imágenes con OCR opcional (processing/ocr.py).

El motor OCR se simula: el CI no tiene tesseract. La lectura del PDF (capa de
texto y rasterizado) sí es real, con pypdfium2 y Pillow (grupo ``ocr``, que el
grupo ``dev`` incluye). El único test que ejecuta Tesseract de verdad se omite
cuando el binario (o su idioma español) no está instalado.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from normarag.config import Settings
from normarag.processing import ocr
from normarag.processing.ocr import (
    ExtractedText,
    OcrError,
    OcrUnavailableError,
    TesseractEngine,
    build_ocr_engine,
    clean_extracted_text,
    extract_document_text,
    extract_image_text,
    extract_pdf_text,
    require_pdf_support,
    text_layer_is_usable,
)

#: Firma del fixture ``pdf_builder`` (conftest): páginas -> bytes del PDF.
PdfBuilder = Callable[[Sequence[Sequence[str]]], bytes]


class FakeEngine:
    """Motor simulado: devuelve siempre el mismo texto y anota lo que recibe."""

    def __init__(self, text: str = "Texto reconocido por el OCR simulado.") -> None:
        self.text = text
        self.calls: list[tuple[bytes, str]] = []

    def recognize(self, image: bytes, *, suffix: str = ".png") -> str:
        self.calls.append((image, suffix))
        return self.text


def _settings(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)


# --- limpieza y heurística de la capa de texto -------------------------------


def test_clean_extracted_text_normaliza_ligaduras_guiones_y_espacios() -> None:
    texto = (
        "ﬁnal de la vía admi-\nnistrativa y más espacios   seguidos\r\n"
        "soft­hyphen\n\n\n\n\nfin\f"
    )
    assert clean_extracted_text(texto) == (
        "final de la vía administrativa y más espacios seguidos\nsofthyphen\n\nfin"
    )


def test_clean_extracted_text_conserva_los_ordinales_y_los_guiones_de_nombre() -> None:
    """NFKC habría convertido "1.ª" en "1.a"; un guion seguido de mayúscula no se une."""
    assert clean_extracted_text("Disposición adicional 1.ª y 2.º\nReal Decreto-\nLey 5/2023") == (
        "Disposición adicional 1.ª y 2.º\nReal Decreto-\nLey 5/2023"
    )


def test_clean_extracted_text_tolera_vacio() -> None:
    assert clean_extracted_text("") == ""
    assert clean_extracted_text("   \n\n  ") == ""


def test_text_layer_is_usable_cuenta_letras_no_caracteres() -> None:
    """El texto nativo de un escaneo suele ser el número de página: dígitos y espacios."""
    assert text_layer_is_usable("Página 12 de 345   BOE núm. 7", min_chars=20) is False
    assert text_layer_is_usable("abcdefghij" * 2, min_chars=20) is True
    assert text_layer_is_usable("", min_chars=0) is True


# --- motor Tesseract (subprocess simulado) -----------------------------------


def test_tesseract_sin_binario_falla_con_instrucciones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr.shutil, "which", lambda command: None)
    with pytest.raises(OcrUnavailableError) as excinfo:
        TesseractEngine("spa")
    mensaje = str(excinfo.value)
    assert "tesseract-ocr" in mensaje
    assert "NORMARAG_OCR_ENABLED=false" in mensaje


def _engine_con_binario(monkeypatch: pytest.MonkeyPatch, **kwargs: object) -> TesseractEngine:
    monkeypatch.setattr(ocr.shutil, "which", lambda command: f"/usr/bin/{command}")
    return TesseractEngine("spa+eng", **kwargs)  # type: ignore[arg-type]


def test_tesseract_invoca_el_binario_con_idioma_y_modo(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _engine_con_binario(monkeypatch)
    capturado: dict[str, object] = {}

    def fake_run(command, **kwargs):
        capturado["command"] = command
        capturado["kwargs"] = kwargs
        # La imagen debe existir mientras el binario corre.
        capturado["image_bytes"] = Path(command[1]).read_bytes()
        return subprocess.CompletedProcess(
            command, 0, stdout="Hola   mundo\n\n\n\nfin\n", stderr=""
        )

    monkeypatch.setattr(ocr.subprocess, "run", fake_run)
    assert engine.recognize(b"\x89PNG-falso", suffix=".png") == "Hola mundo\n\nfin"

    command = capturado["command"]
    assert isinstance(command, list)
    assert command[0] == "tesseract"
    assert command[1].endswith(".png")
    assert command[2:] == ["stdout", "-l", "spa+eng", "--oem", "1", "--psm", "6", "quiet"]
    assert capturado["image_bytes"] == b"\x89PNG-falso"
    assert not Path(command[1]).exists(), "el temporal de la imagen debe borrarse"
    kwargs = capturado["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["timeout"] == ocr.TESSERACT_PAGE_TIMEOUT_SECONDS
    assert kwargs["encoding"] == "utf-8"


def test_tesseract_con_codigo_de_salida_distinto_de_cero_es_ocr_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_con_binario(monkeypatch)
    monkeypatch.setattr(
        ocr.subprocess,
        "run",
        lambda command, **kw: subprocess.CompletedProcess(
            command, 1, stdout="", stderr="Error opening data file spa.traineddata\n"
        ),
    )
    with pytest.raises(OcrError, match="código 1.*spa.traineddata"):
        engine.recognize(b"img")


def test_tesseract_colgado_es_ocr_error_y_no_deja_temporales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_con_binario(monkeypatch, timeout_seconds=0.5)
    temporales: list[Path] = []

    def fake_run(command, **kwargs):
        temporales.append(Path(command[1]))
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(ocr.subprocess, "run", fake_run)
    with pytest.raises(OcrError, match="superó los"):
        engine.recognize(b"img")
    assert temporales and not temporales[0].exists()


# --- construcción del motor desde la configuración ---------------------------


def test_build_ocr_engine_apagado_devuelve_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin OCR activo no se exige ningún binario: la ingesta de PDF con texto sigue igual."""
    monkeypatch.setattr(ocr.shutil, "which", lambda command: None)
    assert build_ocr_engine(_settings(ocr_enabled=False)) is None


def test_build_ocr_engine_activo_sin_binario_falla_rapido(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr.shutil, "which", lambda command: None)
    with pytest.raises(OcrUnavailableError):
        build_ocr_engine(_settings(ocr_enabled=True))


def test_build_ocr_engine_usa_los_idiomas_configurados(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr.shutil, "which", lambda command: "/usr/bin/tesseract")
    engine = build_ocr_engine(_settings(ocr_enabled=True, ocr_languages="spa+cat"))
    assert isinstance(engine, TesseractEngine)
    assert engine.languages == "spa+cat"
    assert engine.command == "tesseract"


def test_los_ajustes_del_ocr_se_leen_del_entorno(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NORMARAG_OCR_ENABLED", "true")
    monkeypatch.setenv("NORMARAG_OCR_LANGUAGES", "spa+eng")
    monkeypatch.setenv("NORMARAG_OCR_DPI", "300")
    monkeypatch.setenv("NORMARAG_OCR_MIN_CHARS_PER_PAGE", "40")
    settings = _settings()
    assert settings.ocr_enabled is True
    assert settings.ocr_engine == "tesseract"
    assert settings.ocr_languages == "spa+eng"
    assert settings.ocr_dpi == 300
    assert settings.ocr_min_chars_per_page == 40


# --- PDF: capa de texto y OCR solo donde falta --------------------------------


def test_extract_pdf_usa_la_capa_de_texto_y_no_llama_al_ocr(pdf_builder: PdfBuilder) -> None:
    pdf = pdf_builder([["Artículo 1. Objeto.", "La presente ley regula el procedimiento común."]])
    engine = FakeEngine()
    extracted = extract_pdf_text(pdf, engine=engine, min_chars_per_page=10)

    assert [page.ocr for page in extracted.pages] == [False]
    assert extracted.pages[0].number == 1
    assert extracted.pages[0].text == (
        "Artículo 1. Objeto.\nLa presente ley regula el procedimiento común."
    )
    assert engine.calls == [], "una página con texto no se rasteriza ni se reconoce"
    assert extracted.ocr_pages == 0


def test_extract_pdf_pasa_por_ocr_solo_las_paginas_sin_texto(pdf_builder: PdfBuilder) -> None:
    pdf = pdf_builder([["Primera página con su capa de texto nativa."], [], ["Tercera página."]])
    engine = FakeEngine("TEXTO   ESCANEADO\n\n\n\nsegundo bloque")
    extracted = extract_pdf_text(pdf, engine=engine, dpi=72, min_chars_per_page=10)

    assert [(page.number, page.ocr) for page in extracted.pages] == [
        (1, False),
        (2, True),
        (3, False),
    ]
    # El texto del motor pasa por la misma limpieza que la capa nativa.
    assert extracted.pages[1].text == "TEXTO ESCANEADO\n\nsegundo bloque"
    assert extracted.ocr_pages == 1
    assert len(engine.calls) == 1
    imagen, suffix = engine.calls[0]
    assert imagen.startswith(b"\x89PNG") and suffix == ".png"
    assert extracted.page_texts[1] == extracted.pages[1].text
    assert extracted.text.split("\n\n") == [
        "Primera página con su capa de texto nativa.",
        "TEXTO ESCANEADO",
        "segundo bloque",
        "Tercera página.",
    ]


def test_extract_pdf_sin_motor_deja_vacia_la_pagina_escaneada(pdf_builder: PdfBuilder) -> None:
    pdf = pdf_builder([[], ["Página con texto."]])
    extracted = extract_pdf_text(pdf, engine=None, min_chars_per_page=5)
    assert extracted.page_texts == ["", "Página con texto."]
    assert extracted.ocr_pages == 0


def test_el_ocr_no_sustituye_una_capa_nativa_mas_larga(pdf_builder: PdfBuilder) -> None:
    """Un escaneo con el número de página como texto: se rasteriza, pero si el
    motor devuelve menos texto que el nativo, se conserva el nativo."""
    pdf = pdf_builder([["Pág. 7"]])
    engine = FakeEngine("")
    extracted = extract_pdf_text(pdf, engine=engine, dpi=72, min_chars_per_page=80)
    assert len(engine.calls) == 1
    assert extracted.pages[0].text == "Pág. 7"
    assert extracted.pages[0].ocr is False


def test_extract_pdf_rasteriza_a_la_resolucion_pedida(pdf_builder: PdfBuilder) -> None:
    from PIL import Image

    pdf = pdf_builder([[]])
    for dpi, ancho in ((72, 595), (144, 1190)):
        engine = FakeEngine()
        extract_pdf_text(pdf, engine=engine, dpi=dpi, min_chars_per_page=1)
        imagen = Image.open(io.BytesIO(engine.calls[0][0]))
        assert imagen.size[0] == ancho, f"{dpi} ppp sobre una A4 de 595 pt"


def test_extract_pdf_corrupto_falla_con_excepcion_del_lector(pdf_builder: PdfBuilder) -> None:
    with pytest.raises(Exception):  # noqa: B017 - pypdfium2 decide la clase concreta
        extract_pdf_text(b"esto no es un PDF", engine=None)


# --- imágenes y despacho por formato ------------------------------------------


def test_extract_image_text_sin_motor_devuelve_vacio() -> None:
    assert extract_image_text(b"img", suffix=".png", engine=None) == ExtractedText()


def test_extract_image_text_con_motor_es_una_pagina_por_ocr() -> None:
    engine = FakeEngine("  Resolución   de   alcaldía  ")
    extracted = extract_image_text(b"\xff\xd8jpeg", suffix=".jpg", engine=engine)
    assert engine.calls == [(b"\xff\xd8jpeg", ".jpg")]
    assert [(page.number, page.text, page.ocr) for page in extracted.pages] == [
        (1, "Resolución de alcaldía", True)
    ]


def test_extract_document_text_despacha_por_formato(pdf_builder: PdfBuilder) -> None:
    engine = FakeEngine("texto")
    assert extract_document_text(b"img", suffix=".TIFF", engine=engine).ocr_pages == 1
    pdf = pdf_builder([["Texto nativo suficiente para no pasar por el OCR."]])
    assert extract_document_text(pdf, suffix=".pdf", engine=engine, min_chars_per_page=5).text == (
        "Texto nativo suficiente para no pasar por el OCR."
    )
    assert len(engine.calls) == 1


def test_extract_document_text_rechaza_formatos_no_admitidos() -> None:
    with pytest.raises(ValueError, match=r"\.docx"):
        extract_document_text(b"", suffix=".docx", engine=None)


# --- grupo opcional ausente -----------------------------------------------------


def test_sin_pypdfium2_la_lectura_de_pdf_falla_con_el_grupo_a_instalar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``sys.modules[nombre] = None`` hace que ``import nombre`` lance ImportError."""
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    with pytest.raises(OcrUnavailableError, match=r"normarag\[ocr\]") as excinfo:
        require_pdf_support()
    assert isinstance(excinfo.value.__cause__, ImportError)
    with pytest.raises(OcrUnavailableError):
        extract_pdf_text(b"%PDF-1.4", engine=None)


# --- integración con el binario real (se omite sin tesseract) -----------------


def _tesseract_con_espanol() -> bool:
    if shutil.which("tesseract") is None:
        return False
    try:
        salida = subprocess.run(
            ["tesseract", "--list-langs"], capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "spa" in (salida.stdout + salida.stderr).split()


@pytest.mark.skipif(not _tesseract_con_espanol(), reason="requiere tesseract con el idioma spa")
def test_tesseract_real_reconoce_una_imagen_generada() -> None:
    from PIL import Image, ImageDraw, ImageFont

    imagen = Image.new("L", (900, 220), color=255)
    fuente = ImageFont.load_default(size=56)
    ImageDraw.Draw(imagen).text((40, 70), "ARTICULO 14 OBJETO", font=fuente, fill=0)
    buffer = io.BytesIO()
    imagen.save(buffer, format="PNG")

    texto = TesseractEngine("spa").recognize(buffer.getvalue())
    assert "ARTICULO" in texto.upper().replace("Í", "I")
    assert "14" in texto
