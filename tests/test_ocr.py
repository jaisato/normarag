"""Tests de la extracción de texto de PDF e imágenes con OCR opcional (processing/ocr.py).

El motor OCR se simula: el CI no tiene tesseract. La lectura del PDF (capa de
texto y rasterizado) y de las imágenes sí es real, con pypdfium2 y Pillow
(grupo ``ocr``, que el grupo ``dev`` incluye). Para el camino completo por
subprocess hay un ``tesseract`` falso (un script en el PATH) que registra sus
argumentos y el fichero que recibe. El único test que ejecuta Tesseract de
verdad se omite cuando el binario (o su idioma español) no está instalado.
"""

from __future__ import annotations

import io
import os
import shutil
import stat
import struct
import subprocess
import sys
import zlib
from collections.abc import Callable
from pathlib import Path

import pytest

from normarag.config import Settings
from normarag.processing import ocr
from normarag.processing.ocr import (
    ExtractedText,
    InvalidDocumentError,
    OcrError,
    OcrTimeoutError,
    OcrUnavailableError,
    TesseractEngine,
    build_ocr_engine,
    clean_extracted_text,
    ensure_ocr_available,
    extract_document_text,
    extract_image_text,
    extract_pdf_text,
    iter_image_pages,
    missing_ocr_requirements,
    require_pdf_support,
    tesseract_languages,
    text_layer_is_usable,
)

#: Firma del fixture ``pdf_builder`` (conftest): páginas -> bytes del PDF.
PdfBuilder = Callable[..., bytes]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class FakeEngine:
    """Motor simulado: devuelve siempre el mismo texto y anota lo que recibe."""

    def __init__(self, text: str = "Texto reconocido por el OCR simulado.") -> None:
        self.text = text
        self.calls: list[bytes] = []

    def recognize(self, png: bytes) -> str:
        self.calls.append(png)
        return self.text


def _settings(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)


def _image_bytes(fmt: str = "PNG", size: tuple[int, int] = (8, 8), **save: object) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("L", size, color=255).save(buffer, format=fmt, **save)
    return buffer.getvalue()


def _png_header_only(width: int, height: int) -> bytes:
    """PNG con la cabecera de unas dimensiones dadas y sin datos de imagen.

    Lo que pesa una "bomba" de descompresión antes de decodificarla: Pillow lee
    el tamaño de la cabecera sin tocar los datos.
    """

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 1, 0, 0, 0, 0)
    return PNG_SIGNATURE + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


# --- limpieza y heurística de la capa de texto -------------------------------


def test_clean_extracted_text_normaliza_ligaduras_guiones_y_espacios() -> None:
    texto = (
        "ﬁnal de la vía admi-\nnistrativa y más espacios   seguidos\r\n"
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


@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [
        # Palabras partidas por el ajuste de línea: se unen.
        ("el procedimiento admi-\nnistrativo común", "el procedimiento administrativo común"),
        ("su funcio-\nnamiento interno", "su funcionamiento interno"),
        ("con este méto-\ndo se calcula", "con este método se calcula"),
        ("la contra-\ntación pública", "la contratación pública"),
        # Compuestos con guion legítimo partidos justo en el guion: se conservan.
        ("el Real Decreto-\nley 5/2023 dispone", "el Real Decreto-ley 5/2023 dispone"),
        ("el recurso contencioso-\nadministrativo", "el recurso contencioso-administrativo"),
        ("el análisis político-\nadministrativo", "el análisis político-administrativo"),
        ("un enfoque teórico-\npráctico del curso", "un enfoque teórico-práctico del curso"),
        # Con el compuesto escrito entero en otra línea, manda el propio texto.
        (
            "ámbito socio-sanitario y el sector socio-\nsanitario",
            "ámbito socio-sanitario y el sector socio-sanitario",
        ),
        # Con la palabra unida en otra línea, también.
        (
            "el sobreseimiento y el sobre-\nseimiento",
            "el sobreseimiento y el sobreseimiento",
        ),
    ],
)
def test_clean_extracted_text_une_cortes_y_respeta_compuestos(entrada: str, esperado: str) -> None:
    assert clean_extracted_text(entrada) == esperado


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
    png = _image_bytes()
    assert engine.recognize(png) == "Hola mundo\n\nfin"

    command = capturado["command"]
    assert isinstance(command, list)
    assert command[0] == "tesseract"
    assert command[1].endswith(".png")
    assert command[2:] == ["stdout", "-l", "spa+eng", "--oem", "1", "--psm", "6", "quiet"]
    assert capturado["image_bytes"] == png
    assert not Path(command[1]).exists(), "el temporal de la imagen debe borrarse"
    kwargs = capturado["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["timeout"] == ocr.TESSERACT_PAGE_TIMEOUT_SECONDS
    assert kwargs["encoding"] == "utf-8"


def test_tesseract_solo_acepta_png(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tesseract lee como lista de rutas lo que no reconoce como imagen: nada que
    no empiece por la firma PNG llega al binario."""
    engine = _engine_con_binario(monkeypatch)
    llamadas: list[object] = []
    monkeypatch.setattr(ocr.subprocess, "run", lambda *a, **kw: llamadas.append(a))
    for contenido in (b"/ruta/a/otra/imagen.png\n", _image_bytes("JPEG"), b""):
        with pytest.raises(OcrError, match="solo acepta PNG"):
            engine.recognize(contenido)
    assert llamadas == []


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
        engine.recognize(_image_bytes())


def test_tesseract_colgado_es_ocr_timeout_y_no_deja_temporales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine_con_binario(monkeypatch, timeout_seconds=0.5)
    temporales: list[Path] = []

    def fake_run(command, **kwargs):
        temporales.append(Path(command[1]))
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(ocr.subprocess, "run", fake_run)
    with pytest.raises(OcrTimeoutError, match="superó los"):
        engine.recognize(_image_bytes())
    assert temporales and not temporales[0].exists()


def test_tesseract_languages_lee_la_lista_del_binario(monkeypatch: pytest.MonkeyPatch) -> None:
    salida = 'List of available languages in "/usr/share/tesseract-ocr/5/tessdata/" (3):\n'
    salida += "eng\nosd\nspa\n"
    monkeypatch.setattr(
        ocr.subprocess,
        "run",
        lambda command, **kw: subprocess.CompletedProcess(command, 0, stdout=salida, stderr=""),
    )
    assert tesseract_languages() == {"eng", "osd", "spa"}


def test_tesseract_languages_sin_binario_es_ocr_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(command, **kwargs):
        raise FileNotFoundError(command[0])

    monkeypatch.setattr(ocr.subprocess, "run", fake_run)
    with pytest.raises(OcrUnavailableError, match="idiomas"):
        tesseract_languages("tesseract")


# --- construcción del motor y comprobación del worker ---------------------------


def _con_tesseract(monkeypatch: pytest.MonkeyPatch, idiomas: set[str]) -> None:
    monkeypatch.setattr(ocr.shutil, "which", lambda command: f"/usr/bin/{command}")
    monkeypatch.setattr(ocr, "tesseract_languages", lambda command="tesseract": set(idiomas))


def test_build_ocr_engine_apagado_devuelve_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin OCR activo no se exige ningún binario: la ingesta de PDF con texto sigue igual."""
    monkeypatch.setattr(ocr.shutil, "which", lambda command: None)
    assert build_ocr_engine(_settings(ocr_enabled=False)) is None


def test_build_ocr_engine_activo_sin_binario_falla_rapido(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr.shutil, "which", lambda command: None)
    with pytest.raises(OcrUnavailableError):
        build_ocr_engine(_settings(ocr_enabled=True))


def test_build_ocr_engine_usa_los_idiomas_y_el_tiempo_configurados(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _con_tesseract(monkeypatch, {"spa", "cat", "osd"})
    engine = build_ocr_engine(
        _settings(ocr_enabled=True, ocr_languages="spa+cat", ocr_page_timeout_seconds=42)
    )
    assert isinstance(engine, TesseractEngine)
    assert engine.languages == "spa+cat"
    assert engine.command == "tesseract"
    assert engine.timeout_seconds == 42


def test_build_ocr_engine_sin_el_idioma_falla_con_el_paquete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sin el idioma, Tesseract fallaba en cada página: mejor antes de empezar."""
    _con_tesseract(monkeypatch, {"eng", "osd"})
    with pytest.raises(OcrUnavailableError, match="tesseract-ocr-spa"):
        build_ocr_engine(_settings(ocr_enabled=True))


def test_missing_ocr_requirements_apagado_no_exige_nada(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr.shutil, "which", lambda command: None)
    assert missing_ocr_requirements(_settings()) == []
    ensure_ocr_available(_settings())


def test_missing_ocr_requirements_lista_grupo_binario_e_idiomas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    monkeypatch.setattr(ocr.shutil, "which", lambda command: None)
    faltan = missing_ocr_requirements(_settings(ocr_enabled=True))
    assert any("pypdfium2" in f for f in faltan)
    assert any("binario tesseract" in f and "tesseract-ocr-spa" in f for f in faltan)

    monkeypatch.delitem(sys.modules, "pypdfium2")
    _con_tesseract(monkeypatch, {"eng"})
    assert missing_ocr_requirements(_settings(ocr_enabled=True, ocr_languages="spa+eng")) == [
        "idioma spa de tesseract (tesseract-ocr-spa)"
    ]
    with pytest.raises(OcrUnavailableError, match="NORMARAG_OCR_ENABLED=true.*idioma spa"):
        ensure_ocr_available(_settings(ocr_enabled=True))

    _con_tesseract(monkeypatch, {"spa", "eng"})
    assert missing_ocr_requirements(_settings(ocr_enabled=True)) == []


def test_los_ajustes_del_ocr_se_leen_del_entorno(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NORMARAG_OCR_ENABLED", "true")
    monkeypatch.setenv("NORMARAG_OCR_LANGUAGES", "spa+eng")
    monkeypatch.setenv("NORMARAG_OCR_DPI", "300")
    monkeypatch.setenv("NORMARAG_OCR_MIN_CHARS_PER_PAGE", "40")
    monkeypatch.setenv("NORMARAG_OCR_PAGE_TIMEOUT_SECONDS", "60")
    monkeypatch.setenv("NORMARAG_LOCAL_MAX_FILE_MB", "20")
    monkeypatch.setenv("NORMARAG_LOCAL_MAX_PAGES", "50")
    settings = _settings()
    assert settings.ocr_enabled is True
    assert settings.ocr_engine == "tesseract"
    assert settings.ocr_languages == "spa+eng"
    assert settings.ocr_dpi == 300
    assert settings.ocr_min_chars_per_page == 40
    assert settings.ocr_page_timeout_seconds == 60
    assert (settings.local_max_file_mb, settings.local_max_pages) == (20, 50)


@pytest.mark.parametrize(
    "ajuste",
    [
        {"ocr_languages": "-spa"},
        {"ocr_languages": "spa --tessdata-dir /tmp"},
        {"ocr_languages": "../../x"},
        {"ocr_dpi": 2400},
        {"ocr_dpi": 10},
        {"ocr_min_chars_per_page": -1},
        {"ocr_page_timeout_seconds": 0},
        {"local_max_pages": 0},
    ],
)
def test_los_ajustes_del_ocr_se_validan(ajuste: dict[str, object]) -> None:
    """Los idiomas van como argumento al binario y los ppp fijan la memoria."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        _settings(**ajuste)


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
    assert engine.calls[0].startswith(PNG_SIGNATURE)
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
        imagen = Image.open(io.BytesIO(engine.calls[0]))
        assert imagen.size[0] == ancho, f"{dpi} ppp sobre una A4 de 595 pt"
        assert imagen.mode == "L", "escala de grises: un tercio de la memoria de RGB"


def test_una_pagina_enorme_se_rasteriza_dentro_del_presupuesto(pdf_builder: PdfBuilder) -> None:
    """Regresión: un PDF de ~580 bytes con MediaBox de 8000 × 8000 pt.

    A 220 ppp eran 24444 × 24444 px (~600 Mpx, 4 GB de RSS en el worker, que
    RQ además reintentaba). Ahora la escala se acota al presupuesto de píxeles.
    """
    from PIL import Image

    pdf = pdf_builder([[]], media_box=(8000, 8000))
    assert len(pdf) < 1024
    engine = FakeEngine()

    extract_pdf_text(pdf, engine=engine, dpi=220, min_chars_per_page=1)

    ancho, alto = Image.open(io.BytesIO(engine.calls[0])).size
    margen = ancho + alto + 1  # redondeo del tamaño en píxeles
    assert ancho * alto <= ocr.MAX_RASTER_PIXELS + margen
    assert ancho * alto > ocr.MAX_RASTER_PIXELS * 0.95, "usa el presupuesto, no menos"


def test_raster_scale_respeta_dpi_y_presupuesto() -> None:
    assert ocr._raster_scale(595, 842, 144, 40_000_000) == pytest.approx(2.0)
    escala = ocr._raster_scale(8000, 8000, 220, 1_000_000)
    assert (8000 * escala) ** 2 == pytest.approx(1_000_000)


def test_extract_pdf_con_demasiadas_paginas_se_rechaza(pdf_builder: PdfBuilder) -> None:
    pdf = pdf_builder([["uno"], ["dos"], ["tres"]])
    with pytest.raises(InvalidDocumentError, match="3 páginas.*máximo de 2"):
        extract_pdf_text(pdf, engine=FakeEngine(), max_pages=2)


def test_extract_pdf_corrupto_es_documento_invalido() -> None:
    with pytest.raises(InvalidDocumentError, match="PDF ilegible"):
        extract_pdf_text(b"esto no es un PDF", engine=None)


def test_un_tiempo_agotado_marca_la_pagina_y_el_documento_sigue(pdf_builder: PdfBuilder) -> None:
    class MotorLento(FakeEngine):
        def recognize(self, png: bytes) -> str:
            self.calls.append(png)
            if len(self.calls) == 2:
                raise OcrTimeoutError("Tesseract superó los 180 s con una página")
            return f"Texto escaneado de la llamada {len(self.calls)}."

    pdf = pdf_builder([[], [], []])
    engine = MotorLento()

    extracted = extract_pdf_text(pdf, engine=engine, dpi=72, min_chars_per_page=10)

    assert len(engine.calls) == 3, "las páginas posteriores se siguen reconociendo"
    assert extracted.failed_pages == [2]
    assert "superó los 180 s" in extracted.pages[1].error
    assert extracted.pages[1].text == ""
    assert [p.text for p in extracted.pages if p.number != 2] == [
        "Texto escaneado de la llamada 1.",
        "Texto escaneado de la llamada 3.",
    ]


def test_otro_fallo_del_motor_no_se_traga(pdf_builder: PdfBuilder) -> None:
    """Solo el tiempo agotado es por página: un motor roto no deja un documento vacío."""

    class MotorRoto(FakeEngine):
        def recognize(self, png: bytes) -> str:
            raise OcrError("Tesseract terminó con código 1")

    with pytest.raises(OcrError, match="código 1"):
        extract_pdf_text(pdf_builder([[]]), engine=MotorRoto(), dpi=72)


# --- imágenes: siempre reescritas por Pillow ------------------------------------


def test_extract_image_text_sin_motor_devuelve_vacio() -> None:
    assert extract_image_text(b"img", engine=None) == ExtractedText()


def test_la_imagen_llega_al_motor_reescrita_como_png() -> None:
    """El motor nunca recibe los bytes del fichero, sino un PNG escrito por Pillow."""
    from PIL import Image

    jpeg = _image_bytes("JPEG", size=(40, 20))
    engine = FakeEngine("  Resolución   de   alcaldía  ")

    extracted = extract_image_text(jpeg, engine=engine)

    assert [(page.number, page.text, page.ocr) for page in extracted.pages] == [
        (1, "Resolución de alcaldía", True)
    ]
    (recibido,) = engine.calls
    assert recibido != jpeg and recibido.startswith(PNG_SIGNATURE)
    assert Image.open(io.BytesIO(recibido)).size == (40, 20)


def test_un_png_que_es_una_ruta_se_rechaza_sin_invocar_al_motor() -> None:
    """Regresión: un ``.png`` cuyo contenido es la ruta de otra imagen.

    Tesseract lo interpretaba como una lista de imágenes y reconocía (e
    indexaba) la imagen ajena. Ahora Pillow no lo reconoce y el documento se
    rechaza antes de llegar al motor.
    """
    engine = FakeEngine()
    with pytest.raises(InvalidDocumentError, match="no es una imagen legible"):
        extract_document_text(b"/ruta/a/otra/imagen.png\n", suffix=".png", engine=engine)
    assert engine.calls == []


def _tesseract_falso(directorio: Path) -> Path:
    """Un ``tesseract`` que registra argumentos y entrada, y "reconoce" un texto fijo."""
    script = directorio / "tesseract"
    script.write_text(
        "#!/bin/sh\n"
        'registro="$(dirname "$0")/llamadas"\n'
        'mkdir -p "$registro"\n'
        'n=$(ls "$registro" | wc -l)\n'
        'printf "%s\\n" "$@" > "$registro/$n.args"\n'
        'if [ "$1" = "--list-langs" ]; then\n'
        "  echo 'List of available languages in \"/tessdata/\" (2):'; echo spa; echo eng; exit 0\n"
        "fi\n"
        'cp "$1" "$registro/$n.entrada"\n'
        "echo 'Texto reconocido'\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return directorio / "llamadas"


@pytest.mark.skipif(os.name != "posix", reason="el tesseract falso es un script de shell")
def test_tesseract_simulado_nunca_recibe_los_bytes_del_fichero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """El camino completo por subprocess con un binario falso en el PATH."""
    registro = _tesseract_falso(tmp_path)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    engine = build_ocr_engine(_settings(ocr_enabled=True))
    assert engine is not None

    # Un ".png" cuyo contenido es la ruta de otra imagen: el motor no se ejecuta.
    ajena = tmp_path / "ajena.png"
    ajena.write_bytes(_image_bytes())
    with pytest.raises(InvalidDocumentError):
        extract_document_text(f"{ajena}\n".encode(), suffix=".png", engine=engine)
    llamadas = sorted(registro.glob("*.args"))
    assert [p.read_text().split()[0] for p in llamadas] == ["--list-langs"]

    # Una imagen de verdad (JPEG): el binario recibe un PNG reescrito, no el JPEG.
    jpeg = _image_bytes("JPEG", size=(32, 16))
    assert extract_document_text(jpeg, suffix=".jpg", engine=engine).text == "Texto reconocido"
    (entrada,) = registro.glob("*.entrada")
    assert entrada.read_bytes().startswith(PNG_SIGNATURE)
    assert entrada.read_bytes() != jpeg
    argumentos = sorted(registro.glob("*.args"))[-1].read_text().split()
    assert argumentos[0].endswith(".png") and argumentos[1:4] == ["stdout", "-l", "spa"]


def test_una_imagen_que_pasa_del_presupuesto_se_rechaza_sin_decodificarla() -> None:
    """La cabecera basta para medirla: no se reservan gigas para comprobarlo."""
    engine = FakeEngine()
    # 7000 × 7000 = 49 Mpx: por encima del presupuesto y por debajo del aviso de Pillow.
    with pytest.raises(InvalidDocumentError, match="7000 × 7000 px"):
        extract_image_text(_png_header_only(7000, 7000), engine=engine)
    # 100000 × 100000: la "bomba" que Pillow mismo detecta; también es un rechazo.
    with pytest.raises(InvalidDocumentError, match="no es una imagen legible"):
        extract_image_text(_png_header_only(100_000, 100_000), engine=engine)
    assert engine.calls == []


def test_un_jpeg_grande_se_decodifica_ya_reducido() -> None:
    from PIL import Image

    jpeg = _image_bytes("JPEG", size=(3000, 2000))
    (png,) = iter_image_pages(jpeg, max_pixels=1_000_000)
    assert Image.open(io.BytesIO(png)).size == (750, 500)


def test_formatos_fuera_de_la_lista_se_rechazan() -> None:
    """GIF (u otro formato que Pillow sabría abrir) con extensión .png: rechazado."""
    with pytest.raises(InvalidDocumentError):
        extract_image_text(_image_bytes("GIF"), engine=FakeEngine())


def test_un_tiff_multipagina_se_reconoce_pagina_a_pagina_y_respeta_el_tope() -> None:
    from PIL import Image

    paginas = [Image.new("L", (10, 10), color=255) for _ in range(3)]
    buffer = io.BytesIO()
    paginas[0].save(buffer, format="TIFF", save_all=True, append_images=paginas[1:])
    tiff = buffer.getvalue()

    engine = FakeEngine("página")
    extracted = extract_document_text(tiff, suffix=".tif", engine=engine)
    assert [p.number for p in extracted.pages] == [1, 2, 3]
    assert all(png.startswith(PNG_SIGNATURE) for png in engine.calls)

    with pytest.raises(InvalidDocumentError, match="3 páginas.*máximo de 2"):
        extract_document_text(tiff, suffix=".tif", engine=FakeEngine(), max_pages=2)


def test_la_orientacion_exif_se_aplica_antes_del_ocr() -> None:
    """Una foto del móvil "de lado": el OCR recibe la página derecha."""
    from PIL import Image

    exif = Image.Exif()
    exif[0x0112] = 6  # rotar 90° en sentido horario al mostrarla
    jpeg = _image_bytes("JPEG", size=(40, 20), exif=exif)
    (png,) = iter_image_pages(jpeg)
    assert Image.open(io.BytesIO(png)).size == (20, 40)


def test_las_transparencias_se_aplanan_sobre_blanco() -> None:
    """RGBA a RGB sin más deja negro el fondo transparente y el texto negro desaparece."""
    from PIL import Image

    rgba = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
    rgba.putpixel((1, 0), (0, 0, 0, 255))
    buffer = io.BytesIO()
    rgba.save(buffer, format="PNG")
    (png,) = iter_image_pages(buffer.getvalue())
    plana = Image.open(io.BytesIO(png))
    assert [plana.getpixel((x, 0)) for x in range(2)] == [(255, 255, 255), (0, 0, 0)]


def test_extract_document_text_despacha_por_formato(pdf_builder: PdfBuilder) -> None:
    engine = FakeEngine("texto")
    assert extract_document_text(_image_bytes("TIFF"), suffix=".TIFF", engine=engine).ocr_pages == 1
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


def test_sin_pillow_las_imagenes_fallan_con_el_grupo_a_instalar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "PIL", None)
    with pytest.raises(OcrUnavailableError, match=r"normarag\[ocr\]"):
        ocr.require_image_support()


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

    texto = extract_image_text(buffer.getvalue(), engine=TesseractEngine("spa")).text
    assert "ARTICULO" in texto.upper().replace("Í", "I")
    assert "14" in texto
