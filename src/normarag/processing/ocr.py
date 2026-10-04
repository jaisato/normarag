"""Extracción de texto de PDF e imágenes locales, con OCR opcional.

Dos piezas, las dos de importación perezosa:

* **Lectura del PDF** con pypdfium2 (grupo opcional ``ocr``): capa de texto
  nativa página a página y rasterizado de las páginas que no la tienen.
* **Motor OCR**: Tesseract como binario del sistema invocado por subprocess
  (paquetes ``tesseract-ocr`` + ``tesseract-ocr-spa``). Sin envoltorio Python:
  el binario es previsible, corre en CPU y en los tests se simula sin
  instalarlo.

La regla, heredada de boe-rag-legal: **OCR solo donde falta texto**. Una
página con capa de texto suficiente se usa tal cual; rasterizar y reconocer
una página que ya tiene texto cuesta segundos y cambia texto exacto por una
lectura con errores. Si una página no alcanza el mínimo de letras, se
rasteriza y se reconoce, y el resultado sustituye al nativo solo si es más
largo (el caso típico: un escaneo cuyo único texto nativo es la cabecera
impresa o el número de página).

Sin el grupo instalado, o con OCR activo y sin binario, se falla con
:class:`OcrUnavailableError` y un mensaje que dice qué instalar. La ingesta
del BOE no pasa por aquí y no se entera de nada de esto.
"""

from __future__ import annotations

import io
import logging
import re
import shutil
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from normarag.config import Settings

logger = logging.getLogger("normarag.processing.ocr")

PDF_SUFFIXES = frozenset({".pdf"})
#: Formatos de imagen que lee Tesseract (vía Leptonica) sin conversión previa.
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"})
SUPPORTED_SUFFIXES = PDF_SUFFIXES | IMAGE_SUFFIXES

#: Tope para reconocer UNA página. Una A4 a 220 ppp tarda 2-10 s en CPU; el
#: tope evita que un binario colgado retenga al worker indefinidamente.
TESSERACT_PAGE_TIMEOUT_SECONDS = 180.0
INSTALL_HINT = "pip install 'normarag[ocr]'"

#: Espacios dentro de una línea, incluidos los que la capa de texto de un PDF
#: usa en lugar del espacio normal: no separable (U+00A0), de cifra (U+2007) y
#: no separable estrecho (U+202F).
_INLINE_SPACE_RE = re.compile(r"[ \t\u00a0\u2007\u202f]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
#: "admi-\\nnistrativo" -> "administrativo": guion de final de línea seguido de
#: minúscula. Solo minúscula: "Real Decreto-\\nLey" o un guion de lista no se tocan.
_HYPHEN_BREAK_RE = re.compile(r"(?<=\w)-\n(?=[a-záéíóúñü])")
#: Ligaduras tipográficas que la capa de texto de un PDF conserva tal cual, y el
#: guion blando (U+00AD) que algunos PDF dejan donde partieron la palabra. Se
#: sustituyen a mano en vez de usar NFKC porque NFKC también convierte "1.ª" en
#: "1.a" y "2.º" en "2.o", y esos ordinales son parte del texto legal.
_LIGATURES = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00ad": "",
    }
)


class OcrUnavailableError(RuntimeError):
    """Falta el grupo opcional ``ocr`` o el binario del motor configurado."""


class OcrError(RuntimeError):
    """El motor falló al reconocer una imagen concreta."""


class OcrEngine(Protocol):
    """Interfaz mínima de un motor OCR: imagen (bytes) -> texto limpio."""

    def recognize(self, image: bytes, *, suffix: str = ".png") -> str:
        """Texto reconocido en la imagen, ya pasado por :func:`clean_extracted_text`."""
        ...


class TesseractEngine:
    """Tesseract vía subprocess: ``tesseract <imagen> stdout -l <idiomas>``.

    ``--oem 1`` (LSTM) y ``--psm 6`` (bloque uniforme de texto): el modo que
    mejor funciona con documentos administrativos de una columna, que es lo
    que llega a este proyecto. La configuración ``quiet`` silencia los avisos
    de resolución que Tesseract escribe por stderr en cada página.
    """

    def __init__(
        self,
        languages: str = "spa",
        *,
        command: str = "tesseract",
        timeout_seconds: float = TESSERACT_PAGE_TIMEOUT_SECONDS,
    ) -> None:
        if not shutil.which(command):
            raise OcrUnavailableError(
                f"No se encuentra el binario '{command}' en el PATH. Instala tesseract-ocr "
                "con su paquete de idioma (p. ej. apt-get install tesseract-ocr "
                "tesseract-ocr-spa; en la imagen Docker, EXTRAS con 'ocr') o desactiva el "
                "OCR con NORMARAG_OCR_ENABLED=false."
            )
        self.languages = languages
        self.command = command
        self.timeout_seconds = timeout_seconds

    def recognize(self, image: bytes, *, suffix: str = ".png") -> str:
        """Reconoce la imagen escribiéndola en un temporal (Tesseract lee ficheros)."""
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(image)
            image_path = Path(handle.name)
        command = [
            self.command,
            str(image_path),
            "stdout",
            "-l",
            self.languages,
            "--oem",
            "1",
            "--psm",
            "6",
            "quiet",
        ]
        try:
            result = subprocess.run(
                command,
                check=False,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise OcrError(
                f"Tesseract superó los {self.timeout_seconds:.0f} s con una página"
            ) from exc
        finally:
            image_path.unlink(missing_ok=True)
        if result.returncode != 0:
            raise OcrError(
                f"Tesseract terminó con código {result.returncode}: {result.stderr.strip()}"
            )
        return clean_extracted_text(result.stdout)


def build_ocr_engine(settings: Settings) -> OcrEngine | None:
    """Motor configurado, o ``None`` con el OCR apagado.

    Falla rápido (:class:`OcrUnavailableError`) si el OCR está activo y falta el
    binario: mejor un mensaje al arrancar la ingesta que un error por documento
    que deja el registro lleno de fallos idénticos.
    """
    if not settings.ocr_enabled:
        return None
    if settings.ocr_engine == "tesseract":
        return TesseractEngine(settings.ocr_languages)
    raise ValueError(f"Motor OCR no soportado: {settings.ocr_engine!r}")


def clean_extracted_text(text: str) -> str:
    """Normaliza el texto que sale de la capa del PDF o del OCR.

    Saltos de línea unificados, ligaduras y guiones blandos resueltos, espacios
    colapsados dentro de cada línea, guiones de final de línea unidos
    ("admi-\\nnistrativo") y nunca más de una línea en blanco seguida. Es la
    limpieza que boe-rag-legal aplicaba a sus documentos locales, más la unión
    de guiones (habitual en texto justificado escaneado) y sin NFKC, que
    destruía los ordinales "1.ª"/"2.º".
    """
    text = unicodedata.normalize("NFC", text or "").translate(_LIGATURES)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    lines = [_INLINE_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    joined = _HYPHEN_BREAK_RE.sub("", "\n".join(lines))
    return _BLANK_LINES_RE.sub("\n\n", joined).strip()


def text_layer_is_usable(text: str, min_chars: int) -> bool:
    """¿La capa de texto de la página basta para no pasarla por el OCR?

    Cuenta letras, no caracteres: el texto nativo de un escaneo suele ser solo
    el número de página y la cabecera impresa, y con un umbral de caracteres
    brutos los dígitos y los espacios lo hacían pasar por página con texto.
    """
    return sum(1 for ch in text if ch.isalpha()) >= max(0, min_chars)


@dataclass(slots=True)
class ExtractedPage:
    """Texto de una página y de dónde salió."""

    number: int  #: 1-based
    text: str
    ocr: bool  #: True si el texto procede del OCR, no de la capa nativa


@dataclass(slots=True)
class ExtractedText:
    """Resultado de la extracción de un documento, página a página."""

    pages: list[ExtractedPage] = field(default_factory=list)

    @property
    def page_texts(self) -> list[str]:
        """Texto de cada página, en orden (vacío si la página no tenía texto)."""
        return [page.text for page in self.pages]

    @property
    def text(self) -> str:
        """Texto completo del documento."""
        return "\n\n".join(page.text for page in self.pages if page.text)

    @property
    def ocr_pages(self) -> int:
        """Páginas cuyo texto salió del OCR."""
        return sum(1 for page in self.pages if page.ocr)


def _pdfium() -> Any:
    """Importa pypdfium2 (grupo ``ocr``) o falla con el mensaje que dice qué instalar."""
    try:
        import pypdfium2
    except ImportError as exc:
        raise OcrUnavailableError(
            "La ingesta de PDF necesita el grupo opcional 'ocr' (pypdfium2 + Pillow): "
            f"{INSTALL_HINT}."
        ) from exc
    return pypdfium2


def require_pdf_support() -> None:
    """Comprueba que pypdfium2 está instalado, para fallar antes de tocar ningún PDF."""
    _pdfium()


def _render_png(page: Any, dpi: int) -> bytes:
    """Rasteriza la página a PNG a la resolución pedida (Pillow codifica)."""
    bitmap = page.render(scale=max(1, dpi) / 72.0)
    try:
        image = bitmap.to_pil()
    finally:
        bitmap.close()
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def extract_pdf_text(
    pdf_bytes: bytes,
    *,
    engine: OcrEngine | None,
    dpi: int = 220,
    min_chars_per_page: int = 80,
) -> ExtractedText:
    """Texto de cada página del PDF: capa nativa y, donde no la hay, OCR.

    Args:
        pdf_bytes: contenido del fichero.
        engine: motor OCR, o ``None`` para usar solo la capa de texto (una
            página escaneada queda vacía).
        dpi: resolución de rasterizado de las páginas que van al OCR.
        min_chars_per_page: letras mínimas de la capa nativa para darla por
            válida (:func:`text_layer_is_usable`).
    """
    pdfium = _pdfium()
    document = pdfium.PdfDocument(pdf_bytes)
    extracted = ExtractedText()
    try:
        for index in range(len(document)):
            page = document[index]
            try:
                textpage = page.get_textpage()
                try:
                    native = clean_extracted_text(textpage.get_text_bounded())
                finally:
                    textpage.close()
                text, used_ocr = native, False
                if not text_layer_is_usable(native, min_chars_per_page):
                    if engine is None:
                        logger.debug("Página %d sin capa de texto y OCR apagado", index + 1)
                    else:
                        # La limpieza es idempotente: Tesseract ya la aplica, pero
                        # el contrato no depende de que un segundo motor lo haga.
                        recognized = clean_extracted_text(engine.recognize(_render_png(page, dpi)))
                        if len(recognized) > len(native):
                            text, used_ocr = recognized, True
            finally:
                page.close()
            extracted.pages.append(ExtractedPage(number=index + 1, text=text, ocr=used_ocr))
    finally:
        document.close()
    return extracted


def extract_image_text(
    image_bytes: bytes, *, suffix: str, engine: OcrEngine | None
) -> ExtractedText:
    """Texto de una imagen: solo puede salir del OCR (sin motor, no hay texto)."""
    if engine is None:
        return ExtractedText()
    text = clean_extracted_text(engine.recognize(image_bytes, suffix=suffix))
    return ExtractedText(pages=[ExtractedPage(number=1, text=text, ocr=True)])


def extract_document_text(
    content: bytes,
    *,
    suffix: str,
    engine: OcrEngine | None,
    dpi: int = 220,
    min_chars_per_page: int = 80,
) -> ExtractedText:
    """Despacha por formato: PDF (capa de texto + OCR) o imagen (solo OCR).

    Raises:
        ValueError: si el formato no está entre :data:`SUPPORTED_SUFFIXES`.
    """
    suffix = suffix.lower()
    if suffix in PDF_SUFFIXES:
        return extract_pdf_text(
            content, engine=engine, dpi=dpi, min_chars_per_page=min_chars_per_page
        )
    if suffix in IMAGE_SUFFIXES:
        return extract_image_text(content, suffix=suffix, engine=engine)
    raise ValueError(
        f"Formato no soportado: {suffix!r} (admitidos: {', '.join(sorted(SUPPORTED_SUFFIXES))})"
    )
