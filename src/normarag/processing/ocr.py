"""Extracción de texto de PDF e imágenes locales, con OCR opcional.

Dos piezas, las dos de importación perezosa:

* **Lectura** con el grupo opcional ``ocr``: pypdfium2 para el PDF (capa de
  texto nativa página a página y rasterizado de las páginas que no la tienen)
  y Pillow para las imágenes.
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

El contenido de un fichero local no es de fiar (a un buzón lo alimenta
cualquiera), así que la extracción se defiende de él:

* **Al motor solo llegan PNG generados aquí.** Tesseract trata un fichero que
  no reconoce como imagen como una *lista de rutas* de imágenes y reconoce
  cada una: con los bytes de un ``.png`` cualquiera se le podía hacer leer (e
  indexar) otras imágenes accesibles para el proceso. Toda imagen se abre con
  Pillow (formatos acotados), se decodifica, se mide y se reescribe como PNG,
  y :class:`TesseractEngine` rechaza lo que no empiece por la firma PNG.
* **Presupuesto de píxeles** (:data:`MAX_RASTER_PIXELS`) por página
  rasterizada y por imagen: un PDF de pocos bytes con un MediaBox enorme, o un
  PNG de pocos KB que se descomprime a gigapíxeles, agotaban la memoria.
* **Tope de páginas** por documento y **tiempo máximo por página**: la página
  que agota su tiempo de OCR se marca (:attr:`ExtractedPage.error`) y el
  documento sigue con las demás.

Sin el grupo instalado, o con OCR activo y sin binario o sin su idioma, se
falla con :class:`OcrUnavailableError` y un mensaje que dice qué instalar. Un
fichero ilegible o fuera de los límites es :class:`InvalidDocumentError`. La
ingesta del BOE no pasa por aquí y no se entera de nada de esto.
"""

from __future__ import annotations

import importlib.util
import io
import logging
import math
import re
import shutil
import subprocess
import tempfile
import unicodedata
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

from normarag.config import Settings

if TYPE_CHECKING:  # Solo para los tipos: Pillow es opcional y se importa tarde.
    from PIL.Image import Image as PilImage

logger = logging.getLogger("normarag.processing.ocr")

PDF_SUFFIXES = frozenset({".pdf"})
#: Formatos de imagen admitidos. Se abren SIEMPRE con Pillow (ver
#: :data:`_PILLOW_FORMATS`), nunca se entregan tal cual al motor.
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"})
SUPPORTED_SUFFIXES = PDF_SUFFIXES | IMAGE_SUFFIXES

#: Tope por defecto para reconocer UNA página (``NORMARAG_OCR_PAGE_TIMEOUT_SECONDS``).
#: Una A4 a 220 ppp tarda 2-10 s en CPU; el tope evita que un binario colgado
#: retenga al worker indefinidamente.
TESSERACT_PAGE_TIMEOUT_SECONDS = 180.0
#: Páginas por documento por defecto (``NORMARAG_LOCAL_MAX_PAGES``).
DEFAULT_MAX_PAGES = 1000
#: Píxeles máximos de una página rasterizada o de una imagen que llega al
#: motor: ~A4 a 600 ppp, ~40 MB en escala de grises. Sin tope, un PDF de 580
#: bytes con un MediaBox de 8000 × 8000 pt a 220 ppp pedía unos 600 Mpx (4 GB
#: de RSS en el worker, que RQ además reintentaba).
MAX_RASTER_PIXELS = 40_000_000
INSTALL_HINT = "pip install 'normarag[ocr]'"

#: Decodificadores que Pillow puede probar al abrir una imagen. Acotarlos deja
#: fuera formatos que no se esperan en un buzón de documentos y que amplían la
#: superficie de ataque (EPS, por ejemplo, invocaría Ghostscript).
_PILLOW_FORMATS = ("PNG", "JPEG", "TIFF", "BMP", "WEBP")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_LIST_LANGS_TIMEOUT_SECONDS = 30.0

#: Espacios dentro de una línea, incluidos los que la capa de texto de un PDF
#: usa en lugar del espacio normal: no separable (U+00A0), de cifra (U+2007) y
#: no separable estrecho (U+202F).
_INLINE_SPACE_RE = re.compile(r"[ \t   ]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
#: Guion de final de línea seguido de minúscula: "admi-\\nnistrativo". Lo que
#: se hace con él lo decide :func:`_join_line_break`. Solo minúscula: "Real
#: Decreto-\\nLey" o un guion de lista no se tocan.
_HYPHEN_BREAK_RE = re.compile(r"(\w+)-\n([a-záéíóúñü]\w*)")
_WORD_RE = re.compile(r"\w+")
_INLINE_COMPOUND_RE = re.compile(r"\w+-\w+")
_ACCENTED_VOWELS = frozenset("áéíóú")
#: Segundos elementos que nunca son un trozo de palabra partida: "Real
#: Decreto-\\nley 5/2023" es "Decreto-ley", no "Decretoley".
_COMPOUND_TAILS = frozenset({"ley", "leyes"})
#: Primeros elementos de compuestos con guion frecuentes en textos jurídicos que
#: no llevan tilde (los esdrújulos con tilde, "político-", "económico-",
#: "jurídico-", los reconoce la regla general de :func:`_join_line_break`).
_COMPOUND_HEADS = frozenset({"contencioso", "franco", "hispano", "socio"})
#: Ligaduras tipográficas que la capa de texto de un PDF conserva tal cual, y el
#: guion blando (U+00AD) que algunos PDF dejan donde partieron la palabra. Se
#: sustituyen a mano en vez de usar NFKC porque NFKC también convierte "1.ª" en
#: "1.a" y "2.º" en "2.o", y esos ordinales son parte del texto legal.
_LIGATURES = str.maketrans(
    {
        "ﬀ": "ff",
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "­": "",
    }
)


class OcrUnavailableError(RuntimeError):
    """Falta el grupo opcional ``ocr``, el binario del motor o su idioma."""


class OcrError(RuntimeError):
    """El motor falló al reconocer una imagen concreta."""


class OcrTimeoutError(OcrError):
    """El motor superó el tiempo máximo con una página."""


class InvalidDocumentError(ValueError):
    """El fichero no se puede leer o supera los límites de la ingesta.

    Depende solo del contenido y de la configuración: reintentarlo sin cambiar
    ninguno de los dos repetiría el mismo fallo, así que el pipeline lo marca
    ``rechazado`` y no vuelve sobre él (ver ``ingestion/registry.py``).
    """


class OcrEngine(Protocol):
    """Interfaz mínima de un motor OCR: PNG generado por la extracción -> texto."""

    def recognize(self, png: bytes) -> str:
        """Texto reconocido en la imagen, ya pasado por :func:`clean_extracted_text`."""
        ...


class TesseractEngine:
    """Tesseract vía subprocess: ``tesseract <imagen.png> stdout -l <idiomas>``.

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

    def recognize(self, png: bytes) -> str:
        """Reconoce un PNG escribiéndolo en un temporal (Tesseract lee ficheros).

        Solo admite PNG, y la extracción solo le entrega PNG que ha escrito
        Pillow: un fichero que Tesseract no reconoce como imagen lo interpreta
        como una lista de rutas a reconocer, así que los bytes de un fichero del
        usuario nunca deben llegar aquí.

        Raises:
            OcrError: si no es un PNG o si el binario termina con error.
            OcrTimeoutError: si supera ``timeout_seconds``.
        """
        if not png.startswith(_PNG_SIGNATURE):
            raise OcrError(
                "El motor OCR solo acepta PNG generados por la extracción, nunca los "
                "bytes de un fichero tal cual"
            )
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            handle.write(png)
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
            raise OcrTimeoutError(
                f"Tesseract superó los {self.timeout_seconds:.0f} s con una página"
            ) from exc
        finally:
            image_path.unlink(missing_ok=True)
        if result.returncode != 0:
            raise OcrError(
                f"Tesseract terminó con código {result.returncode}: {result.stderr.strip()}"
            )
        return clean_extracted_text(result.stdout)


def tesseract_languages(command: str = "tesseract") -> set[str]:
    """Idiomas que el binario tiene instalados (``tesseract --list-langs``).

    Raises:
        OcrUnavailableError: si no se puede ejecutar el binario.
    """
    try:
        result = subprocess.run(
            [command, "--list-langs"],
            check=False,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=_LIST_LANGS_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise OcrUnavailableError(
            f"No se pudieron consultar los idiomas de '{command}': {exc}"
        ) from exc
    # Tesseract 4/5 escribe la lista en stdout (las 3.x, en stderr) tras una
    # cabecera "List of available languages in ...".
    return {
        line.strip()
        for line in f"{result.stdout}\n{result.stderr}".splitlines()
        if line.strip() and not line.startswith("List of available languages")
    }


def _missing_languages(settings: Settings, command: str) -> list[str]:
    available = tesseract_languages(command)
    return [lang for lang in settings.ocr_languages.split("+") if lang not in available]


def _language_package(lang: str) -> str:
    """Paquete de Debian/Ubuntu de un idioma de Tesseract (``chi_sim`` -> ``...-chi-sim``)."""
    return "tesseract-ocr-" + lang.lower().replace("_", "-").replace("/", "-")


def build_ocr_engine(settings: Settings) -> OcrEngine | None:
    """Motor configurado, o ``None`` con el OCR apagado.

    Falla rápido (:class:`OcrUnavailableError`) si el OCR está activo y falta
    el binario o alguno de sus idiomas: mejor un mensaje al arrancar la
    ingesta que un error por documento que deja el registro lleno de fallos
    idénticos.
    """
    if not settings.ocr_enabled:
        return None
    if settings.ocr_engine == "tesseract":
        engine = TesseractEngine(
            settings.ocr_languages, timeout_seconds=settings.ocr_page_timeout_seconds
        )
        faltan = _missing_languages(settings, engine.command)
        if faltan:
            raise OcrUnavailableError(
                f"Tesseract no tiene el idioma {', '.join(faltan)} "
                f"(NORMARAG_OCR_LANGUAGES={settings.ocr_languages}). Instala "
                f"{' '.join(_language_package(lang) for lang in faltan)} o cambia los idiomas."
            )
        return engine
    raise ValueError(f"Motor OCR no soportado: {settings.ocr_engine!r}")


def missing_ocr_requirements(settings: Settings) -> list[str]:
    """Lo que falta para que el OCR configurado funcione (vacío si está apagado).

    Lo comprueba el worker al arrancar (``ingestion/worker.py``), no la API: la
    API no reconoce documentos, y exigirle el binario la tumbaba por una
    capacidad que no usa.
    """
    if not settings.ocr_enabled:
        return []
    faltan: list[str] = []
    for module, package in (("pypdfium2", "pypdfium2"), ("PIL", "Pillow")):
        if importlib.util.find_spec(module) is None:
            faltan.append(f"grupo ocr ({package}): {INSTALL_HINT}")
    command = settings.ocr_engine
    if shutil.which(command) is None:
        faltan.append(
            f"binario {command} en el PATH (apt-get install tesseract-ocr "
            f"{' '.join(_language_package(lang) for lang in settings.ocr_languages.split('+'))})"
        )
        return faltan
    try:
        faltan.extend(
            f"idioma {lang} de {command} ({_language_package(lang)})"
            for lang in _missing_languages(settings, command)
        )
    except OcrUnavailableError as exc:
        faltan.append(str(exc))
    return faltan


def ensure_ocr_available(settings: Settings) -> None:
    """Falla si el OCR está activo y le falta alguna pieza (lista completa).

    Raises:
        OcrUnavailableError: con todo lo que falta, no solo lo primero.
    """
    faltan = missing_ocr_requirements(settings)
    if faltan:
        raise OcrUnavailableError(
            "El OCR está activo (NORMARAG_OCR_ENABLED=true) y falta: "
            + "; ".join(faltan)
            + ". Construye la imagen con 'ocr' en EXTRAS (IMAGE_EXTRAS en compose) "
            "o desactiva el OCR."
        )


def _is_compound(head: str, tail: str, words: set[str], compounds: set[str]) -> bool:
    """¿El guion de "head-\\ntail" es de un compuesto ("político-administrativo")?

    Sin diccionario, con indicios en orden: la palabra unida aparece en el
    propio texto (era un corte); el compuesto aparece con su guion en otra
    línea; "-ley"/"-leyes" ("Decreto-ley"); un primer elemento conocido sin
    tilde ("contencioso-"); o la forma de los compuestos de dos adjetivos, cuyo
    primer elemento acaba en -o y suele ser esdrújulo con tilde ("económico-",
    "jurídico-"), con dos elementos largos. Un trozo de palabra partida casi
    nunca reúne eso: "funcio-", "admi-", "méto-" (con "dos" detrás).
    """
    head_l, tail_l = head.lower(), tail.lower()
    if head_l + tail_l in words:
        return False
    if f"{head_l}-{tail_l}" in compounds or tail_l in _COMPOUND_TAILS:
        return True
    if head_l in _COMPOUND_HEADS:
        return True
    return (
        head_l.endswith("o")
        and len(head_l) >= 5
        and len(tail_l) >= 5
        and any(ch in _ACCENTED_VOWELS for ch in head_l)
    )


def _join_line_break(text: str) -> str:
    """Une las palabras partidas a final de línea y conserva los compuestos.

    "admi-\\nnistrativo" -> "administrativo" (texto justificado, habitual en
    escaneos); "político-\\nadministrativo" -> "político-administrativo".
    """
    if "-\n" not in text:
        return text
    words = {w.lower() for w in _WORD_RE.findall(text)}
    compounds = {c.lower() for c in _INLINE_COMPOUND_RE.findall(text)}

    def replace(match: re.Match[str]) -> str:
        head, tail = match.group(1), match.group(2)
        if _is_compound(head, tail, words, compounds):
            return f"{head}-{tail}"
        return head + tail

    return _HYPHEN_BREAK_RE.sub(replace, text)


def clean_extracted_text(text: str) -> str:
    """Normaliza el texto que sale de la capa del PDF o del OCR.

    Saltos de línea unificados, ligaduras y guiones blandos resueltos, espacios
    colapsados dentro de cada línea, palabras partidas a final de línea unidas
    ("admi-\\nnistrativo") sin romper los compuestos con guion
    ("contencioso-administrativo", "Decreto-ley") y nunca más de una línea en
    blanco seguida. Es la limpieza que boe-rag-legal aplicaba a sus documentos
    locales, más la unión de guiones y sin NFKC, que destruía los ordinales
    "1.ª"/"2.º".
    """
    text = unicodedata.normalize("NFC", text or "").translate(_LIGATURES)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    lines = [_INLINE_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    joined = _join_line_break("\n".join(lines))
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
    #: Motivo por el que el OCR de la página no terminó (tiempo agotado); el
    #: texto es entonces el nativo, si lo había. Vacío si todo fue bien.
    error: str = ""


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

    @property
    def failed_pages(self) -> list[int]:
        """Números de las páginas cuyo OCR no terminó."""
        return [page.number for page in self.pages if page.error]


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


def _pillow() -> Any:
    """Importa ``PIL.Image`` (grupo ``ocr``) o falla con el mensaje que dice qué instalar."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise OcrUnavailableError(
            "El OCR necesita el grupo opcional 'ocr' (pypdfium2 + Pillow): "
            f"{INSTALL_HINT}."
        ) from exc
    return Image


def require_pdf_support() -> None:
    """Comprueba que pypdfium2 está instalado, para fallar antes de tocar ningún PDF."""
    _pdfium()


def require_image_support() -> None:
    """Comprueba que Pillow está instalado (imágenes y rasterizado para el OCR)."""
    _pillow()


def _check_page_count(pages: int, max_pages: int) -> None:
    if pages > max_pages:
        raise InvalidDocumentError(
            f"{pages} páginas, más que el máximo de {max_pages} por documento "
            "(NORMARAG_LOCAL_MAX_PAGES)"
        )


def _raster_scale(width_pt: float, height_pt: float, dpi: int, max_pixels: int) -> float:
    """Escala de rasterizado: ``dpi/72`` salvo que la página pase de ``max_pixels``."""
    scale = dpi / 72.0
    area = width_pt * height_pt
    if area * scale * scale > max_pixels:
        scale = math.sqrt(max_pixels / area)
    return scale


def _render_png(page: Any, *, number: int, dpi: int, max_pixels: int) -> bytes | None:
    """Rasteriza la página a PNG en escala de grises (``None`` si no tiene área).

    La escala se acota con el tamaño de la página: una página enorme se
    rasteriza a menos resolución en lugar de reservar gigas de mapa de bits.
    El PNG se escribe antes de cerrar el mapa de bits: la imagen de Pillow
    comparte su memoria con él.
    """
    width, height = page.get_size()
    if width <= 0 or height <= 0:
        logger.warning("Página %d sin área (%s × %s pt): no se rasteriza", number, width, height)
        return None
    scale = _raster_scale(width, height, dpi, max_pixels)
    if scale < dpi / 72.0:
        logger.warning(
            "Página %d de %.0f × %.0f pt: se rasteriza a %.0f ppp en vez de %d "
            "(máximo %d Mpx por página)",
            number,
            width,
            height,
            scale * 72,
            dpi,
            max_pixels // 1_000_000,
        )
    bitmap = page.render(scale=scale, grayscale=True)
    try:
        buffer = io.BytesIO()
        bitmap.to_pil().save(buffer, format="PNG")
    finally:
        bitmap.close()
    return buffer.getvalue()


def _recognize_page(engine: OcrEngine, png: bytes, number: int) -> tuple[str, str]:
    """``(texto, error)`` de una página: un tiempo agotado no tumba el documento."""
    try:
        return clean_extracted_text(engine.recognize(png)), ""
    except OcrTimeoutError as exc:
        logger.warning("Página %d: %s; se marca y se sigue con las demás", number, exc)
        return "", f"OCR sin terminar: {exc}"


def extract_pdf_text(
    pdf_bytes: bytes,
    *,
    engine: OcrEngine | None,
    dpi: int = 220,
    min_chars_per_page: int = 80,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_pixels: int = MAX_RASTER_PIXELS,
) -> ExtractedText:
    """Texto de cada página del PDF: capa nativa y, donde no la hay, OCR.

    Args:
        pdf_bytes: contenido del fichero.
        engine: motor OCR, o ``None`` para usar solo la capa de texto (una
            página escaneada queda vacía).
        dpi: resolución de rasterizado de las páginas que van al OCR.
        min_chars_per_page: letras mínimas de la capa nativa para darla por
            válida (:func:`text_layer_is_usable`).
        max_pages: páginas máximas del documento.
        max_pixels: píxeles máximos de una página rasterizada.

    Raises:
        InvalidDocumentError: PDF ilegible o cifrado, o con más de ``max_pages``.
    """
    pdfium = _pdfium()
    try:
        document = pdfium.PdfDocument(pdf_bytes)
    except pdfium.PdfiumError as exc:
        raise InvalidDocumentError(f"PDF ilegible: {exc}") from exc
    extracted = ExtractedText()
    try:
        total = len(document)
        _check_page_count(total, max_pages)
        for index in range(total):
            number = index + 1
            try:
                page = document[index]
                try:
                    textpage = page.get_textpage()
                    try:
                        native = clean_extracted_text(textpage.get_text_bounded())
                    finally:
                        textpage.close()
                    needs_ocr = not text_layer_is_usable(native, min_chars_per_page)
                    png = None
                    if needs_ocr and engine is None:
                        logger.debug("Página %d sin capa de texto y OCR apagado", number)
                    elif needs_ocr:
                        png = _render_png(page, number=number, dpi=dpi, max_pixels=max_pixels)
                finally:
                    page.close()
            except pdfium.PdfiumError as exc:
                # Una página que pdfium no puede leer o pintar no mejora al reintentar.
                raise InvalidDocumentError(f"página {number} ilegible: {exc}") from exc
            # El OCR corre con la página ya cerrada: el PNG no depende de ella.
            text, used_ocr, error = native, False, ""
            if png is not None and engine is not None:
                recognized, error = _recognize_page(engine, png, number)
                if len(recognized) > len(native):
                    text, used_ocr = recognized, True
            extracted.pages.append(
                ExtractedPage(number=number, text=text, ocr=used_ocr, error=error)
            )
    finally:
        document.close()
    return extracted


def _open_image(data: bytes) -> PilImage:
    """Abre la imagen con Pillow (solo cabecera) o la rechaza."""
    image_module = _pillow()
    try:
        with warnings.catch_warnings():
            # Por encima de Image.MAX_IMAGE_PIXELS Pillow solo avisa (y por
            # encima del doble, falla): aquí las dos cosas son un rechazo.
            warnings.simplefilter("error", image_module.DecompressionBombWarning)
            return image_module.open(io.BytesIO(data), formats=_PILLOW_FORMATS)
    except Exception as exc:  # noqa: BLE001 - cualquier fallo del decodificador
        raise InvalidDocumentError(
            f"no es una imagen legible ({', '.join(_PILLOW_FORMATS)}): {exc}"
        ) from exc


def _for_ocr(frame: PilImage) -> PilImage:
    """La página en un modo que PNG y Tesseract admiten, sin perder el texto.

    Las transparencias se aplanan sobre blanco (convertir RGBA a RGB sin más
    deja negro el fondo transparente, y el texto negro desaparece); CMYK y
    los demás modos de color pasan a RGB; 16 o 32 bits, a 8 con su rango.
    """
    from PIL import Image

    if frame.mode in ("1", "L", "RGB"):
        return frame
    if frame.mode == "P":
        frame = frame.convert("RGBA")
    if "A" in frame.getbands() or frame.mode in ("RGBa", "La"):
        rgba = frame.convert("RGBA")
        flat = Image.new("RGB", rgba.size, "white")
        flat.paste(rgba, mask=rgba.getchannel("A"))
        return flat
    if frame.mode.startswith("I") or frame.mode == "F":
        gray = frame.convert("F")
        low, high = cast("tuple[float, float]", gray.getextrema())
        scale = 255.0 / (high - low) if high > low else 1.0
        return gray.point(lambda v: (v - low) * scale).convert("L")
    return frame.convert("RGB")


def _frame_png(image: PilImage, index: int, max_pixels: int) -> bytes:
    """La página ``index`` de la imagen, medida, decodificada y reescrita como PNG."""
    from PIL import ImageOps

    number = index + 1
    with warnings.catch_warnings():
        # Pillow vuelve a medir al cambiar de página o al decodificar: por
        # encima de su propio límite, también es un rechazo (ver _open_image).
        warnings.simplefilter("error", _pillow().DecompressionBombWarning)
        try:
            image.seek(index)
        except Exception as exc:  # noqa: BLE001 - cualquier fallo del decodificador
            raise InvalidDocumentError(f"página {number} ilegible: {exc}") from exc
        if image.format == "JPEG" and image.width * image.height > max_pixels:
            # Una foto grande de un documento: JPEG puede decodificarse ya
            # reducido (1/2, 1/4, 1/8) sin pasar por la resolución completa.
            factor = math.sqrt(image.width * image.height / max_pixels)
            reduce = min(8, 2 ** math.ceil(math.log2(factor)))
            image.draft("L", (image.width // reduce, image.height // reduce))
        width, height = image.size
        if width * height > max_pixels:
            raise InvalidDocumentError(
                f"la página {number} mide {width} × {height} px, más que el máximo "
                f"de {max_pixels // 1_000_000} Mpx"
            )
        try:
            image.load()
        except Exception as exc:  # noqa: BLE001
            raise InvalidDocumentError(f"página {number} ilegible: {exc}") from exc
    try:
        oriented = ImageOps.exif_transpose(image)
    except Exception:  # noqa: BLE001 - un EXIF roto no invalida la imagen
        logger.warning("Página %d: orientación EXIF ilegible; se usa tal cual", number)
        oriented = image.copy()
    buffer = io.BytesIO()
    _for_ocr(oriented).save(buffer, format="PNG")
    return buffer.getvalue()


def iter_image_pages(
    data: bytes, *, max_pages: int = DEFAULT_MAX_PAGES, max_pixels: int = MAX_RASTER_PIXELS
) -> Iterator[bytes]:
    """Cada página de la imagen (los TIFF pueden tener varias) como PNG reescrito.

    Es la única vía por la que una imagen del usuario llega al motor: Pillow la
    abre con formatos acotados, se mide ANTES de decodificarla, se decodifica,
    se endereza según su EXIF y se vuelve a codificar como PNG. Las páginas se
    generan de una en una: un TIFF largo no se tiene entero en memoria.

    Raises:
        InvalidDocumentError: no es una imagen legible, tiene más de
            ``max_pages`` páginas o alguna pasa de ``max_pixels``.
    """
    image = _open_image(data)
    with image:
        try:
            frames = getattr(image, "n_frames", 1)
        except Exception as exc:  # noqa: BLE001 - cualquier fallo del decodificador
            raise InvalidDocumentError(f"imagen ilegible: {exc}") from exc
        _check_page_count(frames, max_pages)
        for index in range(frames):
            yield _frame_png(image, index, max_pixels)


def extract_image_text(
    image_bytes: bytes,
    *,
    engine: OcrEngine | None,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_pixels: int = MAX_RASTER_PIXELS,
) -> ExtractedText:
    """Texto de una imagen: solo puede salir del OCR (sin motor, no hay texto).

    El motor recibe las páginas reescritas por :func:`iter_image_pages`, nunca
    ``image_bytes``.
    """
    if engine is None:
        return ExtractedText()
    extracted = ExtractedText()
    pages = iter_image_pages(image_bytes, max_pages=max_pages, max_pixels=max_pixels)
    for number, png in enumerate(pages, start=1):
        text, error = _recognize_page(engine, png, number)
        extracted.pages.append(ExtractedPage(number=number, text=text, ocr=True, error=error))
    return extracted


def extract_document_text(
    content: bytes,
    *,
    suffix: str,
    engine: OcrEngine | None,
    dpi: int = 220,
    min_chars_per_page: int = 80,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_pixels: int = MAX_RASTER_PIXELS,
) -> ExtractedText:
    """Despacha por formato: PDF (capa de texto + OCR) o imagen (solo OCR).

    Raises:
        ValueError: si el formato no está entre :data:`SUPPORTED_SUFFIXES`.
        InvalidDocumentError: fichero ilegible o fuera de los límites.
    """
    suffix = suffix.lower()
    if suffix in PDF_SUFFIXES:
        return extract_pdf_text(
            content,
            engine=engine,
            dpi=dpi,
            min_chars_per_page=min_chars_per_page,
            max_pages=max_pages,
            max_pixels=max_pixels,
        )
    if suffix in IMAGE_SUFFIXES:
        return extract_image_text(
            content, engine=engine, max_pages=max_pages, max_pixels=max_pixels
        )
    raise ValueError(
        f"Formato no soportado: {suffix!r} (admitidos: {', '.join(sorted(SUPPORTED_SUFFIXES))})"
    )
