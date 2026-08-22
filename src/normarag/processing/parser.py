"""Parser del XML de documento del BOE (lxml).

El XML oficial (``https://www.boe.es/diario_boe/xml.php?id=BOE-A-...``) tiene la
estructura ``<documento><metadatos>...<analisis>...<texto>...``. El bloque
``<texto>`` contiene párrafos ``<p class="...">`` cuyas clases codifican la
estructura jurídica: ``titulo_num``/``titulo_tit`` (títulos), ``capitulo_num``/
``capitulo_tit`` (capítulos), ``articulo`` (encabezado de artículo) y clases de
párrafo normal (``parrafo``, ``parrafo_2``...). Este parser reconstruye la
jerarquía {norma -> títulos/capítulos -> artículos} para el chunking estructural.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from lxml import etree

#: "Artículo 14." / "Artículo 14. Objeto." / "Artículo único. ..." y también sin
#: punto final ("Artículo 14"), habitual cuando la rúbrica va en su propio <p>.
#: Sin la variante sin punto, el encabezado no se reconocía y el artículo entero
#: quedaba absorbido en el cuerpo del artículo anterior.
#: El límite de longitud evita que un párrafo de cuerpo mal clasificado se
#: convierta en etiqueta de artículo: una etiqueta real es corta.
ARTICLE_RE = re.compile(r"^(Art[íi]culo\s+[^.]{1,60}?)(?:\.\s*(.*))?$")
#: "Disposición final primera. Entrada en vigor." y variantes.
DISPOSITION_RE = re.compile(
    r"^(Disposici[óo]n\s+(?:adicional|transitoria|derogatoria|final)(?:\s+\S+)?)\.\s*(.*)$",
    re.IGNORECASE,
)
#: Clases de <p> que pueden encabezar una disposición (además de "articulo").
_DISPOSITION_CLASSES = {"articulo", "centro_redonda", "disposicion", "disposicion_num"}


@dataclass(slots=True)
class ParsedArticle:
    """Unidad estructural mínima de recuperación (artículo o disposición)."""

    label: str  #: "Artículo 14" o "Disposición final primera"
    heading: str  #: rúbrica del artículo ("Objeto", "Ámbito de aplicación"...)
    heading_path: tuple[str, ...]  #: ("TÍTULO I — ...", "CAPÍTULO II — ...")
    text: str  #: cuerpo del artículo (sin el encabezado)


@dataclass(slots=True)
class ParsedDocument:
    """Documento BOE parseado con metadatos y artículos estructurados."""

    doc_id: str
    titulo: str
    rango: str
    departamento: str
    fecha_publicacion: str  #: ISO AAAA-MM-DD ("" si desconocida)
    url_oficial: str
    materias: tuple[str, ...] = ()
    preamble: str = ""
    articles: list[ParsedArticle] = field(default_factory=list)
    #: Fecha de la consolidación (ISO) cuando el documento procede de la API de
    #: legislación consolidada; vacía si es el texto del diario tal cual.
    fecha_consolidacion: str = ""


def _iso_date(raw: str | None) -> str:
    """Convierte "AAAAMMDD" del BOE a ISO "AAAA-MM-DD"."""
    if raw and len(raw) == 8 and raw.isdigit():
        return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
    return raw or ""


def article_slug(label: str) -> str:
    """Normaliza la etiqueta de un artículo a un slug estable para ids.

    "Artículo 14 bis" -> "art-14-bis"; "Disposición final primera" ->
    "disposicion-final-primera". Determinista: mismo label => mismo slug.
    """
    ascii_label = (
        unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode("ascii").lower()
    )
    ascii_label = ascii_label.replace("articulo", "art")
    return re.sub(r"[^a-z0-9]+", "-", ascii_label).strip("-")


def _paragraph_text(p: etree._Element) -> str:
    return " ".join("".join(p.itertext()).split())


class _TextoWalker:
    """Máquina de estados que agrupa los <p> del texto en artículos."""

    def __init__(self) -> None:
        self.preamble_parts: list[str] = []
        self.articles: list[ParsedArticle] = []
        self._titulo: str | None = None
        self._capitulo: str | None = None
        self._seccion: str | None = None
        self._current: ParsedArticle | None = None
        self._current_body: list[str] = []

    def _flush(self) -> None:
        if self._current is not None:
            self._current.text = "\n".join(self._current_body).strip()
            self.articles.append(self._current)
        self._current = None
        self._current_body = []

    def _path(self) -> tuple[str, ...]:
        return tuple(p for p in (self._titulo, self._capitulo, self._seccion) if p)

    def _start_unit(self, label: str, heading: str) -> None:
        self._flush()
        self._current = ParsedArticle(
            label=label.strip(),
            heading=heading.strip().rstrip("."),
            heading_path=self._path(),
            text="",
        )

    def feed(self, cls: str, text: str) -> None:
        if not text:
            return
        if cls.startswith("titulo"):
            # "titulo_num" abre título nuevo; "titulo_tit" añade la rúbrica.
            if cls.endswith("_num") or self._titulo is None:
                self._titulo = text
                self._capitulo = None
                self._seccion = None
            else:
                self._titulo = f"{self._titulo} — {text}"
            return
        if cls.startswith("capitulo"):
            if cls.endswith("_num") or self._capitulo is None:
                self._capitulo = text
                self._seccion = None
            else:
                self._capitulo = f"{self._capitulo} — {text}"
            return
        if cls.startswith("seccion"):
            # Las secciones se ignoraban: su rúbrica acababa dentro del cuerpo
            # del artículo anterior y se perdía como nivel de la jerarquía.
            if cls.endswith("_num") or self._seccion is None:
                self._seccion = text
            else:
                self._seccion = f"{self._seccion} — {text}"
            return
        if cls.startswith("anexo"):
            # Los anexos (tablas, formularios, listados técnicos) se agregaban al
            # último artículo. Son unidad propia: se citan por su número.
            self._titulo = self._capitulo = self._seccion = None
            self._start_unit(text, "")
            return
        article = ARTICLE_RE.match(text) if cls == "articulo" else None
        disposition = DISPOSITION_RE.match(text) if cls in _DISPOSITION_CLASSES else None
        if article:
            # group(2) es None cuando el encabezado no lleva rúbrica ("Artículo 14").
            self._start_unit(article.group(1), article.group(2) or "")
            return
        if disposition:
            self._start_unit(disposition.group(1), disposition.group(2) or "")
            return
        if self._current is not None:
            self._current_body.append(text)
        else:
            self.preamble_parts.append(text)

    def finish(self) -> None:
        self._flush()


def parse_boe_document(xml_bytes: bytes) -> ParsedDocument:
    """Parsea el XML oficial de un documento del BOE.

    Args:
        xml_bytes: contenido del XML tal y como lo sirve boe.es.

    Returns:
        Documento estructurado con metadatos, preámbulo y lista de artículos.

    Raises:
        ValueError: si el XML no tiene la estructura esperada de <documento>.
    """
    root = etree.fromstring(xml_bytes)
    meta = root.find("metadatos")
    if meta is None:
        raise ValueError("XML BOE sin bloque <metadatos>: estructura no reconocida")

    doc_id = (meta.findtext("identificador") or "").strip()
    if not doc_id:
        raise ValueError("XML BOE sin <identificador>")

    walker = _TextoWalker()
    texto = root.find("texto")
    if texto is not None:
        for p in texto.iter("p"):
            walker.feed(p.get("class", "") or "", _paragraph_text(p))
    walker.finish()

    return ParsedDocument(
        doc_id=doc_id,
        titulo=(meta.findtext("titulo") or "").strip(),
        rango=(meta.findtext("rango") or "").strip(),
        departamento=(meta.findtext("departamento") or "").strip(),
        fecha_publicacion=_iso_date(meta.findtext("fecha_publicacion")),
        url_oficial=f"https://www.boe.es/diario_boe/txt.php?id={doc_id}",
        materias=tuple(
            m.text.strip() for m in root.findall(".//analisis/materias/materia") if m.text
        ),
        preamble="\n".join(walker.preamble_parts).strip(),
        articles=walker.articles,
    )
