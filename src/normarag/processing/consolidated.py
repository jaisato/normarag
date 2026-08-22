"""Parser del XML de legislación consolidada del BOE.

La API de datos abiertos sirve, además del diario, la **legislación
consolidada**: el texto vigente de cada norma con sus reformas incorporadas
(``/datosabiertos/api/legislacion-consolidada/id/{BOE-A-...}``). Para un
asistente normativo esta es la fuente correcta: el diario contiene la norma *tal
como se publicó*, y responder hoy con el texto de 2015 de un artículo reformado
en 2018 es el peor fallo posible del producto.

Estructura del XML (una sola petición trae todo):

* ``data/metadatos``: identificador, título, rango, fechas y
  ``fecha_actualizacion`` de la consolidación.
* ``data/texto/bloque``: un bloque por unidad. ``tipo="encabezado"`` (títulos,
  capítulos, secciones), ``tipo="precepto"`` (artículos y disposiciones),
  ``tipo="preambulo"`` y ``tipo="firma"``.
* Cada bloque contiene una o más ``<version>`` con ``fecha_vigencia``: el
  historial de reformas del precepto. La vigente es la última cuya fecha de
  vigencia no supera la fecha de consulta.
* Dentro de cada versión, los párrafos usan **las mismas clases** que el XML del
  diario (``titulo_num``, ``articulo``, ``parrafo``...), así que la máquina de
  estados del parser ordinario se reutiliza entera.
"""

from __future__ import annotations

import datetime as dt
import logging

from lxml import etree

from normarag.processing.parser import ParsedDocument, _paragraph_text, _TextoWalker

logger = logging.getLogger("normarag.processing.consolidated")

#: Clases de párrafo editoriales, no normativas: las notas al pie de la
#: consolidación ("Se modifica por...") y las firmas. Indexarlas contaminaría
#: los artículos con texto que no es Derecho vigente.
_SKIP_CLASSES = frozenset(
    {"nota_pie", "nota_pie_2", "firma_rey", "firma_ministro", "firma"}
)

#: Bloques que no aportan texto normativo.
_SKIP_BLOCK_TYPES = frozenset({"firma"})


def _parse_vigencia(raw: str | None) -> dt.date | None:
    """``"20180622"`` -> date(2018, 6, 22); ``None``/malformada -> ``None``."""
    if raw and len(raw) == 8 and raw.isdigit():
        try:
            return dt.date(int(raw[:4]), int(raw[4:6]), int(raw[6:8]))
        except ValueError:
            return None
    return None


def select_version(bloque: etree._Element, as_of: dt.date) -> etree._Element | None:
    """Elige la versión vigente de un bloque a una fecha dada.

    Las versiones vienen en orden cronológico. Se toma la **última** cuya
    ``fecha_vigencia`` no supera ``as_of``; si todas son futuras (una reforma
    publicada que aún no entró en vigor), se usa la primera, que es el texto
    aplicable hoy.
    """
    versiones = bloque.findall("version")
    if not versiones:
        return None
    aplicable = None
    for version in versiones:
        vigencia = _parse_vigencia(version.get("fecha_vigencia"))
        if vigencia is None or vigencia <= as_of:
            aplicable = version
    return aplicable if aplicable is not None else versiones[0]


def _iso(raw: str | None) -> str:
    if raw and len(raw) >= 8 and raw[:8].isdigit():
        return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
    return raw or ""


def parse_consolidated_document(
    xml_bytes: bytes, *, as_of: dt.date | None = None
) -> ParsedDocument:
    """Parsea el XML de legislación consolidada del BOE.

    Args:
        xml_bytes: respuesta completa del endpoint ``/id/{BOE-A-...}``.
        as_of: fecha a la que se quiere el texto vigente (por defecto, hoy).
            Explícita para que los tests sean deterministas y para poder
            reconstruir el estado de una norma a una fecha pasada.

    Raises:
        ValueError: si el XML no tiene la estructura esperada.
    """
    as_of = as_of or dt.date.today()
    root = etree.fromstring(xml_bytes)
    data = root.find(".//data")
    if data is None:
        raise ValueError("XML consolidado sin bloque <data>: estructura no reconocida")
    meta = data.find("metadatos")
    if meta is None:
        raise ValueError("XML consolidado sin <metadatos>")

    doc_id = (meta.findtext("identificador") or "").strip()
    if not doc_id:
        raise ValueError("XML consolidado sin <identificador>")

    walker = _TextoWalker()
    texto = data.find("texto")
    if texto is not None:
        for bloque in texto.findall("bloque"):
            if bloque.get("tipo") in _SKIP_BLOCK_TYPES:
                continue
            # Los bloques sin <version> (algunos preámbulos) cuelgan los <p>
            # directamente; los demás llevan el historial de reformas.
            contenedor = select_version(bloque, as_of)
            if contenedor is None:
                contenedor = bloque
            for p in contenedor.iter("p"):
                cls = p.get("class", "") or ""
                if cls in _SKIP_CLASSES:
                    continue
                walker.feed(cls, _paragraph_text(p))
    walker.finish()

    # fecha_actualizacion viene como "20260715T081107Z": la parte de fecha basta.
    actualizacion = (meta.findtext("fecha_actualizacion") or "").strip()

    return ParsedDocument(
        doc_id=doc_id,
        titulo=(meta.findtext("titulo") or "").strip(),
        rango=(meta.findtext("rango") or "").strip(),
        departamento=(meta.findtext("departamento") or "").strip(),
        fecha_publicacion=_iso(meta.findtext("fecha_publicacion")),
        url_oficial=f"https://www.boe.es/buscar/act.php?id={doc_id}",
        preamble="\n".join(walker.preamble_parts).strip(),
        articles=walker.articles,
        fecha_consolidacion=_iso(actualizacion[:8] if actualizacion else ""),
    )
