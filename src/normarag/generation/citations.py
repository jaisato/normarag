"""Extracción y **verificación** de citas con el formato [BOE-A-AAAA-NNNNN, art. N].

El proyecto promete citación verificable, y eso son dos cosas distintas:

1. *Extraer* del texto generado las citas con el formato del contrato.
2. *Verificar* que cada una corresponde a un fragmento realmente recuperado.

Sin el paso 2, una alucinación del modelo (``[BOE-A-2015-99999, art. 300]``)
sale de la API con una URL de boe.es construida a partir del identificador
inventado, indistinguible de una cita real.

Los documentos de la ingesta local se citan igual, con su identificador:
``[local:convenio-colectivo-1a2b3c4d, art. 14]`` o, si no tienen articulado,
``[local:informe-9f8e7d6c, pág. 3]`` (cada página es su unidad citable). Sin
esto, ninguna respuesta sobre ellos llegaba a ``grounded``: el extractor solo
reconocía identificadores ``BOE-A-``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

#: Prefijo "artículo" en cualquiera de sus formas: la abreviatura ``art``/``arts``
#: (con punto o sin él) o la palabra completa ``artículo``/``artículos``.
#:
#: El ``\b`` tras la abreviatura es lo que arregla el bug: sin él, el patrón laxo
#: anterior (``arts?\.?``) consumía solo el "Art" de "Artículo 21" y dejaba
#: ``'ículo 21'`` como número de artículo. Con la frontera de palabra, "Artículo"
#: no puede casar por la rama de la abreviatura y cae en la rama completa.
#: El formato con "Artículo" no era hipotético: era el que el propio contexto
#: ponía delante del modelo en cada bloque.
_ARTICLE_PREFIX = r"(?:arts?\b\.?|art[íi]culos?\b)"

#: Prefijo de página ("pág.", "pag.", "página") de los documentos sin articulado.
_PAGE_PREFIX = r"(?:p[áa]gs?\b\.?|p[áa]ginas?\b)"
#: Identificadores citables: BOE (``BOE-A-2015-10565``) e ingesta local
#: (``local:<slug>-<8 hex>``, ver ``ingestion/local.py``).
_DOC_ID = r"BOE-A-\d{4}-\d+|local:[a-z0-9][a-z0-9-]*"

#: [BOE-A-2015-10565] o [BOE-A-2015-10565, art. 21] (también "arts." y bis/ter),
#: y lo mismo con un identificador local o con "pág. N" en lugar del artículo.
#: Grupos: 1, identificador; 2, artículo; 3, página.
CITATION_RE = re.compile(
    rf"\[({_DOC_ID})"
    rf"(?:\s*,\s*(?:{_ARTICLE_PREFIX}\s*([^\]]+?)|{_PAGE_PREFIX}\s*(\d+)))?"
    r"\s*\]",
    re.IGNORECASE,
)

#: Dónde empieza cada referencia de unos corchetes (ver ``_citation_matches``): un
#: identificador citable o cualquier otro con forma de diario oficial (``BOE-B-…``,
#: ``DOUE-L-…``). Los segundos no son citas, pero tampoco pueden quedarse dentro del
#: artículo de la cita anterior, que se da por verificada mirando solo su base.
_REFERENCE_START_RE = re.compile(rf"{_DOC_ID}|\b[A-Z]{{2,6}}-[A-Z]-\d{{4}}-\d+", re.IGNORECASE)
#: Unos corchetes que empiezan por un identificador citable, hasta el primer «]»
#: (lo mismo que abarca una cita de :data:`CITATION_RE`).
_BRACKET_RE = re.compile(rf"\[(?=(?:{_DOC_ID}))([^\]]*)\]", re.IGNORECASE)

#: Número/ordinal dentro de una etiqueta de artículo ("Artículo 14 bis" -> "14 bis").
_ARTICLE_NUMBER_RE = re.compile(rf"^\s*{_ARTICLE_PREFIX}\s*", re.IGNORECASE)
#: Etiqueta de página: "Página 3" (payload) o "pág. 3" (cita).
_PAGE_LABEL_RE = re.compile(rf"^\s*{_PAGE_PREFIX}\s*(\d+)\s*$", re.IGNORECASE)
#: Forma normalizada de una página, para comparar la cita con el payload.
_PAGE_KEY = "pagina"


def canonical_doc_id(doc_id: str) -> str:
    """Identificador en su forma canónica: BOE en mayúsculas, local en minúsculas.

    Los ids del BOE se escriben en mayúsculas y los locales en minúsculas (así
    los genera la ingesta); el modelo puede citar con otra caja.
    """
    doc_id = doc_id.strip()
    if doc_id.lower().startswith("local:"):
        return doc_id.lower()
    return doc_id.upper()


class _ChunkLike(Protocol):
    """Lo mínimo que necesita la verificación de un chunk recuperado."""

    payload: dict[str, Any]


@dataclass(slots=True, frozen=True)
class Citation:
    """Cita normalizada extraída de una respuesta generada."""

    doc_id: str
    articulo: str | None = None
    #: ``True`` solo si la cita corresponde a un fragmento realmente recuperado.
    #: Por defecto ``False``: una cita sin verificar no es una cita verificable.
    verificada: bool = False

    @property
    def url_oficial(self) -> str:
        """URL oficial del documento en boe.es (vacía para un documento local)."""
        if self.doc_id.startswith("local:"):
            return ""
        return f"https://www.boe.es/diario_boe/txt.php?id={self.doc_id}"


#: Ordinales latinos de artículos duplicados: "14 bis" es un artículo DISTINTO
#: de "14" y no puede colapsar a su base.
_LATIN_ORDINALS = frozenset(
    {"bis", "ter", "quater", "quinquies", "sexies", "septies", "octies", "nonies"}
)


def article_base(normalized: str) -> str:
    """Número de artículo base de una referencia normalizada.

    Los modelos citan con subapartado — ``"21.3"``, ``"47.1.a"``, ``"34, 1.a)"`` —
    que es práctica jurídica correcta (más precisa, no menos). El payload guarda
    el artículo entero ("Artículo 21"), así que la verificación compara **bases**:
    el subapartado vive dentro del artículo recuperado.

    ``"21 3"`` -> ``"21"``; ``"47 1 a"`` -> ``"47"``; ``"14 bis"`` -> ``"14 bis"``
    (bis/ter... son artículos distintos y se conservan); ``"pagina 3"`` ->
    ``"pagina 3"`` (cada página es una unidad distinta).
    """
    tokens = normalized.split()
    if not tokens:
        return ""
    if tokens[0] == _PAGE_KEY:
        return " ".join(tokens[:2])
    base = [tokens[0]]
    if len(tokens) > 1 and tokens[1] in _LATIN_ORDINALS:
        base.append(tokens[1])
    return " ".join(base)


def normalize_article(label: str | None) -> str:
    """Normaliza una referencia a artículo para poder comparar dos formatos.

    El payload guarda la etiqueta completa (``"Artículo 21"``) y la cita extrae
    solo el número (``"21"``); sin normalizar, ninguna comparación cuadra.

    ``"Artículo 21"``, ``"art. 21"`` y ``"21"`` dan todos ``"21"``; ``"Página 3"``
    y ``"pág. 3"``, ``"pagina 3"``.
    """
    if not label:
        return ""
    page = _PAGE_LABEL_RE.match(label)
    if page:
        return f"{_PAGE_KEY} {int(page.group(1))}"
    text = _ARTICLE_NUMBER_RE.sub("", label.strip(), count=1)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _strip_joiners(piece: str) -> str:
    """Quita del final lo que separa una cita de la siguiente: espacios, «;», «,» y «y»/«e».

    La conjunción solo cuenta justo antes de la cita siguiente («art. 21 y BOE-…»,
    «art. 21; y BOE-…»): en «art. 47.1 e; BOE-…» la «e» es el subapartado. Recorridos
    lineales desde el final y no una expresión regular: con una alternancia como
    ``(?:\\s*[;,]|\\s+[ye])*\\s*$``, una tirada larga de «; » o de espacios en la
    respuesta del modelo costaba tiempo cuadrático (32 s con 40 000 caracteres).
    """
    end = len(piece)
    while end and piece[end - 1].isspace():
        end -= 1
    if end >= 2 and piece[end - 1] in "yYeE" and piece[end - 2].isspace():
        end -= 2
    while end and (piece[end - 1].isspace() or piece[end - 1] in ";,"):
        end -= 1
    return piece[:end]


def _citation_matches(text: str) -> Iterator[re.Match[str]]:
    """Cada cita del texto como una ``Match`` de :data:`CITATION_RE`, una por cita.

    Unos corchetes pueden agrupar varias: ``[BOE-A-2015-10565, art. 21;
    BOE-A-2099-99999, art. 300]`` casaba con :data:`CITATION_RE` como **una**
    cita, con artículo ``"21; BOE-A-2099-99999, art. 300"``. La verificación solo
    miraba la base ``"21"`` y la marcaba como verificada, así que la segunda
    referencia, inventada o no, no se contrastaba nunca y salía en la API dentro
    de una cita "verificada". Y ``[BOE-A-2015-10565; BOE-A-2015-10566, art. 3]``
    no casaba en absoluto: se perdían las dos. El prompt pide citar todas las
    normas que apliquen (regla 5) y los modelos las agrupan así a menudo. El
    contenido se parte en cada identificador y cada trozo se lee como una cita
    independiente; unos corchetes con una sola cita dan lo mismo que antes. Un
    trozo que empieza por un identificador no citable (``DOUE-L-…``) no es una
    cita y se descarta, igual que si fuera solo en sus corchetes.
    """
    for bracket in _BRACKET_RE.finditer(text):
        inner = bracket.group(1)
        starts = [found.start() for found in _REFERENCE_START_RE.finditer(inner)]
        for begin, end in zip(starts, [*starts[1:], len(inner)], strict=True):
            # La última (o la única) no lleva separador detrás: se lee tal cual.
            piece = inner[begin:end] if end == len(inner) else _strip_joiners(inner[begin:end])
            single = CITATION_RE.fullmatch(f"[{piece}]")
            if single is not None:
                yield single


def extract_citations(text: str) -> list[Citation]:
    """Extrae las citas únicas de un texto, preservando el orden de aparición.

    Varias citas en unos mismos corchetes (``[A, art. 1; B, art. 2]``) cuentan
    como citas distintas (ver ``_citation_matches``). Las citas salen con
    ``verificada=False``: contrastarlas es trabajo de :func:`verify_citations`.
    """
    seen: set[tuple[str, str | None]] = set()
    citations: list[Citation] = []
    for match in _citation_matches(text):
        doc_id = canonical_doc_id(match.group(1))
        if match.group(3):
            articulo: str | None = f"pág. {int(match.group(3))}"
        else:
            articulo = match.group(2).strip() if match.group(2) else None
        key = (doc_id, articulo)
        if key in seen:
            continue
        seen.add(key)
        citations.append(Citation(doc_id=doc_id, articulo=articulo))
    return citations


def _evidence_index(chunks: Iterable[_ChunkLike]) -> dict[str, set[str]]:
    """Índice {doc_id -> artículos base normalizados} de lo realmente recuperado."""
    index: dict[str, set[str]] = {}
    for chunk in chunks:
        payload = chunk.payload or {}
        doc_id = canonical_doc_id(str(payload.get("doc_id", "")))
        if not doc_id:
            continue
        index.setdefault(doc_id, set()).add(
            article_base(normalize_article(str(payload.get("articulo", ""))))
        )
    return index


def verify_citations(
    citations: Sequence[Citation], chunks: Iterable[_ChunkLike]
) -> list[Citation]:
    """Marca cada cita según corresponda o no a un fragmento recuperado.

    Una cita se considera verificada si su ``doc_id`` está entre los recuperados
    y, cuando indica artículo, ese artículo también. Citar el documento sin
    artículo se acepta si el documento aparece: es una cita menos precisa, no
    una invención.
    """
    index = _evidence_index(chunks)
    verified: list[Citation] = []
    for citation in citations:
        articles = index.get(citation.doc_id)
        if articles is None:
            ok = False
        elif citation.articulo is None:
            ok = True
        else:
            # Se compara el artículo BASE: una cita "21.3" verifica contra el
            # "Artículo 21" recuperado (el subapartado vive dentro del artículo).
            # Medido en el gate: 12 de las 19 respuestas "sin cita verificada"
            # de la primera ejecución citaban con subapartado correcto.
            ok = article_base(normalize_article(citation.articulo)) in articles
        verified.append(replace(citation, verificada=ok))
    return verified


def extract_and_verify(text: str, chunks: Iterable[_ChunkLike]) -> list[Citation]:
    """Atajo de uso habitual: extraer del texto generado y verificar de una vez."""
    return verify_citations(extract_citations(text), chunks)
