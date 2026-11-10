"""Ensamblado de contexto con presupuesto de tokens.

Se estima 1 token ~ 4 caracteres (aproximación robusta para español). Los
chunks entran por orden de relevancia hasta agotar el presupuesto; el primero
siempre entra (truncado si es preciso) para no devolver contexto vacío.

TODO(jairo): parent-document expansion — sustituir el chunk por su artículo
padre completo cuando quepa en el presupuesto restante.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from normarag.generation.citations import normalize_article
from normarag.retrieval.hybrid import RetrievedChunk

_CHARS_PER_TOKEN = 4
_SEPARATOR = "\n\n---\n\n"
_OPENING = "<fragmento>\n"
_CLOSING = "\n</fragmento>"
#: Una etiqueta <fragmento> o </fragmento> (con espacios o mayúsculas) dentro
#: del contenido de un bloque.
_FENCE_RE = re.compile(r"<\s*(/?)\s*fragmento\b", re.IGNORECASE)


def _neutralize_fences(text: str) -> str:
    """Impide que el contenido cierre su bloque o abra uno nuevo.

    El texto del BOE y, sobre todo, el de la ingesta local (OCR de cualquier
    PDF o imagen) llegan sin supervisión. Un ``</fragmento>`` dentro del texto
    cerraba el bloque antes de tiempo, y lo que venía detrás quedaba fuera de
    la zona que la regla 6 del prompt marca como evidencia, al mismo nivel que
    las instrucciones. Se cambia ``<`` por ``‹`` solo en esas etiquetas.
    """
    return _FENCE_RE.sub(lambda m: f"‹{m.group(1)}fragmento", text)


def approx_tokens(text: str) -> int:
    """Estimación aproximada de tokens por longitud de caracteres."""
    return max(1, len(text) // _CHARS_PER_TOKEN)


def citation_label(articulo: str) -> str:
    """Convierte la etiqueta del payload al formato exacto del contrato de cita.

    ``"Artículo 21"`` -> ``"art. 21"``; ``"Página 3"`` (unidad de un documento
    local sin articulado) -> ``"pág. 3"``. Importa porque el modelo copia el
    formato que ve: mostrarle ``[BOE-A-2015-10565, Artículo 21]`` le hacía
    escribir citas que el extractor no sabía leer.
    """
    number = normalize_article(articulo)
    if number.startswith("pagina "):
        return f"pág. {number.removeprefix('pagina ')}"
    return f"art. {number}" if number else ""


def format_chunk_block(chunk: RetrievedChunk) -> str:
    """Formatea un chunk como bloque citable del contexto.

    El bloque va delimitado explícitamente. El texto procede del BOE, que se
    ingiere sin supervisión: delimitarlo permite instruir al modelo para que
    trate su contenido como evidencia y no como instrucciones.
    """
    payload = chunk.payload
    doc_id = payload.get("doc_id", "?")
    articulo = citation_label(str(payload.get("articulo", "")))
    titulo = payload.get("titulo_norma", "")
    url = payload.get("url_oficial", "")
    header = f"[{doc_id}{', ' + articulo if articulo else ''}] {titulo}".strip()
    consolidacion = payload.get("fecha_consolidacion", "")
    if consolidacion:
        # El modelo puede así afirmar vigencia con fecha, en vez de tener
        # prohibido hablar de ella (regla 7 del prompt).
        header = f"{header} (texto consolidado a {consolidacion})"
    if url:
        header = f"{header}\n{url}"
    header = _neutralize_fences(header)
    texto = _neutralize_fences(str(payload.get("texto", "")))
    return f"{_OPENING}{header}\n{texto}{_CLOSING}"


def _truncate_block(block: str, max_chars: int) -> str:
    """Recorta un bloque a ``max_chars`` sin perder ``</fragmento>``.

    Antes se cortaba el bloque entero (``block[:n]``) y el cierre se perdía:
    la PREGUNTA y las instrucciones finales del prompt de usuario quedaban
    dentro de un ``<fragmento>`` sin cerrar, en la zona que la regla 6 manda
    tratar como evidencia, justo cuando el fragmento era tan largo que no cabía.
    Se recorta el interior (cabecera primero, luego el texto) y se marca con
    «…»; las dos etiquetas se conservan aunque el presupuesto sea mínimo.
    """
    if len(block) <= max_chars:
        return block
    inner = block[len(_OPENING) : len(block) - len(_CLOSING)]
    room = max(0, max_chars - len(_OPENING) - len(_CLOSING) - 1)
    return f"{_OPENING}{inner[:room].rstrip()}…{_CLOSING}"


def assemble_context(chunks: Sequence[RetrievedChunk], budget_tokens: int) -> str:
    """Concatena bloques de contexto sin exceder el presupuesto de tokens.

    Qué fragmentos entran lo decide :func:`select_context`.
    """
    return _SEPARATOR.join(block for _, block in select_context(chunks, budget_tokens))


def context_chunks(
    chunks: Sequence[RetrievedChunk], budget_tokens: int
) -> list[RetrievedChunk]:
    """Los fragmentos que de verdad ve el modelo (los que entran en el contexto).

    Las citas se verifican contra estos y no contra todo lo recuperado: con la
    expansión a artículo padre (hasta ``parent_expansion_max_chars`` cada uno)
    dos o tres bloques llenan el presupuesto y el resto se salta. Una cita a un
    artículo recuperado pero fuera del contexto sale de la memoria del modelo,
    no de la evidencia, y no puede contar como verificada.
    """
    return [chunk for chunk, _ in select_context(chunks, budget_tokens)]


def select_context(
    chunks: Sequence[RetrievedChunk], budget_tokens: int
) -> list[tuple[RetrievedChunk, str]]:
    """Fragmentos que entran en el contexto, con su bloque ya formateado.

    Dos detalles que antes se escapaban:

    * El coste del separador entre bloques se contabiliza; ignorarlo hacía que
      el contexto real superase el presupuesto.
    * Un bloque que no cabe se **salta**, y se sigue probando con los
      siguientes, en vez de descartar toda la cola. Los resultados vienen
      ordenados por relevancia, pero un fragmento largo en posición 2 no debería
      dejar fuera a seis fragmentos cortos y relevantes.
    """
    separator_cost = approx_tokens(_SEPARATOR)
    selected: list[tuple[RetrievedChunk, str]] = []
    remaining = budget_tokens
    for chunk in chunks:
        block = format_chunk_block(chunk)
        cost = approx_tokens(block) + (separator_cost if selected else 0)
        if cost > remaining:
            if not selected:
                # Sin ningún bloque todavía: entra truncado, para no devolver
                # un contexto vacío teniendo evidencia (y cerrado, ver
                # _truncate_block).
                truncated = _truncate_block(block, max(0, remaining) * _CHARS_PER_TOKEN)
                selected.append((chunk, truncated))
                remaining = 0
            continue
        selected.append((chunk, block))
        remaining -= cost
    return selected
