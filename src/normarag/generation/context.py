"""Ensamblado de contexto con presupuesto de tokens.

Se estima 1 token ~ 4 caracteres (aproximación robusta para español). Los
chunks entran por orden de relevancia hasta agotar el presupuesto; el primero
siempre entra (truncado si es preciso) para no devolver contexto vacío.

TODO(jairo): parent-document expansion — sustituir el chunk por su artículo
padre completo cuando quepa en el presupuesto restante.
"""

from __future__ import annotations

from collections.abc import Sequence

from normarag.generation.citations import normalize_article
from normarag.retrieval.hybrid import RetrievedChunk

_CHARS_PER_TOKEN = 4
_SEPARATOR = "\n\n---\n\n"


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
    return f"<fragmento>\n{header}\n{payload.get('texto', '')}\n</fragmento>"


def assemble_context(chunks: Sequence[RetrievedChunk], budget_tokens: int) -> str:
    """Concatena bloques de contexto sin exceder el presupuesto de tokens.

    Dos detalles que antes se escapaban:

    * El coste del separador entre bloques se contabiliza; ignorarlo hacía que
      el contexto real superase el presupuesto.
    * Un bloque que no cabe se **salta**, y se sigue probando con los
      siguientes, en vez de descartar toda la cola. Los resultados vienen
      ordenados por relevancia, pero un fragmento largo en posición 2 no debería
      dejar fuera a seis fragmentos cortos y relevantes.
    """
    separator_cost = approx_tokens(_SEPARATOR)
    blocks: list[str] = []
    remaining = budget_tokens
    for chunk in chunks:
        block = format_chunk_block(chunk)
        cost = approx_tokens(block) + (separator_cost if blocks else 0)
        if cost > remaining:
            if not blocks:
                # Sin ningún bloque todavía: entra truncado, para no devolver
                # un contexto vacío teniendo evidencia.
                blocks.append(block[: max(0, remaining) * _CHARS_PER_TOKEN])
                remaining = 0
            continue
        blocks.append(block)
        remaining -= cost
    return _SEPARATOR.join(blocks)
