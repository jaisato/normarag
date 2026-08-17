"""Multi-query expansion: varias formulaciones de la misma pregunta.

Una consulta jurídica en lenguaje llano ("¿cuánto tarda la Administración en
contestar?") y el texto de la norma ("plazo máximo para resolver y notificar")
no comparten vocabulario. Reformular la consulta y fusionar los rankings ataca
justo ese desajuste, y es la palanca con mejor relación coste/beneficio sobre
hit@k cuando el vocabulario del usuario no es el del corpus.

Decisiones de diseño:

* **Fusión con RRF**, reutilizando :func:`~normarag.retrieval.fusion.rrf_fuse`.
  Hasta ahora esa función solo se usaba en tests: aquí tiene uso en producción.
  RRF es la elección correcta porque no depende de la escala de los scores, que
  entre reformulaciones distintas no son comparables.
* **Degradación elegante**: si el LLM no responde o tarda, se busca con la
  consulta original. Una mejora de recuperación no puede convertirse en un motivo
  para no responder.
* **Coste acotado**: una sola llamada al LLM que devuelve todas las
  reformulaciones de golpe, con su propio tope de tokens y temperatura baja.
* **HyDE descartado** frente a esto: generar un documento hipotético ayuda cuando
  la consulta es corta y el corpus verboso, pero en un corpus jurídico el
  documento inventado tiende a introducir números de artículo falsos que la rama
  léxica persigue con entusiasmo. Multi-query mantiene la consulta anclada a lo
  que el usuario preguntó.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

from normarag.config import Settings

logger = logging.getLogger("normarag.retrieval.expansion_query")

EXPANSION_SYSTEM_PROMPT = """\
Eres un experto en normativa española que reformula consultas para un buscador
jurídico. Dada una pregunta, escribe formulaciones alternativas que un texto
legal usaría para expresar lo mismo.

Reglas:
1. Devuelve una formulación por línea, sin numerar ni añadir comentarios.
2. Usa la terminología del lenguaje normativo ("plazo máximo para resolver",
   "silencio administrativo", "extinción de la relación laboral").
3. NO inventes números de artículo ni identificadores de norma: si no los sabes,
   no los pongas.
4. Mantén el mismo sentido: son reformulaciones, no preguntas nuevas.
"""


def build_expansion_messages(query: str, n: int) -> list[dict[str, str]]:
    """Mensajes para pedir al LLM ``n`` reformulaciones de la consulta."""
    return [
        {"role": "system", "content": EXPANSION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Escribe {n} formulaciones alternativas de esta consulta:\n{query}",
        },
    ]


def parse_variants(raw: str, original: str, max_variants: int) -> list[str]:
    """Extrae las reformulaciones de la respuesta del LLM.

    La consulta original siempre va la primera: es la formulación que el usuario
    eligió y no debe perder peso frente a las generadas.
    """
    variantes = [original]
    vistas = {original.strip().lower()}
    for linea in raw.splitlines():
        # Tolera que el modelo numere o use viñetas pese a la instrucción.
        limpia = linea.strip().lstrip("-*•0123456789.) ").strip()
        if len(limpia) < 5:
            continue
        clave = limpia.lower()
        if clave in vistas:
            continue
        vistas.add(clave)
        variantes.append(limpia)
        if len(variantes) > max_variants:
            break
    return variantes[: max_variants + 1]


def generate_variants(
    query: str, settings: Settings, complete: Callable[[list[dict[str, str]]], str] | None = None
) -> list[str]:
    """Genera reformulaciones de la consulta. Devuelve al menos la original.

    Args:
        complete: función de completado (inyectable en tests). Por defecto usa
            :class:`~normarag.generation.llm.LLMClient`.
    """
    n = settings.multi_query_variants
    if n <= 0:
        return [query]

    if complete is None:
        from normarag.generation.llm import LLMClient

        cliente = LLMClient(settings)
        complete = cliente.complete

    try:
        raw = complete(build_expansion_messages(query, n))
    except Exception:
        # El LLM puede estar caído o lento: buscar con la consulta original es
        # peor recuperación, pero sigue siendo una respuesta.
        logger.warning(
            "No se pudieron generar reformulaciones; se busca con la consulta original",
            exc_info=True,
        )
        return [query]

    variantes = parse_variants(raw or "", query, n)
    logger.debug("Multi-query: %d formulaciones", len(variantes))
    return variantes


def fuse_variant_rankings(rankings: Sequence[Sequence[str]], k: int = 60) -> list[str]:
    """Fusiona por RRF los rankings de cada reformulación.

    Se fusiona por **rango**, no por score: los scores de dos consultas distintas
    no son comparables entre sí, y RRF es precisamente la fusión que no depende
    de su escala.
    """
    from normarag.retrieval.fusion import rrf_fuse

    return [item_id for item_id, _ in rrf_fuse(rankings, k=k)]
