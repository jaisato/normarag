"""Tests de la multi-query expansion (sin LLM real)."""

from __future__ import annotations

from normarag.config import Settings
from normarag.retrieval.expansion_query import (
    build_expansion_messages,
    fuse_variant_rankings,
    generate_variants,
    parse_variants,
)


def _settings(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


def test_la_consulta_original_va_siempre_primera() -> None:
    """Es la formulación que eligió el usuario: no puede perder peso."""
    variantes = parse_variants(
        "plazo máximo para resolver\nsilencio administrativo", "¿cuánto tarda?", 3
    )
    assert variantes[0] == "¿cuánto tarda?"
    assert "plazo máximo para resolver" in variantes


def test_tolera_numeracion_y_vinetas() -> None:
    """El modelo numera aunque se le pida que no lo haga."""
    raw = "1. plazo para resolver\n- silencio administrativo\n* obligación de resolver"
    variantes = parse_variants(raw, "original", 5)
    assert variantes[1:] == [
        "plazo para resolver",
        "silencio administrativo",
        "obligación de resolver",
    ]


def test_descarta_lineas_vacias_y_duplicadas() -> None:
    raw = "\n\nplazo para resolver\n\nPLAZO PARA RESOLVER\n  \nx\n"
    variantes = parse_variants(raw, "original", 5)
    assert variantes == ["original", "plazo para resolver"]


def test_respeta_el_tope_de_variantes() -> None:
    raw = "\n".join(f"formulación número {i}" for i in range(20))
    variantes = parse_variants(raw, "original", 3)
    assert len(variantes) == 4  # la original + 3


def test_generate_variants_usa_el_llm_inyectado() -> None:
    llamadas: list[list[dict[str, str]]] = []

    def _fake(messages):
        llamadas.append(messages)
        return "plazo máximo para resolver\nobligación de resolver"

    variantes = generate_variants("¿cuánto tarda?", _settings(), complete=_fake)
    assert variantes[0] == "¿cuánto tarda?"
    assert len(variantes) == 3
    assert llamadas and llamadas[0][0]["role"] == "system"


def test_fallo_del_llm_degrada_a_la_consulta_original() -> None:
    """Una mejora de recuperación no puede impedir responder."""

    def _revienta(messages):
        raise RuntimeError("el LLM no responde")

    assert generate_variants("¿plazo?", _settings(), complete=_revienta) == ["¿plazo?"]


def test_desactivado_no_llama_al_llm() -> None:
    def _no_deberia(messages):
        raise AssertionError("no debería llamarse")

    settings = _settings(multi_query_variants=0)
    assert generate_variants("¿plazo?", settings, complete=_no_deberia) == ["¿plazo?"]


def test_fusion_premia_lo_que_aparece_en_varias_formulaciones() -> None:
    """Un documento que encuentran varias reformulaciones sube al principio."""
    fusionado = fuse_variant_rankings(
        [
            ["a", "b", "c"],
            ["b", "c", "d"],
            ["b", "x", "y"],
        ]
    )
    assert fusionado[0] == "b"


def test_modo_descomposicion_usa_su_prompt() -> None:
    """Reformular y descomponer comparten fontanería; solo cambia el prompt."""
    capturados: list[list[dict[str, str]]] = []

    def _spy(messages):
        capturados.append(messages)
        return "¿Qué plazo hay para resolver?\n¿Qué efectos tiene el silencio?"

    variantes = generate_variants(
        "¿Qué plazo hay y qué pasa si no resuelven?", _settings(), complete=_spy,
        mode="decompose",
    )
    assert "descompone" in capturados[0][0]["content"]
    assert len(variantes) == 3  # original + 2 sub-cuestiones


def test_prompt_prohibe_inventar_articulos() -> None:
    """Un artículo inventado en la reformulación lo persigue la rama léxica."""
    mensajes = build_expansion_messages("¿plazo?", 3)
    assert "NO inventes números de artículo" in mensajes[0]["content"]
    assert "3 formulaciones" in mensajes[1]["content"]
