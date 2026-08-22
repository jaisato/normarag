"""Tests del criterio de fundamentación compartido entre la API y la evaluación."""

from __future__ import annotations

from normarag.config import Settings
from normarag.generation.grounding import answer_is_abstention, is_grounded
from normarag.generation.prompts import NO_EVIDENCE_ANSWER
from normarag.retrieval.hybrid import RetrievedChunk


def _chunk(score: float) -> RetrievedChunk:
    return RetrievedChunk(id="p1", score=score, payload={"texto": "..."})


def _settings(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


def test_sin_chunks_no_hay_evidencia() -> None:
    assert is_grounded([], _settings(), reranked=True) is False


def test_umbral_deshabilitado_basta_con_tener_chunks() -> None:
    settings = _settings(min_score_threshold=0.0, min_score_threshold_rrf=0.0)
    assert is_grounded([_chunk(0.01)], settings, reranked=True) is True
    assert is_grounded([_chunk(0.01)], settings, reranked=False) is True


def test_el_umbral_calibrado_es_el_valor_por_defecto() -> None:
    """Fija la calibración de la fase A sobre el golden set.

    Negativas: 0,003-0,157 (más una adversarial en 0,56 que atrapa el modelo).
    Positivas: 0,35-1,0. Con 0,25, cuatro de cinco negativas se filtran sin
    llamar al LLM y ninguna positiva se pierde (banda segura: 0,20-0,30).
    """
    settings = _settings()
    assert settings.min_score_threshold == 0.25
    # Un score típico de negativa se filtra; uno típico de positiva pasa.
    assert is_grounded([_chunk(0.157)], settings, reranked=True) is False
    assert is_grounded([_chunk(0.35)], settings, reranked=True) is True
    # La rama RRF conserva su propio umbral (otra escala): sigue en 0.
    assert settings.min_score_threshold_rrf == 0.0
    assert is_grounded([_chunk(0.02)], settings, reranked=False) is True


def test_el_umbral_aplicado_depende_de_si_hubo_reranker() -> None:
    """Las dos ramas producen scores en escalas que difieren en un orden de magnitud.

    Aplicar el umbral del cross-encoder a un score de RRF (~0,016-0,033) haría
    que toda consulta respondiera "no consta".
    """
    settings = _settings(min_score_threshold=0.25, min_score_threshold_rrf=0.01)
    rrf = _chunk(0.02)  # típico de RRF: por debajo de 0.25 pero por encima de 0.01
    assert is_grounded([rrf], settings, reranked=False) is True
    assert is_grounded([rrf], settings, reranked=True) is False


def test_umbral_del_reranker() -> None:
    settings = _settings(min_score_threshold=0.5)
    assert is_grounded([_chunk(0.9)], settings, reranked=True) is True
    assert is_grounded([_chunk(0.4)], settings, reranked=True) is False


def test_reconoce_la_abstencion_canonica() -> None:
    assert answer_is_abstention(NO_EVIDENCE_ANSWER) is True
    assert answer_is_abstention(f"  {NO_EVIDENCE_ANSWER}  ") is True
    assert answer_is_abstention("El plazo es de tres meses.") is False
    assert answer_is_abstention("") is False


def test_la_api_usa_este_mismo_criterio() -> None:
    """Fija la propiedad que evita que la evaluación mida un sistema distinto.

    Si alguien vuelve a definir el criterio dentro de la API, el gate de
    generación dejaría de medir lo que se despliega y las dos versiones
    divergirían en silencio.
    """
    import normarag.api.app as app_module

    assert app_module.is_grounded is is_grounded
    assert app_module.answer_is_abstention is answer_is_abstention
