"""Tests del preparado de datos para el fine-tuning del reranker.

Solo la parte pura (minado y split): entrenar exige GPU y sentence-transformers,
que no están en la instalación de desarrollo.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from train_embeddings import CorpusChunk  # noqa: E402
from train_reranker import build_labeled_pairs, split_by_parent  # noqa: E402


def _chunks(n_articulos: int = 10, por_articulo: int = 2) -> list[CorpusChunk]:
    return [
        CorpusChunk(
            parent_id=f"BOE-A-2015-10565#art-{a}",
            texto=f"Texto del artículo {a}, fragmento {c}.",
            articulo=f"Artículo {a}",
            titulo_norma="Ley 39/2015",
        )
        for a in range(n_articulos)
        for c in range(por_articulo)
    ]


def test_cada_triplete_da_un_positivo_y_un_negativo() -> None:
    """Un cross-encoder necesita pares etiquetados, no tripletes."""
    pares = build_labeled_pairs(
        [{"query": "¿plazo?", "positive": "Tres meses.", "negative": "Otra cosa."}]
    )
    assert pares == [
        {"query": "¿plazo?", "passage": "Tres meses.", "label": 1.0},
        {"query": "¿plazo?", "passage": "Otra cosa.", "label": 0.0},
    ]


def test_triplete_sin_negativo_solo_aporta_el_positivo() -> None:
    """Un corpus de un solo artículo no puede producir hard negatives."""
    pares = build_labeled_pairs([{"query": "q", "positive": "p", "negative": ""}])
    assert len(pares) == 1
    assert pares[0]["label"] == 1.0


def test_el_split_va_por_articulo_no_por_fragmento() -> None:
    """Dos trozos del mismo artículo comparten casi todo el texto.

    Repartirlos entre train y validación filtraría información y daría una
    métrica de validación optimista y falsa.
    """
    chunks = _chunks(n_articulos=10, por_articulo=3)
    train, val = split_by_parent(chunks, val_fraction=0.2, seed=42)
    assert train and val
    assert not (train & val), "ningún artículo puede estar en ambas particiones"
    assert train | val == {c.parent_id for c in chunks}


def test_split_determinista() -> None:
    chunks = _chunks()
    assert split_by_parent(chunks, 0.2, seed=7) == split_by_parent(chunks, 0.2, seed=7)


def test_split_con_un_solo_articulo_no_deja_train_vacio() -> None:
    """Con un corpus mínimo, entrenar importa más que validar."""
    train, val = split_by_parent(_chunks(n_articulos=1), val_fraction=0.5, seed=1)
    assert len(train) == 1
    assert val == set()


@pytest.mark.parametrize("fraccion", [0.1, 0.3, 0.5])
def test_la_fraccion_de_validacion_se_respeta(fraccion: float) -> None:
    chunks = _chunks(n_articulos=20)
    train, val = split_by_parent(chunks, fraccion, seed=3)
    assert len(val) == pytest.approx(20 * fraccion, abs=1)
    assert len(train) + len(val) == 20
