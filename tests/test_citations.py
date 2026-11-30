"""Tests de extracción, normalización y verificación de citas."""

from __future__ import annotations

from typing import Any

import pytest

from normarag.generation.citations import (
    Citation,
    article_base,
    canonical_doc_id,
    extract_and_verify,
    extract_citations,
    normalize_article,
    verify_citations,
)
from normarag.retrieval.hybrid import RetrievedChunk


def _chunk(doc_id: str, articulo: str) -> RetrievedChunk:
    payload: dict[str, Any] = {"doc_id": doc_id, "articulo": articulo, "texto": "..."}
    return RetrievedChunk(id="p1", score=0.9, payload=payload)


def test_extrae_el_formato_del_contrato() -> None:
    citations = extract_citations("El plazo es de tres meses [BOE-A-2015-10565, art. 21].")
    assert len(citations) == 1
    assert citations[0].doc_id == "BOE-A-2015-10565"
    assert citations[0].articulo == "21"
    # Una cita recién extraída aún no está verificada.
    assert citations[0].verificada is False


@pytest.mark.parametrize(
    ("texto", "esperado"),
    [
        ("[BOE-A-2015-10565, art. 21]", "21"),
        ("[BOE-A-2015-10565, arts. 21 y 22]", "21 y 22"),
        ("[BOE-A-2015-10565, artículo 21]", "21"),
        ("[BOE-A-2015-10565, Artículo 21]", "21"),
        ("[BOE-A-2015-10565, art 21]", "21"),
    ],
)
def test_variantes_del_separador_no_corrompen_el_articulo(texto: str, esperado: str) -> None:
    """Regresión del patrón laxo ``arts?\\.?``.

    Con el patrón anterior, "[BOE-A-2015-10565, Artículo 21]" consumía solo el
    "Art" y devolvía ``'ículo 21'`` como número de artículo. Y el formato con
    "Artículo" era precisamente el que el contexto ponía delante del modelo en
    cada bloque, así que la corrupción no era un caso de laboratorio.
    """
    citations = extract_citations(texto)
    assert len(citations) == 1
    assert citations[0].articulo == esperado


def test_cita_sin_articulo() -> None:
    citations = extract_citations("Lo regula la Ley [BOE-A-2015-10565].")
    assert citations[0].articulo is None


def test_dedup_preserva_el_orden() -> None:
    texto = (
        "[BOE-A-2015-10566, art. 17] y [BOE-A-2015-10565, art. 21] "
        "y otra vez [BOE-A-2015-10566, art. 17]."
    )
    assert [c.doc_id for c in extract_citations(texto)] == [
        "BOE-A-2015-10566",
        "BOE-A-2015-10565",
    ]


@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [
        ("Artículo 21", "21"),
        ("art. 21", "21"),
        ("21", "21"),
        ("Artículo 14 bis", "14 bis"),
        ("artículos 21", "21"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_article(entrada: str | None, esperado: str) -> None:
    """El payload guarda 'Artículo 21' y la cita extrae '21': hay que igualarlos."""
    assert normalize_article(entrada) == esperado


def test_verifica_cita_que_corresponde_a_evidencia() -> None:
    chunks = [_chunk("BOE-A-2015-10565", "Artículo 21")]
    citations = extract_and_verify("Tres meses [BOE-A-2015-10565, art. 21].", chunks)
    assert citations[0].verificada is True


def test_no_verifica_documento_inventado() -> None:
    chunks = [_chunk("BOE-A-2015-10565", "Artículo 21")]
    citations = extract_and_verify("Un año [BOE-A-2015-99999, art. 300].", chunks)
    assert citations[0].verificada is False


def test_cita_con_subapartado_verifica_contra_el_articulo_base() -> None:
    """Regresión medida en el gate de generación.

    El modelo cita con subapartado — "21.3", "47.1.a" — que es práctica jurídica
    correcta. 12 de las 19 respuestas "sin cita verificada" de la primera
    ejecución del gate tenían el documento y el artículo base correctos: el
    fallo era del verificador, que exigía igualdad exacta.
    """
    chunks = [_chunk("BOE-A-2015-10565", "Artículo 21")]
    for cita in ("21.3", "21.2 y 21.3", "21, párrafo 2.a"):
        out = extract_and_verify(f"Dice [BOE-A-2015-10565, art. {cita}].", chunks)
        assert out[0].verificada is True, cita


def test_bis_no_colapsa_a_su_articulo_base() -> None:
    """"14 bis" es un artículo DISTINTO de "14": citar uno no verifica el otro."""
    solo_14 = [_chunk("BOE-A-2015-10565", "Artículo 14")]
    out = extract_and_verify("Dice [BOE-A-2015-10565, art. 14 bis].", solo_14)
    assert out[0].verificada is False
    solo_bis = [_chunk("BOE-A-2015-10565", "Artículo 14 bis")]
    out = extract_and_verify("Dice [BOE-A-2015-10565, art. 14 bis.2].", solo_bis)
    assert out[0].verificada is True
    out = extract_and_verify("Dice [BOE-A-2015-10565, art. 14].", solo_bis)
    assert out[0].verificada is False


@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [("21 3", "21"), ("47 1 a", "47"), ("14 bis", "14 bis"), ("14 bis 2", "14 bis"),
     ("68 parrafo 1 a", "68"), ("", "")],
)
def test_article_base(entrada: str, esperado: str) -> None:
    assert article_base(entrada) == esperado


def test_no_verifica_articulo_inventado_del_documento_correcto() -> None:
    """El documento se recuperó, pero no ese artículo."""
    chunks = [_chunk("BOE-A-2015-10565", "Artículo 21")]
    citations = extract_and_verify("Dice [BOE-A-2015-10565, art. 300].", chunks)
    assert citations[0].verificada is False


def test_cita_del_documento_sin_articulo_se_acepta() -> None:
    """Citar la norma sin precisar artículo es menos preciso, no una invención."""
    chunks = [_chunk("BOE-A-2015-10565", "Artículo 21")]
    citations = extract_and_verify("Lo regula [BOE-A-2015-10565].", chunks)
    assert citations[0].verificada is True


def test_verificacion_sin_chunks_no_verifica_nada() -> None:
    citations = extract_citations("Dice [BOE-A-2015-10565, art. 21].")
    assert all(not c.verificada for c in verify_citations(citations, []))


def test_url_oficial_derivada_del_doc_id() -> None:
    citations = extract_citations("[BOE-A-2015-10565, art. 21]")
    assert citations[0].url_oficial.endswith("id=BOE-A-2015-10565")


# --- documentos de la ingesta local ----------------------------------------------


def test_extrae_citas_de_documentos_locales() -> None:
    texto = (
        "Vigencia de dos años [LOCAL:Convenio-2024-1a2b3c4d, art. 3] y prórroga "
        "[local:informe-9f8e7d6c, pág. 3]; también [local:informe-9f8e7d6c, página 4]."
    )
    assert [(c.doc_id, c.articulo) for c in extract_citations(texto)] == [
        ("local:convenio-2024-1a2b3c4d", "3"),
        ("local:informe-9f8e7d6c", "pág. 3"),
        ("local:informe-9f8e7d6c", "pág. 4"),
    ]


def test_las_citas_locales_se_verifican_por_articulo_y_por_pagina() -> None:
    chunks = [
        _chunk("local:convenio-2024-1a2b3c4d", "Artículo 3"),
        _chunk("local:informe-9f8e7d6c", "Página 3"),
    ]
    citas = extract_citations(
        "[local:convenio-2024-1a2b3c4d, art. 3] [local:informe-9f8e7d6c, pág. 3] "
        "[local:informe-9f8e7d6c, pág. 30] [local:otro-00000000, art. 3]"
    )
    assert [c.verificada for c in verify_citations(citas, chunks)] == [True, True, False, False]


def test_una_cita_local_no_tiene_url_del_boe() -> None:
    assert Citation(doc_id="local:informe-9f8e7d6c").url_oficial == ""
    assert canonical_doc_id(" local:Informe-9F8E7D6C ") == "local:informe-9f8e7d6c"
    assert canonical_doc_id("boe-a-2015-10565") == "BOE-A-2015-10565"


@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [("Página 3", "pagina 3"), ("pág. 3", "pagina 3"), ("pag 12", "pagina 12")],
)
def test_normaliza_las_paginas_sin_colapsarlas(entrada: str, esperado: str) -> None:
    assert normalize_article(entrada) == esperado
    assert article_base(esperado) == esperado, "la página 3 no es la página 30"


@pytest.mark.parametrize("separador", ["; ", ", ", " y ", " e "])
def test_citas_agrupadas_en_unos_corchetes_se_verifican_por_separado(separador: str) -> None:
    """Regresión: la segunda cita de unos mismos corchetes no se contrastaba.

    ``[BOE-A-2015-10565, art. 21; BOE-A-2099-99999, art. 300]`` salía como una
    sola cita verificada con artículo ``"21; BOE-A-2099-99999, art. 300"``: la
    referencia inventada quedaba dentro de una cita "verificada".
    """
    texto = f"Procede [BOE-A-2015-10565, art. 21{separador}BOE-A-2099-99999, art. 300]."
    citations = extract_and_verify(texto, [_chunk("BOE-A-2015-10565", "Artículo 21")])
    assert [(c.doc_id, c.articulo, c.verificada) for c in citations] == [
        ("BOE-A-2015-10565", "21", True),
        ("BOE-A-2099-99999", "300", False),
    ]


def test_citas_agrupadas_sin_articulo_en_la_primera() -> None:
    # Antes no casaba en absoluto: se perdían las dos citas.
    citations = extract_citations(
        "Según [BOE-A-2015-10565; local:convenio-1a2b3c4d, pág. 3; BOE-A-2015-10566, art. 14 bis]."
    )
    assert [(c.doc_id, c.articulo) for c in citations] == [
        ("BOE-A-2015-10565", None),
        ("local:convenio-1a2b3c4d", "pág. 3"),
        ("BOE-A-2015-10566", "14 bis"),
    ]


def test_varios_articulos_del_mismo_documento_siguen_siendo_una_cita() -> None:
    # Sin un segundo identificador no se parte nada: lo mismo que antes.
    (cita,) = extract_citations("[BOE-A-2015-10565, arts. 21 y 22] y [nota] y [1].")
    assert (cita.doc_id, cita.articulo) == ("BOE-A-2015-10565", "21 y 22")


def test_separadores_largos_entre_citas_agrupadas_cuestan_tiempo_lineal() -> None:
    """Una alternancia ``(?:\\s*[;,]|\\s+[ye])*\\s*$`` tardaba 32 s con 40 000 caracteres.

    La respuesta del modelo puede traer cualquier cosa (inyección de prompt desde
    un documento ingerido): partir unos corchetes no puede ser cuadrático.
    """
    import time

    texto = "[BOE-A-2015-10565, art. 21" + " ;" * 20_000 + " BOE-A-2015-10566]"
    inicio = time.perf_counter()
    citations = extract_citations(texto)
    assert time.perf_counter() - inicio < 1.0
    assert [(c.doc_id, c.articulo) for c in citations] == [
        ("BOE-A-2015-10565", "21"),
        ("BOE-A-2015-10566", None),
    ]


@pytest.mark.parametrize(
    ("texto", "esperado"),
    [
        # Una sola cita: exactamente lo mismo que antes de partir los corchetes.
        ("[BOE-A-2015-10565, art. 47.1 e]", [("BOE-A-2015-10565", "47.1 e")]),
        ("[BOE-A-2015-10565, art. 5, letra e]", [("BOE-A-2015-10565", "5, letra e")]),
        # Agrupadas: «e» seguida de «;» es el subapartado, no la conjunción.
        (
            "[BOE-A-2015-10565, art. 47.1 e; BOE-A-2015-10566, art. 3]",
            [("BOE-A-2015-10565", "47.1 e"), ("BOE-A-2015-10566", "3")],
        ),
        (
            "[BOE-A-2015-10565, art. 21; y BOE-A-2015-10566, art. 3]",
            [("BOE-A-2015-10565", "21"), ("BOE-A-2015-10566", "3")],
        ),
    ],
)
def test_quitar_separadores_no_se_come_el_subapartado(
    texto: str, esperado: list[tuple[str, str]]
) -> None:
    """Regresión: «y»/«e» se quitaba del final de cualquier cita, también de la única
    o de la última de unos corchetes, y «art. 47.1 e» se quedaba en «47.1»."""
    assert [(c.doc_id, c.articulo) for c in extract_citations(texto)] == esperado


@pytest.mark.parametrize("ajena", ["DOUE-L-2099-99999", "BOE-B-2099-1234"])
@pytest.mark.parametrize("separador", ["; ", ", ", " y "])
def test_un_identificador_no_citable_no_viaja_dentro_de_una_cita_verificada(
    ajena: str, separador: str
) -> None:
    """Regresión: el mismo fallo de las citas agrupadas con un identificador que no es
    citable (DOUE-L-…, BOE-B-…): ``[real, art. 21; DOUE-L-2099-99999, art. 300]`` salía
    como una cita verificada de artículo ``"21; DOUE-L-2099-99999, art. 300"``."""
    texto = f"Procede [BOE-A-2015-10565, art. 21{separador}{ajena}, art. 300]."
    citations = extract_and_verify(texto, [_chunk("BOE-A-2015-10565", "Artículo 21")])
    assert [(c.doc_id, c.articulo, c.verificada) for c in citations] == [
        ("BOE-A-2015-10565", "21", True)
    ]
