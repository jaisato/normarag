"""Tests de la parent-document expansion (sin Qdrant real)."""

from __future__ import annotations

from typing import Any

import pytest

from normarag.config import Settings
from normarag.indexing.orden import clave_de_orden
from normarag.retrieval.expansion import _merge_siblings, expand_to_parents
from normarag.retrieval.hybrid import RetrievedChunk

PADRE = "BOE-A-2015-10565#art-21"


def _payload(orden: Any, texto: str, parent_id: str = PADRE) -> dict[str, Any]:
    return {
        "parent_id": parent_id,
        "doc_id": parent_id.split("#")[0],
        "articulo": "Artículo 21",
        "rubrica": "Obligación de resolver",
        "url_oficial": "https://www.boe.es/...",
        "orden": orden,
        "texto": texto,
    }


class FakeClient:
    """Cliente Qdrant mínimo: devuelve los hermanos que se le configuren.

    Cada hermano es un payload (el id del punto sale de su posición) o una
    tupla ``(id, payload)``, para los tests que necesitan el id.
    """

    def __init__(
        self,
        payloads: list[dict[str, Any] | tuple[str, dict[str, Any]]],
        falla: bool = False,
        cortado: bool = False,
    ) -> None:
        self._hermanos = [
            h if isinstance(h, tuple) else (f"hermano-{i}", h) for i, h in enumerate(payloads)
        ]
        self._falla = falla
        #: Simula un scroll que llegó al límite: Qdrant devuelve el offset de la
        #: siguiente página en vez de None.
        self._cortado = cortado
        self.llamadas = 0

    def scroll(self, **kwargs):
        self.llamadas += 1
        if self._falla:
            raise RuntimeError("Qdrant no responde")
        puntos = [type("P", (), {"id": pid, "payload": p})() for pid, p in self._hermanos]
        return puntos, ("siguiente-pagina" if self._cortado else None)


def _settings(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


def test_recompone_el_articulo_en_orden() -> None:
    """Se recupera el apartado 2 pero se entrega el artículo entero, en orden."""
    recuperado = RetrievedChunk(id="p1", score=0.9, payload=_payload(1, "Apartado 2."))
    cliente = FakeClient(
        [_payload(2, "Apartado 3."), _payload(0, "Apartado 1."), _payload(1, "Apartado 2.")]
    )
    salida = expand_to_parents([recuperado], cliente, _settings())
    assert len(salida) == 1
    assert salida[0].payload["texto"] == "Apartado 1.\nApartado 2.\nApartado 3."
    assert salida[0].payload["expandido"] is True
    assert salida[0].payload["n_fragmentos"] == 3


def test_conserva_los_metadatos_de_cita() -> None:
    """Expandir no puede romper la cita: doc_id y artículo deben sobrevivir."""
    recuperado = RetrievedChunk(id="p1", score=0.9, payload=_payload(0, "Apartado 1."))
    cliente = FakeClient([_payload(0, "Apartado 1."), _payload(1, "Apartado 2.")])
    salida = expand_to_parents([recuperado], cliente, _settings())
    assert salida[0].payload["doc_id"] == "BOE-A-2015-10565"
    assert salida[0].payload["articulo"] == "Artículo 21"
    assert salida[0].payload["url_oficial"] == "https://www.boe.es/..."
    assert salida[0].score == 0.9


def test_colapsa_fragmentos_del_mismo_articulo() -> None:
    """Tres trozos del mismo artículo en el top-k deben dar UN bloque.

    Si no se colapsan, el contexto gasta presupuesto repitiendo la cabecera del
    mismo artículo tres veces en vez de traer más evidencia.
    """
    chunks = [
        RetrievedChunk(id=f"p{i}", score=0.9 - i / 10, payload=_payload(i, f"Apartado {i + 1}."))
        for i in range(3)
    ]
    cliente = FakeClient([_payload(i, f"Apartado {i + 1}.") for i in range(3)])
    salida = expand_to_parents(chunks, cliente, _settings())
    assert len(salida) == 1
    assert cliente.llamadas == 1, "una sola consulta para todos los padres"


def test_preserva_el_orden_del_ranking() -> None:
    otro = "BOE-A-2015-10565#art-24"
    chunks = [
        RetrievedChunk(id="a", score=0.9, payload=_payload(0, "De art 24.", otro)),
        RetrievedChunk(id="b", score=0.5, payload=_payload(0, "De art 21.")),
    ]
    cliente = FakeClient([_payload(0, "De art 24.", otro), _payload(0, "De art 21.")])
    salida = expand_to_parents(chunks, cliente, _settings())
    assert [c.payload["parent_id"] for c in salida] == [otro, PADRE]


def test_articulo_demasiado_largo_no_se_expande() -> None:
    """Un artículo enorme comería el presupuesto entero del contexto."""
    recuperado = RetrievedChunk(id="p1", score=0.9, payload=_payload(0, "corto"))
    cliente = FakeClient([_payload(0, "x" * 5000), _payload(1, "y" * 5000)])
    salida = expand_to_parents([recuperado], cliente, _settings(parent_expansion_max_chars=1000))
    assert salida[0].payload["texto"] == "corto"
    assert "expandido" not in salida[0].payload


def test_articulo_de_un_solo_fragmento_se_deja_igual() -> None:
    recuperado = RetrievedChunk(id="p1", score=0.9, payload=_payload(0, "Texto único."))
    cliente = FakeClient([_payload(0, "Texto único.")])
    salida = expand_to_parents([recuperado], cliente, _settings())
    assert salida[0].payload["texto"] == "Texto único."
    assert "expandido" not in salida[0].payload


def test_fallo_de_qdrant_degrada_a_los_fragmentos() -> None:
    """La expansión es una mejora, nunca un motivo para no responder."""
    recuperado = RetrievedChunk(id="p1", score=0.9, payload=_payload(1, "Apartado 2."))
    salida = expand_to_parents([recuperado], FakeClient([], falla=True), _settings())
    assert salida == [recuperado]


def test_sin_chunks_no_consulta() -> None:
    cliente = FakeClient([])
    assert expand_to_parents([], cliente, _settings()) == []
    assert cliente.llamadas == 0


def test_chunk_sin_parent_id_se_conserva() -> None:
    """Residuos de versiones antiguas del payload no deben desaparecer."""
    huerfano = RetrievedChunk(id="p1", score=0.9, payload={"texto": "suelto"})
    salida = expand_to_parents([huerfano], FakeClient([]), _settings())
    assert salida == [huerfano]


def test_fragmentos_repetidos_no_se_duplican() -> None:
    """Un índice con residuos podría traer el mismo párrafo dos veces."""
    recuperado = RetrievedChunk(id="p1", score=0.9, payload=_payload(0, "Uno."))
    cliente = FakeClient([_payload(0, "Uno."), _payload(1, "Uno."), _payload(2, "Dos.")])
    salida = expand_to_parents([recuperado], cliente, _settings())
    assert salida[0].payload["texto"] == "Uno.\nDos."


def test_scroll_cortado_en_el_limite_no_recompone_articulos_incompletos() -> None:
    """Con el scroll cortado, los hermanos de un artículo pueden estar a medias.

    El scroll recorre por id de punto, no por artículo: el corte deja cualquier
    subconjunto. Antes se recomponía con lo que hubiera, y el fragmento
    recuperado podía quedar sustituido por otros apartados sin él.
    """
    recuperado = RetrievedChunk(id="p1", score=0.9, payload=_payload(1, "Apartado 2."))
    cliente = FakeClient([_payload(0, "Apartado 1."), _payload(2, "Apartado 3.")], cortado=True)
    salida = expand_to_parents([recuperado], cliente, _settings())
    assert salida == [recuperado]


def test_no_sustituye_el_fragmento_si_no_esta_entre_sus_hermanos() -> None:
    """Índice a medio reindexar: los hermanos traídos no incluyen la evidencia."""
    recuperado = RetrievedChunk(id="p1", score=0.9, payload=_payload(1, "Texto recuperado."))
    cliente = FakeClient([_payload(0, "Apartado 1."), _payload(1, "Otra versión.")])
    salida = expand_to_parents([recuperado], cliente, _settings())
    assert salida[0].payload["texto"] == "Texto recuperado."
    assert "expandido" not in salida[0].payload


# --- El orden de los hermanos es el de la paginación del documento ---------------


def test_un_hermano_sin_orden_va_al_final() -> None:
    """Un fragmento sin ``orden`` va detrás de los numerados, como en la paginación.

    Antes se ordenaba con ``int(p.get("orden", 0))``: el que no tenía ``orden``
    se colaba el primero, delante del apartado 1.
    """
    recuperado = RetrievedChunk(id="p1", score=0.9, payload=_payload(0, "Apartado 1."))
    sin_orden = {k: v for k, v in _payload(0, "Sin orden.").items() if k != "orden"}
    cliente = FakeClient([sin_orden, _payload(1, "Apartado 2."), _payload(0, "Apartado 1.")])
    salida = expand_to_parents([recuperado], cliente, _settings())
    assert salida[0].payload["texto"] == "Apartado 1.\nApartado 2.\nSin orden."
    assert salida[0].payload["n_fragmentos"] == 3


@pytest.mark.parametrize("anomalo", ["texto", None, True, "", [1]], ids=repr)
def test_un_orden_no_numerico_no_revienta_y_va_al_final(anomalo: Any) -> None:
    """Un ``orden`` corrupto en el índice no puede convertir ``/ask`` en un 500.

    ``int("texto")`` levantaba un ``ValueError`` fuera del ``try`` que protege
    la consulta a Qdrant; ahora ese fragmento va al final, con los que no tienen
    ``orden``, y el artículo se recompone igual.
    """
    recuperado = RetrievedChunk(id="p1", score=0.9, payload=_payload(1, "Apartado 2."))
    cliente = FakeClient(
        [_payload(anomalo, "Corrupto."), _payload(1, "Apartado 2."), _payload(0, "Apartado 1.")]
    )
    salida = expand_to_parents([recuperado], cliente, _settings())
    assert salida[0].payload["texto"] == "Apartado 1.\nApartado 2.\nCorrupto."
    assert salida[0].payload["expandido"] is True


def test_el_articulo_se_recompone_en_el_orden_de_la_paginacion() -> None:
    """Mismos payloads, misma clave: el orden de ``/ask`` es el de ``GET /documents``.

    Empates de ``orden`` (restos de otro troceado), negativos, decimales, textos
    numéricos, booleanos, nulos y ausentes, en el orden que les da la clave de
    la paginación (``orden``, ``parent_id``, id), con el id como último
    desempate.
    """
    ordenes: list[Any] = [3, 3, 0, 10, -2, None, "texto", True, "7", 2.5, 3]
    hermanos = [(f"id-{i:02d}", _payload(orden, f"t{i}")) for i, orden in enumerate(ordenes)]
    hermanos.append(("id-00-bis", _payload(3, "t-bis")))  # empate de orden y parent_id
    sin_orden = {k: v for k, v in _payload(0, "t-sin").items() if k != "orden"}
    hermanos.append(("id-sin", sin_orden))
    esperado = sorted(hermanos, key=lambda h: clave_de_orden(h[1], h[0]))

    assert _merge_siblings(hermanos) == "\n".join(h[1]["texto"] for h in esperado)
    # Por el camino completo, con el fragmento recuperado en medio.
    recuperado = RetrievedChunk(id="id-02", score=0.9, payload=_payload(0, "t2"))
    salida = expand_to_parents([recuperado], FakeClient(hermanos), _settings())
    assert salida[0].payload["texto"] == "\n".join(h[1]["texto"] for h in esperado)
    assert salida[0].payload["texto"].startswith("t4\nt2\n"), "-2 y 0 primero"
    assert salida[0].payload["texto"].endswith("\nt-sin"), "sin orden, el último por id"
