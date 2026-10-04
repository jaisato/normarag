"""Lint de privacidad: ningún registro de ``src/`` lleva la traza original de una excepción.

``logger.exception(...)``, ``log.exception(...)`` y ``exc_info=True`` hacen que
el formateador imprima la traza con el mensaje de la excepción tal cual, y ese
mensaje no lo escribe normarag: el de un ``OSError`` lleva la ruta, el de
SQLAlchemy sus parámetros, el de Qdrant el filtro y el de un proveedor LLM puede
repetir el prompt. Lo que hay que usar es ``privacy.log_exception``, que deja
los tipos y los marcos y omite los mensajes ajenos.

Se analiza el código (``ast``), no el texto: un comentario o un docstring que
los nombre no cuenta, y sí ``exc_info=exc`` o ``logging.exception(...)``.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
#: Donde vive ``log_exception``: la alternativa saneada.
EXCLUIDOS = {"normarag/privacy.py"}
#: Excepciones justificadas: (fichero, función) -> por qué puede llevar la traza.
JUSTIFICADAS = {
    ("normarag/retrieval/rerank.py", "CrossEncoderReranker._load"): (
        "cargar el modelo no toca datos de usuario (su nombre es configuración) y el "
        "mensaje (sin red ni caché de Hugging Face, disco lleno, CUDA) es el diagnóstico"
    ),
}


def _lleva_la_traza_original(call: ast.Call) -> bool:
    """``x.exception(mensaje, ...)`` o cualquier llamada con ``exc_info`` verdadero.

    ``.exception()`` sin argumentos es el de un futuro o una tarea de asyncio
    (devuelve la excepción), no un registro.
    """
    if isinstance(call.func, ast.Attribute) and call.func.attr == "exception" and call.args:
        return True
    return any(
        keyword.arg == "exc_info"
        and not (isinstance(keyword.value, ast.Constant) and keyword.value.value in (False, None))
        for keyword in call.keywords
    )


class _Buscador(ast.NodeVisitor):
    def __init__(self) -> None:
        self.contexto: list[str] = []
        self.hallazgos: list[tuple[str, int]] = []

    def _anidar(self, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.contexto.append(node.name)
        self.generic_visit(node)
        self.contexto.pop()

    visit_ClassDef = _anidar
    visit_FunctionDef = _anidar
    visit_AsyncFunctionDef = _anidar

    def visit_Call(self, node: ast.Call) -> None:
        if _lleva_la_traza_original(node):
            self.hallazgos.append((".".join(self.contexto) or "<módulo>", node.lineno))
        self.generic_visit(node)


def _buscar(codigo: str) -> list[tuple[str, int]]:
    buscador = _Buscador()
    buscador.visit(ast.parse(codigo))
    return buscador.hallazgos


def test_el_lint_reconoce_las_formas_de_registrar_la_traza_original() -> None:
    codigo = (
        "def f(logger, log, fut, exc):\n"
        "    logger.exception('fallo')\n"
        "    log.exception('fallo %s', 1)\n"
        "    logging.exception('fallo')\n"
        "    logger.warning('fallo', exc_info=True)\n"
        "    logger.error('fallo', exc_info=exc)\n"
        "    fut.exception()\n"
        "    logger.warning('fallo', exc_info=False)\n"
        "    privacy.log_exception(logger, 'fallo', exc)\n"
    )
    assert [linea for _, linea in _buscar(codigo)] == [2, 3, 4, 5, 6]
    assert {funcion for funcion, _ in _buscar(codigo)} == {"f"}


def test_ningun_registro_de_src_lleva_la_traza_original() -> None:
    encontrados: list[str] = []
    usadas: set[tuple[str, str]] = set()
    for fichero in sorted(SRC.rglob("*.py")):
        relativo = fichero.relative_to(SRC).as_posix()
        if relativo in EXCLUIDOS:
            continue
        for funcion, linea in _buscar(fichero.read_text(encoding="utf-8")):
            if (relativo, funcion) in JUSTIFICADAS:
                usadas.add((relativo, funcion))
            else:
                encontrados.append(f"src/{relativo}:{linea} ({funcion})")
    assert not encontrados, (
        "registran el mensaje de una excepción tal cual; usa privacy.log_exception "
        f"(o justifícalo en JUSTIFICADAS): {encontrados}"
    )
    assert usadas == set(JUSTIFICADAS), "una excepción justificada que ya no existe"
