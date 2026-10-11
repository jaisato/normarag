"""``make secrets`` sobre un ``.env`` que ya existe (en un directorio temporal).

Solo la rama de un ``.env`` existente: la otra genera uno nuevo y consulta los
volúmenes de Docker, que la suite no toca.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(
    shutil.which("make") is None or shutil.which("openssl") is None,
    reason="requiere make y openssl",
)


def _secrets(directorio: Path) -> str:
    assert (directorio / ".env").is_file(), "nunca sin .env: la otra rama consulta Docker"
    resultado = subprocess.run(
        ["make", "-s", "-f", str(RAIZ / "Makefile"), "secrets"],
        cwd=directorio,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return resultado.stdout + resultado.stderr


def _clave(directorio: Path) -> list[str]:
    texto = (directorio / ".env").read_text(encoding="utf-8")
    return re.findall(r"^NORMARAG_TELEMETRY_HASH_KEY=(.*)$", texto, re.M)


def test_rellena_la_clave_vacia_de_un_env_copiado_del_ejemplo(tmp_path: Path) -> None:
    """``cp .env.example .env && make secrets`` dejaba la clave vacía: la línea
    existía, así que no se añadía."""
    shutil.copy(RAIZ / ".env.example", tmp_path / ".env")
    assert _clave(tmp_path) == [""]

    salida = _secrets(tmp_path)

    [clave] = _clave(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{64}", clave)
    assert "Rellenada NORMARAG_TELEMETRY_HASH_KEY" in salida
    assert clave not in salida, "la clave no se imprime"
    # Una segunda pasada no la cambia.
    _secrets(tmp_path)
    assert _clave(tmp_path) == [clave]


@pytest.mark.parametrize("vacia", ['""', "''", "   "])
def test_una_clave_entre_comillas_vacias_tambien_se_rellena(tmp_path: Path, vacia: str) -> None:
    (tmp_path / ".env").write_text(f"OTRA=1\nNORMARAG_TELEMETRY_HASH_KEY={vacia}\n")
    _secrets(tmp_path)
    [clave] = _clave(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{64}", clave)
    assert (tmp_path / ".env").read_text().startswith("OTRA=1\n")


def test_sin_la_linea_la_anade(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("OTRA=1\n")
    assert "Anadida NORMARAG_TELEMETRY_HASH_KEY" in _secrets(tmp_path)
    [clave] = _clave(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{64}", clave)


def test_avisa_si_la_clave_es_corta_y_no_la_cambia(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("NORMARAG_TELEMETRY_HASH_KEY=corta\n")
    salida = _secrets(tmp_path)
    assert "AVISO: NORMARAG_TELEMETRY_HASH_KEY tiene 5 caracteres" in salida
    assert _clave(tmp_path) == ["corta"], "no se cambia: invalidaría huellas y caché"
