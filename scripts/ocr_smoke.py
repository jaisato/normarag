#!/usr/bin/env python3
"""Smoke del OCR en la imagen: grupo ``ocr``, tesseract, su idioma y el camino completo.

Pensado para la imagen construida con ``ocr`` en ``EXTRAS`` (la de GHCR no lo
lleva). Hace la misma comprobación que el worker al arrancar (grupo ``ocr``,
binario e idiomas de ``NORMARAG_OCR_LANGUAGES``) y reconoce con Tesseract de
verdad dos documentos generados al vuelo: una imagen PNG y un PDF escaneado de
una página (sin capa de texto). Comprueba además que un fichero que no es una
imagen se rechaza antes de llegar al motor. Sale con 0 si todo cuadra.

Uso::

    docker compose exec worker python scripts/ocr_smoke.py
    docker run --rm <imagen> python scripts/ocr_smoke.py
"""

from __future__ import annotations

import io
import sys
import unicodedata

from normarag.config import Settings
from normarag.ingestion.worker import check_ocr
from normarag.processing.ocr import (
    InvalidDocumentError,
    OcrUnavailableError,
    build_ocr_engine,
    extract_image_text,
    extract_pdf_text,
)

TEXTO = "ARTICULO 14 OBJETO"


def _contiene_el_texto(reconocido: str) -> bool:
    plano = unicodedata.normalize("NFKD", reconocido.upper()).encode("ascii", "ignore").decode()
    return "ARTICULO" in plano and "14" in plano


def main() -> int:
    """Devuelve 0 si el OCR funciona de extremo a extremo en este entorno."""
    from PIL import Image, ImageDraw, ImageFont

    settings = Settings().model_copy(update={"ocr_enabled": True, "require_extras": True})
    try:
        check_ocr(settings)
        engine = build_ocr_engine(settings)
    except OcrUnavailableError as exc:
        print(f"OCR no disponible: {exc}", file=sys.stderr)
        return 1
    assert engine is not None

    imagen = Image.new("L", (900, 220), color=255)
    ImageDraw.Draw(imagen).text((40, 70), TEXTO, font=ImageFont.load_default(size=56), fill=0)
    png, pdf = io.BytesIO(), io.BytesIO()
    imagen.save(png, format="PNG")
    imagen.save(pdf, format="PDF", resolution=100)  # solo la imagen: un "escaneo"

    resultados = {
        "imagen": extract_image_text(png.getvalue(), engine=engine).text,
        "pdf escaneado": extract_pdf_text(
            pdf.getvalue(), engine=engine, dpi=settings.ocr_dpi
        ).text,
    }
    ok = True
    for nombre, reconocido in resultados.items():
        bien = _contiene_el_texto(reconocido)
        ok &= bien
        print(f"{nombre}: {reconocido!r} -> {'OK' if bien else 'FALLO'}")

    try:
        extract_image_text(b"esto no es una imagen\n", engine=engine)
    except InvalidDocumentError:
        print("fichero que no es una imagen: rechazado antes del motor -> OK")
    else:
        print("fichero que no es una imagen: NO se rechazó -> FALLO")
        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
