#!/usr/bin/env python3
"""Interfaz Gradio mínima de NormaRAG (grupo opcional ``ui``).

Llama a la API HTTP (no accede a Qdrant directamente): la UI es un cliente más.
Configuración por entorno:

* ``NORMARAG_API_URL``: URL base de la API (por defecto http://localhost:8010).
* ``GRADIO_SERVER_NAME`` / ``GRADIO_SERVER_PORT``: bind del servidor Gradio.

Arranque local: ``python ui/app.py`` (requiere ``pip install -e ".[ui]"``).
"""

from __future__ import annotations

import json
import os
from urllib.parse import quote

import httpx

API_URL = os.environ.get("NORMARAG_API_URL", "http://localhost:8010").rstrip("/")
TIMEOUT = httpx.Timeout(120.0, connect=10.0)


def _build_filters(
    fuente: str = "todas", doc_id: str = "", fecha_corte: str = ""
) -> dict[str, str]:
    filters: dict[str, str] = {}
    if fuente and fuente != "todas":
        filters["fuente"] = fuente
    if doc_id and doc_id.strip():
        filters["doc_id"] = doc_id.strip()
    if fecha_corte and fecha_corte.strip():
        filters["fecha_corte"] = fecha_corte.strip()
    return filters


def ask_api(
    question: str,
    fuente: str,
    top_k: int,
    doc_id: str = "",
    fecha_corte: str = "",
) -> tuple[str, str]:
    """Llama a POST /ask y formatea (respuesta, fuentes)."""
    if not question or len(question.strip()) < 3:
        return "Escribe una pregunta de al menos 3 caracteres.", ""
    payload: dict[str, object] = {"question": question.strip(), "top_k": int(top_k)}
    filters = _build_filters(fuente=fuente, doc_id=doc_id, fecha_corte=fecha_corte)
    if filters:
        payload["filters"] = filters
    try:
        response = httpx.post(f"{API_URL}/ask", json=payload, timeout=TIMEOUT)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return f"Error llamando a la API ({API_URL}): {exc}", ""
    body = response.json()

    citations = body.get("citations", [])
    chunks = body.get("chunks", [])
    sources_lines = ["### Citas"]
    if citations:
        for cit in citations:
            # "pág. N" en los documentos locales sin articulado; "art. N" en el resto.
            unidad = cit.get("articulo") or ""
            if unidad and not unidad.startswith("pág."):
                unidad = f"art. {unidad}"
            etiqueta = f"{cit['doc_id']}, {unidad}" if unidad else cit["doc_id"]
            # Un documento local no tiene URL oficial: la cita va sin enlace.
            url = cit.get("url_oficial")
            sources_lines.append(f"- [{etiqueta}]({url})" if url else f"- {etiqueta}")
    else:
        sources_lines.append("- (sin citas)")
    sources_lines.append("\n### Fragmentos recuperados")
    for chunk in chunks[:5]:
        title = chunk.get("titulo_norma") or chunk.get("doc_id", "")
        sources_lines.append(
            f"- **{chunk.get('articulo', '')}** — {title} (score {chunk.get('score', 0):.3f})"
        )
    return body.get("answer", ""), "\n".join(sources_lines)


def search_api(
    query: str,
    top_k: int,
    doc_id: str = "",
    fecha_corte: str = "",
) -> str:
    """Llama a POST /search y devuelve los chunks en JSON legible."""
    payload: dict[str, object] = {"query": query, "top_k": int(top_k)}
    filters = _build_filters(doc_id=doc_id, fecha_corte=fecha_corte)
    if filters:
        payload["filters"] = filters
    try:
        response = httpx.post(f"{API_URL}/search", json=payload, timeout=TIMEOUT)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return f"Error llamando a la API ({API_URL}): {exc}"
    return json.dumps(response.json(), ensure_ascii=False, indent=2)


def get_document_api(doc_id: str, limit: int = 100, offset: int = 0) -> str:
    """Llama a GET /documents/{doc_id} y devuelve metadatos y articulado en JSON."""
    clean_id = (doc_id or "").strip()
    # "." y ".." no son ids y quote() no los escapa (son caracteres no reservados):
    # httpx los resolvería como segmentos de ruta y ".." pediría la raíz de la API.
    if clean_id in {"", ".", ".."}:
        return "Indica un doc_id (por ejemplo, BOE-A-2015-10565)."
    try:
        # El id va escapado como un único segmento: tal cual, "../ready" o "x/../.."
        # (httpx resuelve los "..") hacían que la UI pidiera otra ruta de la API, y
        # "?" o "#" cambiaban la consulta. La API decodifica el segmento ("local:..." vale).
        response = httpx.get(
            f"{API_URL}/documents/{quote(clean_id, safe='')}",
            params={"limit": int(limit), "offset": int(offset)},
            timeout=TIMEOUT,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return f"Error llamando a la API ({API_URL}): {exc}"
    return json.dumps(response.json(), ensure_ascii=False, indent=2)


def build_demo():
    """Construye la app Gradio (import lazy: el core no depende de gradio)."""
    import gradio as gr

    with gr.Blocks(title="NormaRAG") as demo:
        gr.Markdown(
            "# NormaRAG — asistente normativo con citas verificables\n"
            f"API: `{API_URL}` · Respuestas con formato de cita "
            "`[BOE-A-AAAA-NNNNN, art. N]` o `No consta en las fuentes indexadas.`"
        )
        with gr.Tab("Preguntar"):
            question = gr.Textbox(
                label="Pregunta",
                placeholder="¿Cuál es el plazo máximo para resolver un procedimiento?",
            )
            with gr.Row():
                fuente = gr.Dropdown(
                    choices=["todas", "boe", "arxiv", "local"], value="todas", label="Fuente"
                )
                top_k = gr.Slider(1, 20, value=8, step=1, label="top_k")
            with gr.Row():
                ask_doc_id = gr.Textbox(
                    label="doc_id (opcional)", placeholder="BOE-A-2015-10565"
                )
                ask_fecha_corte = gr.Textbox(
                    label="Fecha de corte point-in-time (opcional, YYYY-MM-DD)",
                    placeholder="2020-12-31",
                )
            ask_button = gr.Button("Preguntar", variant="primary")
            answer = gr.Markdown(label="Respuesta")
            sources = gr.Markdown(label="Fuentes")
            ask_button.click(
                ask_api,
                inputs=[question, fuente, top_k, ask_doc_id, ask_fecha_corte],
                outputs=[answer, sources],
            )
        with gr.Tab("Buscar (chunks)"):
            query = gr.Textbox(label="Consulta", placeholder="silencio administrativo plazos")
            with gr.Row():
                search_top_k = gr.Slider(1, 20, value=8, step=1, label="top_k")
                search_doc_id = gr.Textbox(
                    label="doc_id (opcional)", placeholder="BOE-A-2015-10565"
                )
                search_fecha_corte = gr.Textbox(
                    label="Fecha de corte (opcional, YYYY-MM-DD)", placeholder="2020-12-31"
                )
            search_button = gr.Button("Buscar")
            results = gr.Code(label="Resultados", language="json")
            search_button.click(
                search_api,
                inputs=[query, search_top_k, search_doc_id, search_fecha_corte],
                outputs=[results],
            )
        with gr.Tab("Disposición (doc_id)"):
            lookup_doc_id = gr.Textbox(
                label="Identificador de documento (doc_id)", placeholder="BOE-A-2015-10565"
            )
            with gr.Row():
                lookup_limit = gr.Slider(1, 500, value=100, step=10, label="Límite de fragmentos")
                lookup_offset = gr.Number(value=0, precision=0, label="Offset")
            lookup_button = gr.Button("Consultar disposición", variant="primary")
            doc_json = gr.Code(label="Documento y articulado indexado", language="json")
            lookup_button.click(
                get_document_api,
                inputs=[lookup_doc_id, lookup_limit, lookup_offset],
                outputs=[doc_json],
            )
    return demo


def main() -> None:
    """Punto de entrada del servicio de UI."""
    demo = build_demo()
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
    )


if __name__ == "__main__":
    main()
