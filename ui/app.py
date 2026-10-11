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

import httpx

API_URL = os.environ.get("NORMARAG_API_URL", "http://localhost:8010").rstrip("/")
TIMEOUT = httpx.Timeout(120.0, connect=10.0)


def ask_api(question: str, fuente: str, top_k: int) -> tuple[str, str]:
    """Llama a POST /ask y formatea (respuesta, fuentes)."""
    if not question or len(question.strip()) < 3:
        return "Escribe una pregunta de al menos 3 caracteres.", ""
    payload: dict[str, object] = {"question": question.strip(), "top_k": int(top_k)}
    if fuente and fuente != "todas":
        payload["filters"] = {"fuente": fuente}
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


def search_api(query: str, top_k: int) -> str:
    """Llama a POST /search y devuelve los chunks en JSON legible."""
    try:
        response = httpx.post(
            f"{API_URL}/search", json={"query": query, "top_k": int(top_k)}, timeout=TIMEOUT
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
                    choices=["todas", "boe", "arxiv"], value="todas", label="Fuente"
                )
                top_k = gr.Slider(1, 20, value=8, step=1, label="top_k")
            ask_button = gr.Button("Preguntar", variant="primary")
            answer = gr.Markdown(label="Respuesta")
            sources = gr.Markdown(label="Fuentes")
            ask_button.click(ask_api, inputs=[question, fuente, top_k], outputs=[answer, sources])
        with gr.Tab("Buscar (chunks)"):
            query = gr.Textbox(label="Consulta", placeholder="silencio administrativo plazos")
            search_top_k = gr.Slider(1, 20, value=8, step=1, label="top_k")
            search_button = gr.Button("Buscar")
            results = gr.Code(label="Resultados", language="json")
            search_button.click(search_api, inputs=[query, search_top_k], outputs=[results])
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
