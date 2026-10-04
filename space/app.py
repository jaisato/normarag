#!/usr/bin/env python3
"""Demo standalone de NormaRAG para Hugging Face Spaces.

No carga modelos localmente: reenvía las preguntas a una API de NormaRAG
externa definida por la variable de entorno ``NORMARAG_API_URL`` (p. ej. la del
VPS). Sin configuración, muestra un aviso y ejemplos estáticos (el Space no
rompe el build).
"""

from __future__ import annotations

import os

import gradio as gr
import httpx

API_URL = os.environ.get("NORMARAG_API_URL", "").rstrip("/")
# OJO: esta clave viaja a un Space público. NUNCA pongas aquí
# NORMARAG_ADMIN_API_KEY: esa clave autoriza /admin/ingest. Si la API está
# protegida, usa una credencial de solo lectura distinta.
API_KEY = os.environ.get("NORMARAG_READONLY_API_KEY", "")

UNCONFIGURED_MESSAGE = (
    "**Demo sin backend configurado.** Define `NORMARAG_API_URL` en los "
    "settings del Space para conectar con una API de NormaRAG (VPS o local "
    "con túnel). Mientras tanto, este Space solo muestra la interfaz."
)


def ask(question: str, top_k: int) -> tuple[str, str]:
    """Reenvía la pregunta a la API externa y formatea respuesta + citas."""
    if not API_URL:
        return UNCONFIGURED_MESSAGE, ""
    if not question or len(question.strip()) < 3:
        return "Escribe una pregunta de al menos 3 caracteres.", ""
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    try:
        response = httpx.post(
            f"{API_URL}/ask",
            json={"question": question.strip(), "top_k": int(top_k)},
            headers=headers,
            timeout=httpx.Timeout(120.0, connect=10.0),
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return f"Error llamando a la API: {exc}", ""
    body = response.json()
    citations = body.get("citations", [])
    lines = ["### Citas"] + ([_citation_line(c) for c in citations] or ["- (sin citas)"])
    return body.get("answer", ""), "\n".join(lines)


def _citation_line(cita: dict) -> str:
    """Una cita en Markdown: "pág. N" en documentos locales, sin enlace si no hay URL."""
    unidad = cita.get("articulo") or ""
    if unidad and not unidad.startswith("pág."):
        unidad = f"art. {unidad}"
    etiqueta = f"{cita['doc_id']}, {unidad}" if unidad else cita["doc_id"]
    url = cita.get("url_oficial")
    return f"- [{etiqueta}]({url})" if url else f"- {etiqueta}"


with gr.Blocks(title="NormaRAG Demo") as demo:
    gr.Markdown(
        "# NormaRAG — asistente normativo (demo)\n"
        "Búsqueda híbrida sobre el BOE con **citas verificables** "
        "`[BOE-A-AAAA-NNNNN, art. N]`. Código: "
        "[github.com/jaisato/normarag](https://github.com/jaisato/normarag)"
    )
    if not API_URL:
        gr.Markdown(UNCONFIGURED_MESSAGE)
    question = gr.Textbox(
        label="Pregunta",
        placeholder="¿Qué efectos tiene el silencio administrativo?",
    )
    top_k = gr.Slider(1, 20, value=8, step=1, label="top_k")
    button = gr.Button("Preguntar", variant="primary")
    answer = gr.Markdown()
    sources = gr.Markdown()
    button.click(ask, inputs=[question, top_k], outputs=[answer, sources])
    gr.Examples(
        examples=[
            "¿Cuál es el plazo máximo para resolver un procedimiento administrativo?",
            "¿Qué efectos tiene el silencio administrativo?",
            "¿Cuántos días de vacaciones anuales corresponden como mínimo?",
        ],
        inputs=question,
    )

if __name__ == "__main__":
    demo.launch()
