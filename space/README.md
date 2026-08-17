---
title: NormaRAG Demo
emoji: "📜"
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: "4.44.1"
app_file: app.py
pinned: false
license: mit
short_description: RAG normativo BOE con citas verificables (demo)
---

# NormaRAG — demo pública

Demo ligera de [NormaRAG](https://github.com/jairosarabia/normarag): asistente
normativo español con búsqueda híbrida (Qdrant), reranking y **citas
verificables** artículo a artículo.

Esta variante standalone **no** ejecuta modelos en el Space: llama a una API de
NormaRAG externa (VPS) o, si se configura, a un clúster de **Qdrant Cloud** con
un subconjunto del corpus. Configuración vía *Variables and secrets* del Space:

| Variable | Descripción |
|---|---|
| `NORMARAG_API_URL` | URL pública de la API NormaRAG (modo recomendado) |
| `NORMARAG_READONLY_API_KEY` | Opcional: credencial **de solo lectura** si la API está protegida |

> ⚠️ No configures aquí `NORMARAG_ADMIN_API_KEY`. Esa clave autoriza
> `POST /admin/ingest`; un Space es un entorno público y la variable acabaría
> disponible para el proceso que sirve la demo.

Si no hay configuración, la demo arranca en modo degradado y lo explica en la
propia interfaz (no falla el build del Space).

Mantenido por [Jaisato](https://huggingface.co/Jaisato) · Licencia MIT.
