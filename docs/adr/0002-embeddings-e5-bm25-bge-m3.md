# ADR 0002 — Doble backend de embeddings: e5+BM25 (CPU) y BGE-M3 (GPU)

- **Estado**: aceptada
- **Fecha**: 2026-08-01

## Contexto

Con 8 GB de VRAM la GPU debe quedar libre para el LLM en fase de consulta. La
ingesta nocturna, en cambio, puede dedicar la GPU a embeddings por lotes. Además
el proyecto debe funcionar en un VPS sin GPU.

## Decisión

Definir una interfaz `Embedder` con dos backends intercambiables por
configuración (`NORMARAG_EMBEDDING_BACKEND`):

1. **FastEmbed (CPU/ONNX)** — `intfloat/multilingual-e5-large` (denso 1024d,
   multilingüe, excelente en español) + `Qdrant/bm25` (sparse). Backend por
   defecto: consulta con latencias de decenas de ms en CPU y compatible con el
   VPS y el contenedor de la API.
2. **BGE-M3 (FlagEmbedding, GPU)** — denso 1024d + `lexical_weights` como
   vector disperso aprendido, del mismo modelo. Ideal para la ingesta por lotes
   y para las ablations (¿sparse aprendido > BM25 en este corpus?).

Ambos producen exactamente el mismo esquema de colección (dense 1024 + sparse),
por lo que cambiar de backend no exige migrar Qdrant, solo re-embedir.

## Alternativas consideradas

- **Solo BGE-M3**: mejor calidad potencial, pero arrastra torch a la imagen de
  la API y penaliza el arranque en CPU.
- **SPLADE** como sparse: bueno, pero BM25 es más interpretable, no requiere
  modelo adicional y con el modificador IDF de Qdrant rinde muy bien en textos
  legales llenos de términos exactos.

## Consecuencias

- Los imports pesados son perezosos: el core arranca solo con deps mínimas.
- La comparación e5+BM25 vs BGE-M3 es una fila natural de la tabla de ablations
  y el fine-tuning de embeddings (training/) puede publicar un e5 ajustado sin
  cambiar el esquema.
