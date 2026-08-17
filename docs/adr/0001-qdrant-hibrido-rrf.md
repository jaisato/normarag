# ADR 0001 — Qdrant con named vectors y fusión RRF en servidor

- **Estado**: aceptada
- **Fecha**: 2026-08-01

## Contexto

El corpus normativo mezcla lenguaje natural ("plazo para recurrir") con
identificadores exactos ("Real Decreto 8/2026", "art. 24.1"). La búsqueda densa
pura falla en exactitud léxica; BM25 puro falla en semántica. Necesitamos ambas
señales, con filtros por metadatos (fuente, rango, fechas) y operable en una
máquina con 8 GB de VRAM y en un VPS sin GPU.

## Decisión

Usar **Qdrant** con **named vectors** por punto (`dense` 1024d cosine +
`sparse`) y resolver la búsqueda híbrida con la **Query API**: `prefetch` de
ambas ramas (k=50 con filtros de payload aplicados en cada rama) y **fusión
RRF en el servidor** (`FusionQuery(RRF)`).

## Alternativas consideradas

- **pgvector**: sin vectores dispersos nativos ni fusión en servidor; la parte
  léxica exigiría FTS de Postgres y fusión manual en aplicación.
- **Elasticsearch/OpenSearch**: híbrido posible, pero mayor huella operativa y
  peor ergonomía para payload+vectores combinados en este tamaño de proyecto.
- **Fusión DBSF**: distribución de scores más informativa, pero menos robusta
  entre backends de embeddings distintos; RRF no depende de la escala de los
  scores. Queda como ablation futura.

## Consecuencias

- Un único servicio cubre vectores, filtros y fusión (menos código de fusión
  propio; la implementación de referencia en `retrieval/fusion.py` queda para
  tests y evaluación offline).
- La cuantización escalar int8 activable reduce ~4x la RAM de vectores densos.
- Cambiar la fusión (RRF -> DBSF) es un cambio de una línea, medible en la
  tabla de ablations.
