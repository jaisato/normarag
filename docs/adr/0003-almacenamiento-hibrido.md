# ADR 0003 — Almacenamiento híbrido: MinIO + PostgreSQL + Qdrant

- **Estado**: aceptada; enmendada por el [ADR 0004](0004-rustfs-en-lugar-de-minio.md)
- **Fecha**: 2026-08-01

> **Enmienda (2026-11-03)**: MinIO ya no se puede descargar y el S3 del stack es
> RustFS ([ADR 0004](0004-rustfs-en-lugar-de-minio.md)). Donde este ADR dice
> MinIO, léase «almacén S3 compatible». La configuración usa ya nombres
> neutros (`NORMARAG_S3_*`, `NORMARAG_RAW_STORE_BACKEND=s3`), y los `minio` de
> abajo siguen valiendo como alias.

## Contexto

Un RAG de producción necesita algo más que una base vectorial: hay que poder
re-procesar sin re-descargar, auditar qué se ingirió y cuándo, y regenerar
embeddings al cambiar de modelo sin perder el corpus.

## Decisión

Separar responsabilidades en tres almacenes:

| Almacén | Qué guarda | Por qué |
|---|---|---|
| **MinIO (S3)** | Documento crudo (XML BOE original) | Re-parseo y re-indexado sin red; auditoría del origen; barato y versionable |
| **PostgreSQL** | Registro de ingesta (`documents`: id, hash, estado, fechas) | Idempotencia (relanzar no duplica), trazabilidad de errores, consultas operativas |
| **Qdrant** | Vectores (dense+sparse) + payload mínimo para filtrar y citar | Lo único que necesita la consulta en caliente |

El payload de Qdrant lleva solo lo necesario (`fuente`, `tipo_norma`, `rango`,
`fecha_publicacion`, `url_oficial`, `parent_id`, `texto`): Qdrant no es la
fuente de verdad, es un índice reconstruible.

## Alternativas consideradas

- **Todo en Qdrant** (payload gigante con el documento entero): acopla ciclo de
  vida del índice al del corpus y encarece los snapshots.
- **Todo en Postgres** (bytea + pgvector): simplifica el número de servicios a
  costa de perder la búsqueda híbrida nativa (ver ADR 0001).

## Consecuencias

- Reindexar con otro modelo de embeddings = recorrer MinIO/Postgres y repoblar
  Qdrant; no hay dependencia de las fuentes externas.
- En local, el almacén de crudos es el sistema de ficheros (`data/raw`); el
  backend MinIO de `ingestion/storage.py` se activa con
  `NORMARAG_RAW_STORE_BACKEND=minio` y vive en el grupo opcional `s3`, para no
  añadir boto3 a las deps core mínimas.
- Snapshots de Qdrant hacia MinIO: TODO(jairo) (programados, con restore
  documentado).
