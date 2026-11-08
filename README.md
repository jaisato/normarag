# NormaRAG

> **Asistente normativo español/UE con citación verificable.** Ingiere el BOE
> desde su API pública de datos abiertos, indexa cada artículo en Qdrant con
> búsqueda **híbrida** (densa + dispersa, fusión RRF en servidor) y **reranking
> cross-encoder**, responde con citas `[BOE-A-AAAA-NNNNN, art. N]` y se evalúa
> con métricas de recuperación con umbrales (quality gate) y RAGAS, ambos bajo
> demanda.

[![ci](https://github.com/jaisato/normarag/actions/workflows/ci.yml/badge.svg)](https://github.com/jaisato/normarag/actions/workflows/ci.yml)
[![licencia: MIT](https://img.shields.io/badge/licencia-MIT-green.svg)](LICENSE)
[![python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)

---

## ¿Qué es?

NormaRAG implementa el patrón RAG de producción completo sobre datos reales que
cambian a diario: sumario diario del BOE → parsing estructural del XML oficial
(títulos/capítulos/artículos) → chunking por artículo con **enriquecimiento
contextual** → indexado híbrido en Qdrant → recuperación con fusión RRF +
reranker → generación con contrato estricto de citas (o `"No consta en las
fuentes indexadas."` si no hay evidencia).

```mermaid
flowchart LR
  subgraph Ingesta
    CLI[CLI / POST /admin/ingest] --> Q1[(Redis / RQ)]
    Q1 --> W[Worker: parsing lxml<br/>chunking por artículo<br/>cabecera contextual - dedup sha256]
    CLI -.síncrono.-> W
    LOCAL[PDF e imágenes locales<br/>capa de texto + OCR opcional] --> W
  end
  subgraph Almacenamiento híbrido
    W --> RAW[(Crudos<br/>data/raw - S3*)]
    W --> PG[(PostgreSQL<br/>registro idempotente)]
    W --> EMB[Embedder<br/>e5+BM25 CPU o BGE-M3 GPU] --> QD[(Qdrant<br/>dense 1024 + sparse<br/>payload indexado)]
  end
  subgraph Consulta
    U[Usuario / Gradio] --> API[FastAPI<br/>/search /ask /ask/stream SSE]
    API --> RET[Prefetch dense+sparse k=50<br/>fusión RRF + filtros payload]
    RET --> QD
    RET --> RR[Reranker bge-reranker-v2-m3<br/>top-50 a top-8 - fallback elegante]
    RR --> GEN[LiteLLM<br/>Ollama qwen3:8b por defecto<br/>citas obligatorias]
    GEN --> API
  end
  EVAL[evals/golden.jsonl<br/>hit@k - MRR - nDCG@10] -.->|gate manual: eval.yml| RET
  RAGAS[RAGAS opcional<br/>juez configurable] -.->|eval.yml con RAGAS| API
```

\* En local los crudos van a `data/raw`; en Docker/producción, a un bucket de
cualquier S3 compatible (en el stack, el servicio `rustfs`) con
`NORMARAG_RAW_STORE_BACKEND=s3` (grupo opcional `s3`; `minio`, el nombre de
antes, sigue valiendo; ver [ADR 0003](docs/adr/0003-almacenamiento-hibrido.md) y
[ADR 0004](docs/adr/0004-rustfs-en-lugar-de-minio.md)). En el stack, el backend y
el bucket (`NORMARAG_S3_BUCKET`) salen del `.env`: sin ellos, `local` y
`normarag-raw`.

## Arquitectura y decisiones

Decisiones registradas como ADRs cortos en [`docs/adr/`](docs/adr):

| ADR | Decisión |
|---|---|
| [0001](docs/adr/0001-qdrant-hibrido-rrf.md) | Qdrant con *named vectors* (dense 1024 cosine + sparse IDF) y **fusión RRF en el servidor** vía Query API |
| [0002](docs/adr/0002-embeddings-e5-bm25-bge-m3.md) | Doble backend de embeddings intercambiable: **e5-large + BM25 (FastEmbed, CPU)** por defecto y **BGE-M3 (FlagEmbedding, GPU)** para ingesta por lotes |
| [0003](docs/adr/0003-almacenamiento-hibrido.md) | **Almacenamiento híbrido**: crudos en S3/disco, estado en PostgreSQL, vectores+payload mínimo en Qdrant |
| [0004](docs/adr/0004-rustfs-en-lugar-de-minio.md) | **RustFS en lugar de MinIO** como S3 del stack (la imagen de MinIO ya no se puede descargar), con nombres de configuración neutros (`NORMARAG_S3_*`, backend `s3`) y los antiguos aún válidos |

Otras decisiones de diseño relevantes:

- **Imports perezosos**: el core (API, ingesta, métricas) importa solo con las
  dependencias mínimas; `sentence-transformers`, `FlagEmbedding`, `fastembed`,
  `ragas` y `gradio` se cargan dentro de funciones y viven en grupos opcionales.
- **Fallback elegante del reranker**: si el grupo `rerank` no está instalado,
  la API responde con el orden de la fusión RRF (y lo indica en
  `reranked: false`). En producción ese fallback es un error de despliegue, y
  `NORMARAG_REQUIRE_EXTRAS` lo convierte en un fallo de arranque.
- **Citas verificadas contra la evidencia**: extraer una cita del texto generado
  no es lo mismo que verificarla. Cada cita se contrasta con los fragmentos
  realmente recuperados que entraron en el contexto del modelo (los que no
  cabían en `NORMARAG_CONTEXT_TOKEN_BUDGET` no cuentan: citarlos sería citar de
  memoria) y sale marcada con `verificada: true|false`; si ninguna
  resiste el contraste, la respuesta se devuelve con `grounded: false`. Una
  alucinación como `[BOE-A-2015-99999, art. 300]` no puede pasar por cita real
  solo porque su URL de boe.es esté bien formada.
- **Umbral de evidencia con dos escalas**: si el mejor score no supera el umbral,
  la API no llama al LLM y responde `"No consta en las fuentes indexadas."`
  (determinista y testeable). Hay **dos** umbrales porque hay dos escalas: con
  reranker el score es del cross-encoder (~[0,1],
  `NORMARAG_MIN_SCORE_THRESHOLD`) y sin él es de la fusión RRF
  (~0,016-0,033, `NORMARAG_MIN_SCORE_THRESHOLD_RRF`). Un único umbral dejaba
  inservible una de las dos ramas.
- **Texto indexado ≠ texto almacenado**: la cabecera contextual entra en los
  vectores (es lo que ancla la rama léxica a la identidad de la norma) pero no
  en el payload, para no duplicar esa identidad en el prompt ni gastar la
  ventana del reranker.
- **Re-indexado no aditivo**: cada punto lleva el `sha256` de la versión del
  documento, y tras un upsert completo se borran los puntos del documento que
  ese upsert no escribió: los de versiones anteriores (una norma consolidada no
  deja texto derogado recuperable) y también los de otro troceado del mismo
  texto (reingerir con `--force` tras cambiar `NORMARAG_CHUNK_*` o el parser).
  Se recorren los ids del documento y se borran por id, en lotes; si el upsert
  falla a medias no se borra nada, así que el documento no desaparece del
  índice durante la ingesta. Dos ingestas simultáneas del mismo documento con
  troceados distintos (el CLI mientras el worker ingiere ese mismo día, p. ej.)
  pueden dejarlo incompleto: se arregla reingiriéndolo con `--force`.
- **Legislación consolidada como fuente**: el diario contiene la norma *tal como
  se publicó*, y responder hoy con el texto de 2015 de un artículo reformado en
  2018 es el peor fallo posible de un asistente normativo (la Ley 39/2015 tiene
  13 artículos cuya redacción vigente no es la original). `--consolidated` usa
  la API de legislación consolidada del BOE: cada precepto llega con su
  historial de versiones y se indexa la vigente. El payload lo marca
  (`consolidado`, `fecha_consolidacion`), el contexto lo muestra al modelo
  ("texto consolidado a FECHA") y el prompt solo permite afirmar vigencia
  cuando el fragmento lo indica.
- **Parent-document expansion**: se recupera con el fragmento (la señal está
  concentrada) y se responde con el artículo completo (el contexto está
  entero). Los fragmentos del mismo artículo se colapsan en un bloque, así que
  expandir además *libera* presupuesto de contexto. Activo en `/ask`, no en
  `/search`, que debe reflejar lo que hay indexado.
- **Reranking con escala conocida**: los scores se normalizan explícitamente a
  [0, 1], de modo que `NORMARAG_MIN_SCORE_THRESHOLD` significa lo mismo con
  sentence-transformers, con FlagEmbedding o con un modelo que devuelva logits.
  El pasaje se recorta antes de puntuar conservando siempre el encabezado
  (título de la norma, artículo y rúbrica): quitar el título del par hundió las
  consultas léxicas de MRR 1,000 a 0,875 — la identidad de la norma es señal.
- **Multi-query expansion** (opcional): reformula la consulta con el LLM y
  fusiona los rankings por RRF. Medido: solo aporta **encima del reranker**
  (+0,009 MRR); sin él, empeora los resultados, porque ensancha el conjunto de
  candidatos a costa de ruido que nadie filtra. Apagado por defecto: cuesta una
  llamada extra al LLM por consulta (ver la tabla de ablations).
- **Diversidad y descomposición** (fase E, medidas sobre el corpus
  consolidado): el tope de fragmentos por artículo
  (`NORMARAG_MAX_FRAGMENTS_PER_PARENT`) es un no-op para las métricas de
  recuperación *por construcción* — ya deduplican por artículo — y su valor vive
  en la composición del contexto de `/ask`, medible solo en el gate de
  generación; apagado por defecto. La **descomposición de consultas compuestas**
  (`NORMARAG_QUERY_DECOMPOSITION_ENABLED`) sí mueve la métrica: multi nDCG@10
  0,578 → 0,604 y factual MRR 0,892 → 0,901, sin dañar nada — pero cuesta una
  llamada al LLM por consulta, así que queda tras flag, como multi-query.
- **Caché exacta de respuestas** en Redis (fase G): la generación es la etapa
  más cara y las preguntas se repiten. Coincidencia **exacta** por diseño — una
  caché semántica puede servir la respuesta de una pregunta parecida pero
  distinta ("recurso de alzada" vs "de reposición"), y ese fallo es
  inaceptable aquí. TTL de 24 h porque el corpus cambia a diario. Sin Redis,
  no-op.
- **Telemetría sin contenido**: métricas, trazas y logs no llevan el texto de
  las consultas, las respuestas ni los fragmentos, ni rutas o nombres de
  ficheros locales; solo longitudes, huellas con clave (HMAC), ids, puntuaciones
  y latencias.
  Para depurar, `NORMARAG_TELEMETRY_CAPTURE_CONTENT` añade el texto con la PII
  básica redactada (ver [Observabilidad y privacidad](#observabilidad-y-privacidad)).
- **Driver Postgres fuera de las deps core**: la lista mínima no incluye
  `psycopg`; la imagen Docker lo instala aparte y en local se usa SQLite por
  defecto (`pip install "psycopg[binary]"` si quieres Postgres sin Docker).

## Requisitos

Entorno de referencia (Windows + WSL2 + Docker + CUDA):

1. **Windows 11** con driver NVIDIA de Windows (nunca instalar driver Linux
   dentro de WSL).
2. **WSL2** con Ubuntu 24.04 (`wsl --install -d Ubuntu-24.04` y `wsl --update`).
   Recomendado `.wslconfig` con `memory=48GB`, `swap=16GB`.
3. **Docker Engine dentro de WSL2** + `nvidia-container-toolkit`. Verificación:
   `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`.
4. **Python 3.12** y GNU Make dentro de WSL2.
5. **Ollama en el host** con el modelo por defecto: `ollama pull qwen3:8b`
   (los contenedores lo alcanzan vía `http://host.docker.internal:11434`).
   Alternativa: perfil `gpu` de compose con servicio Ollama propio.

> Regla de oro WSL2: clona el repo en el filesystem Linux (`~/proyectos/...`),
> no en `/mnt/c/` (I/O hasta 10x más lento).

## Puesta en marcha local paso a paso

> **Si ya tenías el stack levantado con credenciales anteriores**, regenerar el
> `.env` no basta: `POSTGRES_PASSWORD` solo se aplica al **inicializar** el
> volumen, nunca a uno existente. La base conserva la contraseña vieja y la API
> falla con `password authentication failed`, que `/ready` reporta como
> `registro: error`. Se arregla sin perder datos: `make rotate-secrets` cambia la
> contraseña dentro de Postgres y recrea con `docker compose up -d` los
> servicios cuya configuración cambió (`docker compose restart` no basta:
> conserva el entorno con el que se creó cada contenedor). Redis, Qdrant y
> RustFS toman su clave nueva al recrearse, y la API, el worker y el
> planificador, las URL y claves nuevas. Recrea con la etiqueta de imagen de la
> API en marcha (o con `IMAGE_TAG`, si está definida), no con `latest`:
>
> ```bash
> make rotate-secrets          # aplica el .env a los servicios ya creados
> ```

> **Si venías del stack con MinIO** (servicio `minio`): su imagen ya no se
> puede descargar y el S3 del stack es RustFS
> ([ADR 0004](docs/adr/0004-rustfs-en-lugar-de-minio.md)). El `.env` sigue
> valiendo: `MINIO_ROOT_USER` y `MINIO_ROOT_PASSWORD` hacen de
> `RUSTFS_ACCESS_KEY` y `RUSTFS_SECRET_KEY` si estas no están, las
> `NORMARAG_MINIO_*` de `NORMARAG_S3_*` y `NORMARAG_RAW_STORE_BACKEND=minio`
> de `s3` (con un aviso en el log). La primera vez, levanta con
> `--remove-orphans`: sin él, el contenedor `minio` sigue ocupando los puertos
> 9000/9001, `rustfs` no arranca («port is already allocated») y compose no
> llega a levantar la API ni el worker, que esperan a que esté sano. RustFS no
> lee el formato de MinIO y usa su propio volumen; el antiguo se queda y se
> borra a mano (salvo que activaras el backend S3 en los contenedores, no
> guarda nada de la app):
>
> ```bash
> docker compose up -d --build --remove-orphans   # quita el contenedor minio; los volúmenes no
> docker volume rm normarag_minio-data            # cuando ya no lo necesites
> ```
>
> Un `compose.override.yaml` (o un `docker compose run -e`) que pasaba a los
> contenedores las `NORMARAG_MINIO_*`, la única forma de activar el backend S3
> en el stack antes de que el backend y el bucket salieran del `.env`, ya no
> manda: compose pasa las `NORMARAG_S3_*`, que ganan, y los crudos irían a
> `rustfs` y a `normarag-raw`. Renombra esas variables a `NORMARAG_S3_*`: la app
> avisa en el log al arrancar de cada `NORMARAG_MINIO_*` que siga en uso sin su
> `NORMARAG_S3_*` (son alias obsoletos) y, si las dos difieren, de cuál manda.

```bash
# 1. Clonar y generar credenciales
git clone https://github.com/jaisato/normarag.git && cd normarag
make secrets                  # crea .env con credenciales aleatorias (chmod 600)

# 2. Levantar el stack (qdrant + postgres + rustfs + redis + api + worker)
make up                       # docker compose up -d --build

# 3. Comprobar salud (/health = vive; /ready = puede atender de verdad)
curl -s http://localhost:8010/ready

# 4. La ingesta diaria es automática: el servicio "scheduler" encola cada día
#    a las 06:00 el boletín del día (NORMARAG_INGEST_SCHEDULE_*) y, con él,
#    cualquier día de la última semana que el registro (tabla ingest_runs)
#    no dé por ingerido: un fallo de Redis o un reinicio a la hora justa ya no
#    pierde un boletín. Los jobs se encolan con reintentos (RQ Retry). Lo de
#    abajo es para poblar el corpus inicial o traer normas concretas.

# 4a. Ingerir las normas de referencia en su versión VIGENTE (consolidada)
docker compose exec api python -m normarag.ingestion.run --source boe --consolidated \
  --doc-id BOE-A-1978-31229 --doc-id BOE-A-2015-10565

# 4b. Ingerir el BOE de un día (lo publicado ese día, tal cual)
docker compose exec api python -m normarag.ingestion.run --date 2026-07-30 --source boe
#    ... o encolado al worker:
docker compose exec api python -m normarag.ingestion.run --date 2026-07-30 --source boe --enqueue

# 4c. Ingerir PDF e imágenes propios (convenios, ordenanzas, escaneos): ver
#     "Ingesta local y OCR". Necesita una imagen construida con el grupo "ocr"
#     (pypdfium2 lee los PDF; tesseract reconoce los escaneos): la imagen por
#     defecto y la de GHCR no lo llevan. Añade al .env
#         IMAGE_EXTRAS=embed-cpu,ratelimit,obs,rerank,s3,ocr
#         NORMARAG_OCR_ENABLED=true          # OCR de escaneos e imágenes
#     y reconstruye (api, worker y scheduler comparten imagen):
docker compose up -d --build
docker compose exec worker python scripts/ocr_smoke.py   # tesseract e idioma, de verdad
docker compose exec worker mkdir -p /app/data/inbox      # el volumen /app/data es compartido
docker compose cp ./convenio.pdf worker:/app/data/inbox/
docker compose exec worker python -m normarag.ingestion.run --source local --path /app/data/inbox

# 5. Preguntar
curl -s -X POST http://localhost:8010/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Cuál es el plazo máximo para resolver un procedimiento?"}'

# 6. (Opcional) interfaz Gradio en http://localhost:7860
make demo                     # docker compose --profile ui up -d
```

Desarrollo sin Docker (SQLite + Qdrant local):

```bash
python -m venv .venv && source .venv/bin/activate
make install                  # pip install -e ".[dev,embed-cpu]"
docker compose up -d qdrant   # solo el vector store
uvicorn normarag.api.app:app --port 8010 --reload --ws none   # la API no usa WebSocket
```

## Cómo probarlo

Suite de tests (sin red, sin GPU, con retriever/generador mockeados):

```bash
make test          # pytest -q
make lint          # ruff estricto + mypy (bloqueante en CI)
```

El almacén de crudos tiene además una prueba contra un S3 de verdad, que se
salta salvo que se le dé un endpoint (con el `rustfs` del stack levantado).
Cada test corre dos veces, con la configuración de ahora (`NORMARAG_S3_*`,
backend `s3`) y con la de antes (`NORMARAG_MINIO_*`, backend `minio`):

```bash
S3_TEST_ENDPOINT=http://localhost:9000 \
S3_TEST_SECRET_KEY=$(grep '^RUSTFS_SECRET_KEY=' .env | cut -d= -f2-) \
  pytest -q tests/test_storage_s3_integration.py
```

Ejemplos de `curl` contra la API:

```bash
# Salud: /health = el proceso vive; /ready = Qdrant y registro responden (503 si no)
curl -s http://localhost:8010/health
curl -s http://localhost:8010/ready

# Búsqueda híbrida (chunks + scores) con filtros de payload (incluidos doc_id y fecha_corte point-in-time)
curl -s -X POST http://localhost:8010/search \
  -H "Content-Type: application/json" \
  -d '{"query": "silencio administrativo", "top_k": 5,
       "filters": {"fuente": "boe", "fecha_desde": "2015-01-01",
                   "doc_id": "BOE-A-2015-10565", "fecha_corte": "2020-12-31"}}'

# Inspección directa de una disposición indexada y su articulado ordenado
# (paginado con limit <= 500 y offset sobre la disposición entera: `total` da
# su número de fragmentos y un offset más allá del último devuelve `chunks: []`;
# `truncated: true` solo aparece si el orden de los fragmentos es anómalo y la
# disposición supera el tope de seguridad del barrido de respaldo)
curl -s "http://localhost:8010/documents/BOE-A-2015-10565?limit=100&offset=0"

# Pregunta con respuesta citada (no streaming)
curl -s -X POST http://localhost:8010/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Qué efectos tiene el silencio administrativo?"}'

# Streaming SSE
curl -N -X POST http://localhost:8010/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Qué efectos tiene el silencio administrativo?"}'

# Ingesta protegida por API key
curl -s -X POST http://localhost:8010/admin/ingest \
  -H "Content-Type: application/json" -H "X-API-Key: $NORMARAG_ADMIN_API_KEY" \
  -d '{"source": "boe", "date": "2026-07-30", "enqueue": true}'
```

## Ingesta local y OCR

La fuente `local` ingiere documentos que no están en el BOE (un convenio
escaneado, una ordenanza en PDF, una resolución fotografiada) por el **mismo
camino** que el diario: registro idempotente, crudo conservado, estructura por
artículos cuando la hay, chunking, cabecera contextual, dedup, barrido de
versiones anteriores y citas verificables en `/ask`. Solo cambia la entrada:

| Formato | Estrategia |
|---|---|
| PDF | capa de texto nativa página a página (pypdfium2); las páginas con menos de `OCR_MIN_CHARS_PER_PAGE` letras (escaneos) se rasterizan a `OCR_DPI` y pasan por el OCR |
| PNG / JPEG / TIFF / BMP / WebP | OCR completo (un TIFF multipágina, página a página) |

```bash
pip install -e ".[ocr]"                                   # pypdfium2 + Pillow (o make install-ocr)
sudo apt-get install tesseract-ocr tesseract-ocr-spa      # el motor, si se quiere OCR
NORMARAG_OCR_ENABLED=true python -m normarag.ingestion.run --source local --path data/inbox
# --path es repetible (ficheros sueltos o directorios, recursivo); también --enqueue
```

En Docker, la imagen tiene que construirse con `ocr` en `IMAGE_EXTRAS` (paso 4c
de la [puesta en marcha](#puesta-en-marcha-local-paso-a-paso)); la publicada en
GHCR no lo lleva (para el VPS, ver
[Ingesta local con OCR en el VPS](#ingesta-local-con-ocr-en-el-vps)).

Reglas de diseño, heredadas de `boe-rag-legal`:

- **OCR solo donde falta texto.** Un PDF con capa de texto nunca se rasteriza:
  reconocer una página que ya tiene texto cuesta segundos y cambia texto exacto
  por una lectura con errores. El resultado del OCR sustituye al nativo solo si
  es más largo (el caso típico: un escaneo cuyo único texto nativo es el número
  de página).
- **Opcional de verdad.** `NORMARAG_OCR_ENABLED=false` por defecto: sin el grupo
  `ocr` la ingesta del BOE no cambia en nada, y la local falla con un mensaje que
  dice qué instalar (`pip install 'normarag[ocr]'`; código de salida 2 en el
  CLI). Con el OCR apagado, un escaneo no es un error: queda registrado como
  `sin_contenido` y se recupera al activar el OCR y relanzar. Con el OCR activo
  y sin binario `tesseract` o sin su idioma, la ingesta falla **antes** de tocar
  ningún documento, y el worker de la imagen (`NORMARAG_REQUIRE_EXTRAS=true`)
  ni siquiera arranca; la API no lo exige, porque no reconoce documentos.
- **Motor previsible.** Tesseract como binario del sistema vía `subprocess`
  (`-l spa --oem 1 --psm 6`), sin envoltorio Python ni framework de deep
  learning en la imagen. La suite lo simula (el CI no tiene `tesseract` y el
  único test que lo ejecuta de verdad se omite sin él); el job `docker-ocr` de
  `ci.yml` construye la imagen con `ocr` y pasa `scripts/ocr_smoke.py` con el
  binario real.
- **Texto plano estructurado.** `processing/plaintext.py` clasifica cada línea
  con los mismos patrones que el parser del BOE (`TÍTULO`, `CAPÍTULO`,
  `Sección`, `Artículo 14.- Objeto`, disposiciones, anexos) y alimenta el mismo
  walker, así que un escaneo produce la misma jerarquía y los mismos ids de
  chunk (`local:<slug>-<hash>#art-14#c0`). Sin articulado, cada página es la
  unidad citable (`#pagina-3#c0`). Las palabras partidas a final de línea se
  unen («admi-/nistrativo») sin romper los compuestos con guion («Real
  Decreto-ley», «contencioso-administrativo», «político-administrativo»).

**Contenido no fiable y límites.** Un buzón lo puede alimentar cualquiera, así
que la extracción no se fía del contenido de los ficheros:

- **Al motor solo llegan PNG reescritos por Pillow.** Tesseract trata un fichero
  que no reconoce como imagen como una lista de rutas de imágenes y las reconoce
  todas: entregarle los bytes de un `.png` cualquiera permitía leer (e indexar)
  otras imágenes accesibles para el worker. Cada imagen se abre con Pillow (solo
  PNG, JPEG, TIFF, BMP y WebP), se mide, se decodifica, se endereza según su
  EXIF y se reescribe; lo que no se puede abrir queda `rechazado` sin llegar al
  motor.
- **Memoria.** Cada página rasterizada o imagen se limita a ~40 Mpx: una página
  enorme se rasteriza a menos resolución (un PDF de 578 bytes con un MediaBox
  de 8000 × 8000 pt pedía ~4 GB) y una imagen mayor se rechaza sin
  decodificarla (un JPEG, en cambio, se decodifica ya reducido). `OCR_DPI` va
  de 72 a 600 y un fichero de más de `LOCAL_MAX_FILE_MB` se rechaza antes de
  leerlo. El presupuesto no alcanza a las imágenes incrustadas dentro de un
  PDF, que pdfium decodifica a su tamaño: esas las acota el límite de memoria
  del contenedor del worker.
- **Tiempo.** Como mucho `LOCAL_MAX_PAGES` páginas por documento y
  `OCR_PAGE_TIMEOUT_SECONDS` por página; una página que agota su tiempo se marca
  (log y registro) y el documento sigue con las demás. Con `--enqueue` el job
  tiene una hora (`job_timeout`): si se agota, RQ lo reintenta y retoma lo
  pendiente (lo terminado se salta). Para lotes grandes de escaneos, mejor el
  CLI síncrono dentro del worker (`docker compose exec worker ...`), sin ese
  límite.
- **Recorrido del buzón.** No entra en directorios ocultos ni sigue enlaces a
  directorios, ignora los enlaces que apuntan fuera de la raíz y lee cada
  fichero sin seguir enlaces y sin bloquearse (una FIFO no cuelga al worker).

**Registro, reprocesado e identificadores.**

- **Huella = contenido + configuración de extracción.** El registro guarda (y
  los puntos de Qdrant llevan como sello) un hash del fichero y de los ajustes
  que cambian el texto extraído: OCR activo y, con él, motor, idiomas, ppp y
  mínimo de letras. Activar el OCR o cambiar esos ajustes reprocesa lo que
  corresponde —un PDF mixto ya `processed` con solo sus páginas de texto
  recupera las escaneadas— y el barrido retira los fragmentos de la extracción
  anterior. Con el OCR apagado, idiomas y ppp no cuentan.
- **Estados.** `processed` (indexado; con un aviso en el registro si alguna
  página agotó su tiempo de OCR), `sin_contenido` (nada que indexar con la
  configuración actual), `rechazado` (ilegible, cifrado, no es una imagen o
  supera un límite; el motivo queda en el registro) y `error` (fallo ajeno al
  fichero: Qdrant, embeddings, almacén de crudos). Los tres primeros **no se
  repiten** mientras no cambie la huella, porque repetir el OCR daría lo mismo;
  `error` sí se reintenta en la siguiente pasada. `--force` los rehace (p. ej.
  un fichero rechazado tras subir un límite); como el id sale de la ruta
  relativa a la raíz, relánzalo con la misma `--path` de la ingesta original
  (para un fichero del primer nivel del buzón vale también el fichero suelto:
  `--path data/inbox/grande.pdf --force`). Cuando un documento deja de aportar
  fragmentos, sus puntos anteriores se retiran del índice.
- **Identificador** `local:<nombre>-<8 hex>`: el hash es el de la ruta
  **relativa a la raíz** de la ingesta (el directorio de `--path`; para un
  fichero suelto, su nombre). El mismo buzón da los mismos ids desde el host
  (`data/inbox`) y desde el contenedor (`/app/data/inbox`), y mover la carpeta
  entera no duplica nada. Dos raíces con la misma ruta relativa en una misma
  ejecución son un error (tendrían el mismo id).
- **Renombrados.** Renombrar o mover un fichero *dentro* de la raíz le da un id
  nuevo: se indexa como documento nuevo y la versión con el nombre anterior
  **sigue en el índice**, porque no hay barrido de ficheros desaparecidos. Para
  retirarla, borra en Qdrant los puntos con su `doc_id` (y su fila del
  registro). Cambiar el contenido sin cambiar la ruta, en cambio, sustituye la
  versión anterior.
- **Nombres que no son UTF-8** (p. ej. Latin-1 de un escáner antiguo) no tumban
  el lote: el id sale de sus bytes y el título lleva `�` en lo ilegible.

**Citas.** Los documentos locales se citan con su identificador,
`[local:convenio-colectivo-1a2b3c4d, art. 14]` o, sin articulado,
`[local:informe-9f8e7d6c, pág. 3]`. Se verifican contra los fragmentos
recuperados igual que las del BOE (así `/ask` puede marcarlas `grounded`) y
salen sin `url_oficial`.

Los documentos locales se indexan con `fuente=local` y `tipo_norma=documento`
(filtrables en `/search` y `/ask`). La fuente **no se expone en
`POST /admin/ingest`** a propósito: una ruta arbitraria del servidor en el
cuerpo de una petición exige confinamiento y comprobaciones TOCTOU que no
aportan nada cuando es el operador quien elige las rutas desde el CLI. En
compose, `api` y `worker` comparten el volumen `/app/data`, así que un buzón
`/app/data/inbox` vale para `--enqueue` (el job corre en el worker).

## Mantenimiento del índice

El campo `orden` del payload numera los fragmentos de cada documento 0, 1, 2…
sin huecos, y es lo que pagina `GET /documents/{doc_id}`. Lo indexado antes de
que la deduplicación renumerara los fragmentos que sobreviven conserva el hueco
que dejaba cada descarte: la paginación sigue siendo exacta, pero cada página
cuesta unos pocos conteos más. Reingerir con `--force` lo arregla volviendo a
descargar, trocear y embeber cada documento; `--renumber-order` lo hace **en
sitio**, sin reingerir ni volver a embeber, reescribiendo solo la clave `orden`
de los puntos que la tienen mal:

```bash
# En seco (por defecto): qué documentos y cuántos fragmentos cambiarían
docker compose exec api python -m normarag.ingestion.run --renumber-order
# Aplicarlo a toda la colección, o solo a algunos documentos (--doc-id, repetible)
docker compose exec api python -m normarag.ingestion.run --renumber-order --apply
docker compose exec api python -m normarag.ingestion.run --renumber-order --apply \
  --doc-id BOE-A-2015-10565 --doc-id BOE-A-1978-31229
```

- **Mismo orden, otra numeración.** Cada documento se ordena como lo pagina la
  API —(`orden`, `parent_id`, id), con los `orden` ausentes o no numéricos al
  final— y cada fragmento recibe su posición: nada cambia de sitio en
  `GET /documents/{doc_id}` ni dentro de un artículo al recomponerlo en `/ask`,
  que ordena los fragmentos con la misma clave (`normarag.indexing.orden`, la
  única que lee `orden`). Un `orden` que no era un entero (ausente, texto,
  decimal, booleano) pasa a serlo en la posición que ya ocupaba.
- **Solo `orden`, solo donde cambia.** `set_payload` por lotes sobre los
  puntos cuyo valor no es ya su posición; textos, resto del payload y vectores
  no se tocan. Siempre se escribe un entero, el tipo del índice de `orden`, así
  que el índice pasa a cubrir todos los puntos del documento.
- **Y el índice de `orden`, si falta.** Una colección creada antes de que
  `orden` tuviera índice de payload (entero) pagina igual, pero más despacio, y
  solo lo recibía en la siguiente ingesta (`ensure_collection` crea los índices
  que faltan). `--apply` lo crea al terminar de renumerar, ya sobre los
  enteros, con el mismo código y la misma definición que la ingesta
  (`indexing.collection.PAYLOAD_INDEXES`); en seco solo lo comprueba. El
  informe lo dice en `orden_index`: `present` (ya estaba), `missing` (falta;
  en seco, lo que `--apply` crearía) o `created` (lo ha creado esta pasada).
- **En seco por defecto.** Sin `--apply` no escribe nada. El informe (JSON por
  la salida estándar) da los documentos y fragmentos revisados, los que cambian
  o cambiarían (`changes`, por documento) y los `--doc-id` que no están en la
  colección (`missing_ids`, con código de salida 1; 2 si no existe la
  colección).
- **Idempotente.** Una segunda pasada no cambia nada, y lo que ya ingiere la
  versión actual sale sin cambios. Si se corta a medias, basta con relanzarlo.
- **Sin ingestas del mismo documento a la vez.** La ingesta escribe su propio
  `orden` y la renumeración el que calculó con lo que leyó antes: si coinciden,
  el documento puede quedar con una mezcla, y lo arregla reingerirlo con
  `--force`. La API sí puede seguir sirviendo: en el caso normal (solo huecos)
  se escribe de la primera posición a la última y cada estado intermedio
  conserva el orden.

## Observabilidad y privacidad

Tres señales, cada una opcional, con la misma regla de privacidad:

| Señal | Qué lleva | Cómo se activa |
|---|---|---|
| Métricas Prometheus (`/metrics`) | `normarag_span_seconds{span}` (duración por etapa: `search`, `retrieval`, `candidates`, `rerank`, `parent_expansion`, `generation`, `preload_models`), `normarag_events_total{kind}`, `normarag_abstentions_total` y `normarag_citations_total{estado}` | grupo `obs` y `NORMARAG_METRICS_ENABLED` (activos en la imagen) |
| Trazas OpenTelemetry (OTLP/HTTP) | un span de servidor por petición (telemetría nativa de FastAPI; sin `/health`, `/ready`, `/metrics` ni la documentación) y, dentro, `normarag.search` o `normarag.retrieval` (con `candidates`, `rerank` y `parent_expansion` como hijos) y `normarag.generation`; los eventos del pipeline (`ask`, `ask_no_evidence`...) van como eventos del span | grupo `otel`, `NORMARAG_TRACING_ENABLED=true` y un destino OTLP |
| Logs | API, worker, planificador y CLI, por la salida de error (stderr) desde INFO, con el formato `fecha NIVEL logger :: mensaje` (la salida estándar del CLI es para su informe); también los avisos de Python (`warnings`) y las excepciones que no recoge nadie (las que terminan el proceso o un hilo y las de una tarea de asyncio) | siempre |

**Lo que sale por defecto.** Ninguna señal lleva el texto de las consultas, de
las respuestas ni de los fragmentos, ni rutas, nombres o títulos de los
ficheros locales: una consulta jurídica describe la situación de quien pregunta
(su despido, su deuda), a menudo con su DNI o su IBAN, y un buzón de documentos
se llama `clientes/Ana García/nómina.pdf`. Sale esto:

| Dato | Cómo sale |
|---|---|
| Consulta y respuesta | longitud y huella: `normarag.query.length`, `normarag.query.hash` (HMAC-SHA256 del texto normalizado con la clave del despliegue, truncado a 16 hex) |
| Fragmentos recuperados | cuántos y cuánto mide cada uno, sus puntuaciones y sus ids (punto, documento y artículo) |
| Id de un documento local | sin el nombre del fichero: un seudónimo, `local:<12 hex>` (el HMAC de su id con la clave del despliegue; artículos y fragmentos conservan su sufijo, `#art-14#c0`) |
| Ruta local (logs de la ingesta) | `ruta:<12 hex>`, el HMAC de la ruta normalizada como `pathlib` (sin barra final, barras dobles ni componentes `.`) tal como la ve el proceso: absoluta y resuelta para los ficheros del buzón; la raíz, como se pasó en `--path` |
| Filtros de `/search` y `/ask` | sus nombres (`fuente,fecha_desde`), no sus valores |
| Consulta de una ingesta de arXiv | viaja a arXiv en el cuerpo de un POST, no en la URL (que registran httpx y cualquier proxy); en el log, longitud y huella. La descripción del job de RQ solo dice que la lleva, igual que de las rutas de una ingesta local dice cuántas son, y los argumentos del job se quitan de los registros de RQ |
| Redis | la clave de la caché de respuestas es el HMAC de la pregunta con la clave del despliegue (no un sha256 que se pudiera confirmar por diccionario); el resultado de un job de ingesta, que RQ escribe en su log y guarda en Redis, lleva los ids locales como seudónimo; y un job que falla del todo, que RQ guarda con sus argumentos (la consulta de arXiv, las rutas del buzón) y su traza, caduca en `NORMARAG_INGEST_FAILURE_TTL_SECONDS` (un día; RQ lo guardaba un año) |
| Bibliotecas de terceros | httpx y httpcore (también `httpx2` y `httpcore2`, la pila HTTP del SDK de OpenAI 3), LiteLLM, los SDK de OpenAI y Anthropic, botocore, boto3, s3transfer y urllib3 escriben por debajo de WARNING la URL o el cuerpo de cada petición (el prompt, con la consulta y los fragmentos) o la clave de cada objeto del almacén de crudos (`raw/local/<slug del nombre>.pdf`): eso no sale nunca, con o sin captura, aunque el proceso esté en DEBUG (`--verbose`) y aunque la biblioteca suba su nivel al importarse (`OPENAI_LOG`, `LITELLM_LOG`), porque es un filtro en los handlers del logger raíz y no solo su nivel. Se descarta el registro entero, no se resume en logger y nivel: esa línea no ayuda a depurar, y un formateador que vuelque los atributos del registro sacaría el contenido igualmente. Sus avisos y errores sí salen |
| Errores | en los spans, solo el tipo (`error.type`, con el formato de FastAPI: `RuntimeError`, `httpx.ConnectError`; también en el span de servidor de una petición que falla sin control, que antes decía `500`); en los logs, la traza con los tipos y los marcos (que son código: salen tal cual) y, en lugar del mensaje, `<mensaje omitido>` (de un `OSError`, su errno y el texto del sistema, sin la ruta). El mensaje no lo escribe normarag: el de un `OSError` lleva la ruta con `repr` (escapada, si tiene comillas o no es UTF-8), el de SQLAlchemy sus parámetros (el registro los oculta con `hide_parameters`), el de Qdrant el filtro, el de Redis la orden y el de un proveedor LLM puede repetir el prompt como `repr` o JSON. Además, de las líneas de mensaje se retiran los textos conocidos (la consulta, los fragmentos, la ruta), también escapados (los de menos de 8 caracteres, solo como palabra entera), y se redacta la PII básica. Todos los registros de excepciones de `src/` pasan por ahí (`privacy.log_exception`; un test lo comprueba y la única excepción es la carga del modelo del reranker, que no toca datos de usuario). Lo que sale de un job de RQ que revienta es `IngestJobError` con solo el tipo. Ninguna excepción no controlada de una petición llega a uvicorn (se registra saneada y la respuesta es un 500), y un fallo al arrancar le llega como `RuntimeError: fallo al arrancar: <Tipo>`, con la traza saneada en el log de normarag. Las excepciones que no recoge nadie (las que terminan el CLI, el worker o el planificador, las de un hilo, las de una tarea de asyncio) y los avisos de Python (sin su mensaje: dónde y la categoría) salen igual de saneados |

**Huellas y seudónimos con clave.** Son un HMAC-SHA256 con
`NORMARAG_TELEMETRY_HASH_KEY`, la misma en la API, el worker, el planificador y
el CLI para que casen: `make secrets` la genera (y la añade a un `.env` que no
la tenga o la tenga vacía, como uno copiado de `.env.example`; si tiene menos de
32 caracteres, avisa); en el VPS, añádela a su `.env`. La caché de respuestas
usa la misma clave para las suyas: cambiarla invalida la caché (las entradas
anteriores ya no se encuentran y caducan con su TTL). Sin la clave no se puede confirmar
por diccionario de qué consulta o de qué fichero sale una huella (con un sha256
sin clave, la de `despido de <nombre>` o la del id de `Nómina <nombre>.pdf` se
calculaban en un momento); quien tiene la clave sí puede, así que sigue siendo
un dato seudónimo, no anónimo. Sin ella, cada proceso usa una aleatoria, lo
avisa al arrancar y sus huellas no casan con las de otro proceso ni tras un
reinicio (y la caché de respuestas solo vale dentro de cada proceso). Para ir
de un log al dato, con la clave en el entorno (en los contenedores ya está):

```bash
# El documento del registro detrás de un local:<hex> de un log (id completo y estado)
docker compose exec worker python -m normarag.privacy buscar local:3f9a1c2b7d4e
# El seudónimo de una ruta, de un id o la huella de una consulta
docker compose exec worker python -m normarag.privacy ruta /app/data/inbox/clientes/x.pdf
docker compose exec api python -m normarag.privacy huella "¿Plazo para recurrir?"
# Sin Python, el de una ruta (los 12 primeros caracteres):
printf %s /app/data/inbox/clientes/x.pdf | openssl dgst -sha256 -hmac "$NORMARAG_TELEMETRY_HASH_KEY"
```

**Captura de contenido, solo para depurar.**
`NORMARAG_TELEMETRY_CAPTURE_CONTENT=true` añade a trazas y logs el texto
truncado (`normarag.query.text`, `normarag.answer.text`,
`normarag.chunks.previews`), los ids locales completos, las rutas y los
mensajes de las excepciones, con la PII básica redactada: emails, teléfonos,
DNI/NIE, IBAN y cuentas pasan a `[EMAIL]`, `[TELEFONO]`, `[DNI]`, `[NIE]`,
`[IBAN]` y `[CUENTA]`. Un teléfono con puntos solo se reconoce detrás del
prefijo o de «tel.», «teléfono», «móvil», «fijo» o «fax» (sin ese contexto,
«612.345.678» son los millares de un importe); detrás del prefijo, también con
el primer grupo entre paréntesis («+34 (612) 345 678»); un IBAN español,
también con puntos; un DNI con la letra separada por un espacio, si es la de
control; una cuenta de 20 cifras sin «ES», si cuadran sus dígitos de control.
**No es apta para producción**: la redacción es por patrones y no reconoce
nombres, direcciones, datos de salud ni nada que no tenga una forma fija
(tampoco un email escrito como `ana(at)example.com`, ni un teléfono con barras,
«612/34.56.78»). Y redacta de más: un número de 9 cifras que empieza por 6-9
pasa por teléfono («expediente 612345678», «700000000 euros»), también dentro
de un ISBN («978-84-340-2345-6»); un importe con millares y una «y», «a» o «e»
detrás pasa por DNI cuando esa letra resulta ser la de control (uno de cada 23:
«4.000.005 y»); y un código con forma de IBAN extranjero («TR12 3456 7890
1234»), por IBAN. Sobre los textos del BOE de los tests y del conjunto de
evaluación no redacta nada. La API, el worker, el planificador y el CLI avisan
en el log al arrancar con ella.

**Activar las trazas.** Solo las exporta la API (el worker, el planificador y
el CLI aplican la misma política a sus logs):

```bash
# .env (compose pasa estas variables a la API); reconstruye la imagen con "otel"
IMAGE_EXTRAS=embed-cpu,ratelimit,obs,rerank,s3,otel
NORMARAG_TRACING_ENABLED=true
OTEL_EXPORTER_OTLP_ENDPOINT=http://otel-collector:4318   # OTLP/HTTP: Collector, Jaeger, Tempo, Langfuse...
OTEL_EXPORTER_OTLP_HEADERS=Authorization=Basic%20...     # si el destino pide credenciales
```

Las `OTEL_*` son las variables estándar de OpenTelemetry y las lee el SDK:
`OTEL_SERVICE_NAME` y `OTEL_RESOURCE_ATTRIBUTES` mandan sobre los valores por
defecto (`service.name=normarag-api`, `service.namespace=normarag` y
`service.version`), y `OTEL_TRACES_SAMPLER` y `OTEL_SDK_DISABLED` funcionan como
en cualquier otro servicio (compose solo pasa las dos de arriba; el resto, en
un `compose.override.yaml`). El protocolo es OTLP/HTTP y no gRPC: no arrastra
`grpcio` y es el único que aceptan algunos destinos. El muestreo por defecto es
`parentbased_always_on`: si el colector hace muestreo de cola, necesita recibir
todas las trazas para decidir cuáles guarda. Con `NORMARAG_REQUIRE_EXTRAS=true`
(la imagen), activar las trazas sin el grupo `otel` es un fallo de arranque.

**Contexto de traza del cliente.** La API descarta las cabeceras `traceparent`,
`tracestate` y `baggage` de la petición, y las de cualquier otro propagador
configurado (`OTEL_PROPAGATORS=b3,jaeger`...: las que declara el propagador
global), antes de que las lea la telemetría de FastAPI: cada petición empieza su
propia traza, con un `trace_id` del proceso.
Con ellas, un cliente elegía el `trace_id` de su petición, suprimía todos sus
spans con el indicador de muestreo `-00` y colaba texto en `tracestate` y
`baggage`, que viajan con la traza. La contrapartida: los spans de la API no
cuelgan de los de un proxy que trace. Para que tampoco lleguen a otros
servicios detrás de Traefik, quítalas en su router (un valor vacío quita la
cabecera):

```yaml
# compose.override.yaml en el VPS, junto a las etiquetas de Despliegue
services:
  api:
    labels:
      - traefik.http.middlewares.sin-contexto-de-traza.headers.customrequestheaders.traceparent=
      - traefik.http.middlewares.sin-contexto-de-traza.headers.customrequestheaders.tracestate=
      - traefik.http.middlewares.sin-contexto-de-traza.headers.customrequestheaders.baggage=
      - traefik.http.routers.normarag.middlewares=sin-contexto-de-traza
```

**Dos barreras.** La primera está en los propios spans: `observe_span` solo deja
salir números, etiquetas controladas e identificadores, y un texto que no se
haya marcado como seguro sale como longitud y huella; un error sale como su
tipo. La segunda es un filtro delante del exportador (`normarag/tracing.py`)
con una lista blanca: de lo que no es `normarag.*` solo salen la plantilla de
la ruta (`http.route`), el método normalizado, el estado HTTP, `url.scheme`, la
versión del protocolo, `error.type`, `exception.type`, el nombre de la función
(`code.function.name`) y `service.*`. De lo que sí lo es (cualquier
instrumentación puede poner un atributo con ese prefijo), con la captura
apagada, solo los atributos que emite el código, enumerados en
`OWN_ATTRIBUTES`, y con un valor del tipo esperado: números, booleanos, huellas
de 16 hex e ids con el formato de `safe_id` (BOE, arXiv, `local:<hex>`, UUID de
punto, con su sufijo `#art-14#c0`), comprobados con expresiones regulares, más
el modelo, los nombres de los filtros y la fuente; un test comprueba que la
lista cubre todo lo que emiten las consultas. De los eventos, los del pipeline
(con la misma regla para sus atributos) y el de una excepción (sin su mensaje
ni su traza). La descripción de un estado de error sale solo si es el
`error.type` del span (el SDK pone `Tipo: mensaje`; sale el tipo). Y los
contextos (el del span, el de su padre y los de sus enlaces) salen sin
`tracestate`. Nada más de lo que añada
cualquier otra instrumentación: ni la ruta real (`url.path`) ni la query, ni el
host (`server.address`, la cabecera Host), ni el método tal como llegó, ni
cuerpos o cabeceras HTTP, la IP o el navegador del cliente, SQL, ni prompts y
respuestas de instrumentaciones de LLM (`gen_ai.*`, `input.value` y
`output.value`, `traceloop.*`, `langfuse.*`). En `boe-rag-observability-starter`,
de donde viene este diseño, la segunda barrera es el OpenTelemetry Collector;
aquí no hay Collector, así que va dentro del proceso.

**La telemetría nativa de FastAPI.** Desde la versión 0.142, FastAPI trae
trazas, métricas y logs de OpenTelemetry activos por defecto (actúan en cuanto
hay un proveedor configurado) y, si encuentra `OTEL_EXPORTER_OTLP_ENDPOINT` con
el SDK instalado, monta al arrancar sus propios exportadores, que se saltarían
el filtro, y exporta un log por cada excepción no controlada, con su mensaje y
su traza. La API la configura de forma explícita: solo trazas, con el proveedor
de normarag y cuando están activas; sin autoconfiguración, sin sus logs y sin
métricas OTel (las de la API son las de Prometheus). Si ya hay un proveedor
global del SDK (el de `opentelemetry-instrument`, p. ej.), normarag exporta por
el suyo y avisa al arrancar: lo que otras instrumentaciones exporten por el
global no pasa por el filtro.

**Límites conocidos.**

- El access log de uvicorn lleva la IP del cliente y la ruta de cada petición
  (sin la query: un filtro la quita); una ruta que no existe sale tal como la
  escribió el cliente. `UVICORN_ACCESS_LOG=false` (compose la pasa a la API)
  lo desactiva. La API no usa WebSocket: la imagen arranca uvicorn con
  `--ws none` (y compose le pasa `UVICORN_WS=none`, por si un override cambia el
  comando), así que un intento de handshake es una petición HTTP más (sin la
  query en el access log) y uvicorn solo avisa de que no admite el upgrade. Con
  un uvicorn arrancado sin esa opción, la línea `"WebSocket /ruta" 403` de
  `uvicorn.error` también sale sin la query.
- Al superar la cuota, slowapi registra en WARNING la IP del cliente
  (`ratelimit 30 per 1 minute (IP) exceeded at endpoint: ...`).
- Un `--path` que no sirve (no existe, formato no admitido) es un error de
  uso: el CLI responde en una línea (`error: ...`, código 2) que nombra la
  ruta, la que escribió el operador. Si dos ficheros de raíces distintas
  tendrían el mismo id, el mensaje los nombra por su seudónimo (`ruta:<hex>`):
  son ficheros del buzón, no rutas que escribiera nadie. Cualquier otra
  excepción que aborte la ingesta sale por el `excepthook`, saneada. Con
  `--enqueue`, el log del worker lleva la traza saneada y RQ solo ve
  `IngestJobError` con el tipo.
- El registro de ingesta guarda el nombre de cada fichero local y el detalle
  completo de sus errores: es almacenamiento con acceso restringido, no
  telemetría. Lo mismo el informe que imprime el CLI, que es la salida del
  comando y lleva los ids completos.
- El filtro del exportador no toca los nombres de los spans: los de FastAPI
  son el método y la plantilla de la ruta (nunca la ruta real); los de una
  instrumentación que se añada, los suyos. El resource (`service.*`,
  `OTEL_RESOURCE_ATTRIBUTES`) es configuración del operador y sale tal cual.

## Configuración

Variables de entorno (prefijo `NORMARAG_`; completas y comentadas en
[`.env.example`](.env.example)):

| Variable | Por defecto | Descripción |
|---|---|---|
| `NORMARAG_ADMIN_API_KEY` | *(vacía)* | Clave de `/admin/ingest` (vacía = endpoint deshabilitado, 503) |
| `NORMARAG_RATE_LIMIT` | `30/minute` | Cuota por IP de los endpoints públicos (grupo `ratelimit`) |
| `NORMARAG_DOCS_ENABLED` | `true` | Expone `/docs`, `/redoc` y `/openapi.json` |
| `NORMARAG_METRICS_ENABLED` | `true` | Expone `/metrics` en formato Prometheus (grupo `obs`) |
| `NORMARAG_TRACING_ENABLED` | `false` | Exporta trazas OpenTelemetry de la API por OTLP/HTTP (grupo `otel`; destino en `OTEL_EXPORTER_OTLP_ENDPOINT`) |
| `NORMARAG_TELEMETRY_CAPTURE_CONTENT` | `false` | Trazas y logs con el texto de consultas, respuestas y fragmentos y las rutas locales, con la PII básica redactada. **Solo para depurar, no apta para producción** ([Observabilidad y privacidad](#observabilidad-y-privacidad)) |
| `NORMARAG_TELEMETRY_HASH_KEY` | *(vacía)* | Clave del HMAC de las huellas y los seudónimos de la telemetría (`local:<hex>`, `ruta:<hex>`) y de las claves de la caché de respuestas, la misma en todos los servicios; `make secrets` la genera (o la rellena si está vacía). Vacía, una aleatoria por proceso (con aviso). Cambiarla invalida la caché |
| `NORMARAG_ALLOW_INLINE_INGEST` | `false` | Permite ingesta dentro del proceso API (solo desarrollo) |
| `NORMARAG_REQUIRE_EXTRAS` | `false` (`true` en la imagen) | Falla el arranque si falta un grupo opcional que la configuración da por activo |
| `NORMARAG_PRELOAD_MODELS` | `false` | Carga embeddings y reranker en el arranque, no en la primera petición |
| `NORMARAG_READY_CACHE_TTL_SECONDS` | `5` | Segundos que `/ready` reutiliza su último resultado (recursos compartidos, `SELECT 1`) |
| `NORMARAG_POSTGRES_DSN` | `sqlite:///data/normarag.db` | DSN SQLAlchemy del registro de ingesta |
| `NORMARAG_REDIS_URL` | `redis://localhost:6379/0` | Cola RQ para ingesta en segundo plano |
| `NORMARAG_INGEST_FAILURE_TTL_SECONDS` | `86400` | Segundos que RQ conserva en Redis un job de ingesta fallido, con sus argumentos (RQ, por defecto, un año) |
| `NORMARAG_RAW_STORE_BACKEND` | `local` | Almacén de crudos: `local` (`data/raw`) o `s3`, cualquier S3 compatible (grupo `s3`, en la imagen por defecto); `minio`, su nombre anterior, vale `s3` con un aviso en el log |
| `NORMARAG_S3_ENDPOINT` | `http://localhost:9000` | Endpoint del S3 de los crudos, RustFS en el stack (con `S3_ACCESS_KEY`, `S3_SECRET_KEY` y `S3_BUCKET`, este por defecto `normarag-raw`). Las `NORMARAG_MINIO_*` de antes son **alias obsoletos**: siguen valiendo, pero el log avisa una vez por proceso (sin valores) de cada una que se use sin su `NORMARAG_S3_*`, en el entorno o en el `.env`, y dejarán de leerse en una versión posterior. Si están las dos en la misma fuente, manda la nueva, y el entorno pesa más que el `.env` |
| `NORMARAG_QDRANT_URL` | `http://localhost:6333` | URL de Qdrant |
| `NORMARAG_QDRANT_API_KEY` | *(vacía)* | API key (solo Qdrant Cloud) |
| `NORMARAG_QDRANT_COLLECTION` | `normativa` | Nombre de la colección |
| `NORMARAG_DENSE_DIM` | `1024` | Dimensión del vector denso |
| `NORMARAG_QUANTIZATION_INT8` | `false` | Cuantización escalar int8 de vectores densos |
| `NORMARAG_EMBEDDING_BACKEND` | `fastembed` | `fastembed` (CPU) o `bge_m3` (GPU) |
| `NORMARAG_DENSE_MODEL` | `intfloat/multilingual-e5-large` | Modelo denso |
| `NORMARAG_SPARSE_MODEL` | `Qdrant/bm25` | Modelo sparse (FastEmbed) |
| `NORMARAG_PREFETCH_LIMIT` | `100` | Candidatos por rama antes de la fusión RRF |
| `NORMARAG_FUSION_LIMIT` | `50` | Candidatos que devuelve la fusión y ve el reranker |
| `NORMARAG_TOP_K` | `8` | Resultados finales tras reranking |
| `NORMARAG_RERANK_ENABLED` | `true` | Activa el reranker cross-encoder |
| `NORMARAG_RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | Modelo de reranking |
| `NORMARAG_MIN_SCORE_THRESHOLD` | `0.0` | Umbral de evidencia **con** reranker (escala del cross-encoder) |
| `NORMARAG_MIN_SCORE_THRESHOLD_RRF` | `0.0` | Umbral de evidencia **sin** reranker (escala RRF, ~0,016-0,033) |
| `NORMARAG_LLM_MODEL` | `ollama/qwen3:8b` | Modelo LiteLLM |
| `NORMARAG_LLM_API_BASE` | `http://localhost:11434` | Endpoint del proveedor LLM |
| `NORMARAG_LLM_TIMEOUT` | `120` | Tope de la petición al LLM, en segundos |
| `NORMARAG_LLM_STREAM_TIMEOUT` | `60` | Tope del hueco entre tokens en streaming |
| `NORMARAG_CONTEXT_TOKEN_BUDGET` | `3000` | Presupuesto de tokens del contexto |
| `NORMARAG_CHUNK_MIN_CHARS` / `MAX_CHARS` | `800` / `1750` | Tamaño del texto **indexado** (cuerpo + cabecera) |
| `NORMARAG_BOE_SECTIONS` | `["1"]` | Secciones del sumario BOE a ingerir |
| `NORMARAG_BOE_DOWNLOAD_CONCURRENCY` | `5` | Descargas simultáneas del XML de documento |
| `NORMARAG_INGEST_SCHEDULE_ENABLED` / `HOUR` / `MINUTE` | `true` / `6` / `0` | Planificador de la ingesta diaria (deshabilitado, el proceso queda en espera) |
| `NORMARAG_INGEST_BACKFILL_DAYS` | `7` | Días hacia atrás que cada ciclo revisa y encola si el registro no los da por ingeridos |
| `NORMARAG_INGEST_REQUEUE_AFTER_HOURS` | `6` | Horas tras las que un día encolado sin resultado se vuelve a encolar |
| `NORMARAG_OCR_ENABLED` | `false` | OCR de PDF escaneados e imágenes en `--source local` (grupo `ocr` + binario `tesseract`; lo comprueba el worker al arrancar) |
| `NORMARAG_OCR_ENGINE` | `tesseract` | Motor OCR (solo Tesseract, binario del sistema) |
| `NORMARAG_OCR_LANGUAGES` | `spa` | Idiomas de Tesseract (`spa+eng`...); cada uno exige `tesseract-ocr-<idioma>`. Se valida el formato (va como argumento al binario) |
| `NORMARAG_OCR_DPI` | `220` | Resolución del rasterizado de las páginas que van al OCR (72-600; cada página, como mucho ~40 Mpx) |
| `NORMARAG_OCR_MIN_CHARS_PER_PAGE` | `80` | Letras mínimas de la capa de texto de una página; por debajo pasa por el OCR (0-10 000) |
| `NORMARAG_OCR_PAGE_TIMEOUT_SECONDS` | `180` | Tiempo máximo del OCR de una página; la que lo agota se marca y el documento sigue |
| `NORMARAG_LOCAL_MAX_FILE_MB` | `100` | Tamaño máximo de un fichero local, comprobado antes de leerlo (si no, `rechazado`) |
| `NORMARAG_LOCAL_MAX_PAGES` | `1000` | Páginas máximas de un documento local, PDF o TIFF (si no, `rechazado`) |
| `NORMARAG_JUDGE_MODEL` | *(vacía)* | Juez RAGAS vía LiteLLM (`eval.yml` bajo demanda) |

Puertos del host: **todos** se publican en `127.0.0.1` por defecto, incluidos
la API (**8010**) y Gradio (**7860**); `API_BIND` y `UI_BIND` en el `.env` los
abren a otra interfaz si hace falta. Qdrant **6333**, Postgres **5433**, RustFS
**9000/9001** (API S3 y consola web en `http://localhost:9001/rustfs/console/`)
y Redis **6379** no tienen esa opción: Redis sin contraseña junto al worker RQ
es una vía de ejecución remota de código, así que los servicios de
datos no salen de loopback y todos exigen credenciales (`make secrets`; las de
RustFS son `RUSTFS_ACCESS_KEY` y `RUSTFS_SECRET_KEY`, y un `.env` anterior con
`MINIO_ROOT_USER` y `MINIO_ROOT_PASSWORD` sigue valiendo).
Variables de compose que no llevan prefijo: `IMAGE_EXTRAS` (grupos opcionales
de la imagen), `IMAGE_TAG` (etiqueta de la imagen de GHCR; `latest` si no se
define) y `FORWARDED_ALLOW_IPS` (proxies de confianza para `X-Forwarded-For`),
descritas en [Despliegue](#despliegue-a-producción), y `OTEL_EXPORTER_OTLP_ENDPOINT`
y `OTEL_EXPORTER_OTLP_HEADERS` (destino de las trazas) y `UVICORN_ACCESS_LOG`
(`false` apaga el access log de la API), descritas en
[Observabilidad y privacidad](#observabilidad-y-privacidad).

## Evaluación

Dos niveles, con dos velocidades:

1. **Métricas de recuperación puras** (`hit@k`, `MRR`, `nDCG@10`) sobre el
   golden set [`evals/golden.jsonl`](evals/golden.jsonl) (10 preguntas curadas
   con artículos de referencia). Sin juez LLM: deterministas y rápidas, son el
   **quality gate** que ejecuta `eval.yml` bajo demanda (el CI de cada PR solo
   corre el smoke `--self-test`, que no necesita Qdrant). Evaluación a nivel de
   artículo (`parent_id`).

   El golden set tiene **95 preguntas** de 10 normas (Constitución, LPAC,
   LRJSP, ET, LOPDGDD, LCSP, LGT, Código Penal, LJCA y LPRL), etiquetadas por
   tipo: `factual` (55, con adversariales de confusor cercano), `lexica` (13:
   el usuario cita la norma literalmente, el caso que justifica la rama BM25),
   `multi` (17: la respuesta exige varios artículos, incluso de normas
   distintas) y `negativa` (10: la respuesta correcta es abstenerse). Las
   negativas se excluyen de hit@k —no está definido sobre un conjunto de
   relevantes vacío— y se miden en el gate de generación. Las métricas se
   desglosan por tipo: una media global esconde que la rama léxica no funciona.

   ```bash
   make eval
   # o con umbrales explícitos (exit code 1 si no se cumplen):
   python scripts/eval_retrieval.py --golden evals/golden.jsonl \
       --min-hit 0.60 --min-mrr 0.50 --min-ndcg 0.50
   # smoke sin servicios (verifica el cableado de métricas):
   python scripts/eval_retrieval.py --self-test
   # comprueba que cada artículo de referencia existe en el índice:
   python scripts/eval_retrieval.py --validate-golden
   # regenera la tabla de ablations en markdown:
   python scripts/eval_retrieval.py --ablations
   ```

   `--validate-golden` existe porque un identificador mal escrito no falla:
   simplemente nunca se recupera, y la métrica baja como si el retriever fuera
   peor de lo que es. Ejecútalo antes de fiarte de una cifra.

2. **Gate de generación** ([`scripts/eval_generation.py`](scripts/eval_generation.py)):
   mide lo que el usuario ve, no solo si se recuperó el artículo. Sin juez LLM
   comprueba dos cosas que ya gatean: que el sistema **se abstenga** en las
   preguntas negativas y que sus respuestas lleven **citas verificadas** contra
   los fragmentos recuperados. Con `--ragas` añade `faithfulness`,
   `answer_relevancy`, `context_precision` y `context_recall` con juez
   configurable vía LiteLLM (`NORMARAG_JUDGE_MODEL`, grupo `eval`).

   ```bash
   python scripts/eval_generation.py --golden evals/golden.jsonl
   python scripts/eval_generation.py --ragas --min-faithfulness 0.80
   ```

**Entrenamientos avanzados** (carpeta [`training/`](training)):
`train_embeddings.py` mina pares (consulta sintética → artículo) con *hard
negatives* BM25 y entrena con `MultipleNegativesRankingLoss`;
`train_reranker.py` reutiliza ese minado y convierte cada triplete en dos pares
etiquetados —(consulta, positivo, 1.0) y (consulta, negativo, 0.0)— para
ajustar el cross-encoder. El split va **por artículo**, no por ejemplo: dos
fragmentos del mismo artículo comparten casi todo el texto y repartirlos entre
particiones daría una métrica de validación falsamente optimista.

```bash
# Exportar el corpus y preparar los pares sin GPU:
python scripts/export_chunks.py --out data/chunks.jsonl --max-chunks 2500
python training/train_reranker.py --chunks-file data/chunks.jsonl \
    --pairs-out data/rerank_pairs.jsonl --dry-run
```

**Resultado del experimento** (1 época, 4.570 pares con hard negatives BM25,
RTX 4070 8 GB): el modelo ajustado **no se adopta**. Global empeora (MRR 0,852 →
0,823) y las léxicas se hunden (1,000 → 0,859): la firma del sobreajuste a las
consultas sintéticas por plantilla del minado. El hallazgo que deja: en las
preguntas **multi-artículo** el ajustado es lo mejor medido (MRR 0,610 → 0,703),
así que existe un reranker especializado ahí — la dirección futura es minar
consultas compuestas reales en lugar de plantillas. Un fine-tuning que no supera
al base en la ablation no se despliega; el experimento documentado con su
resultado negativo también es conocimiento.

Tabla de ablations (cada variante es un flag de configuración, no un parche en
el código). Se regenera con `python scripts/eval_retrieval.py --ablations` y
`eval.yml` la publica como artefacto en cada ejecución manual:

Medido sobre 54 preguntas evaluables (más 5 negativas) con las 7 normas del
golden set indexadas en el formato actual del payload, e5-large + BM25 en CPU y
`bge-reranker-v2-m3` (las cifras de commits anteriores se midieron sobre el
formato antiguo del índice y no son comparables):

| Configuración | hit@5 | MRR | nDCG@10 |
|---|---|---|---|
| Denso solo | 0,963 | 0,819 | 0,850 |
| Disperso solo (BM25) | 0,796 | 0,650 | 0,697 |
| Híbrido (RRF) | 0,963 | 0,846 | 0,876 |
| Híbrido + reranker | 0,981 | 0,900 | 0,918 |
| **Híbrido + reranker + multi-query** | **0,981** | **0,909** | **0,924** |

`hit@5` está casi saturado (0,981 = falla una de 54); lo que discrimina es MRR y
nDCG@10, que miden **dónde** aparece el artículo correcto.

- **La escalera es monótona**: cada pieza aporta. El híbrido gana al denso solo
  (MRR 0,819 → 0,846, la tesis del
  [ADR 0001](docs/adr/0001-qdrant-hibrido-rrf.md)); el reranker es la mayor
  palanca individual (0,846 → 0,900); multi-query añade lo último (0,909).
- **Multi-query solo aporta encima del reranker.** Medido sin él, *empeoraba*
  (0,835 → 0,805): ensancha el conjunto de candidatos a costa de ruido, y sin
  una etapa fuerte de precisión ese ruido llega al resultado. Con el
  cross-encoder detrás, el ruido se filtra y queda la cobertura extra. Sigue
  apagado por defecto porque cuesta una llamada al LLM por consulta y su
  ganancia (+0,009 MRR) es pequeña: enciéndelo con
  `NORMARAG_MULTI_QUERY_ENABLED=true` si esa latencia te compensa.
- **El par del reranker lleva la identidad de la norma.** Quitarla (una versión
  intermedia lo hizo) hundió las consultas léxicas de MRR 1,000 a 0,875:
  "Ley 39/2015 artículo 21" no se puede confirmar sin saber de qué ley es el
  pasaje. Con `titulo_norma` en el par, las léxicas vuelven a 1,000.
- **El punto débil son las preguntas multi-artículo** (nDCG@10 ~0,58-0,59 en
  todas las configuraciones): recuperan siempre algo (hit 1,0) pero solo
  colocan bien el primer artículo del conjunto. Es el siguiente frente.

## Despliegue a producción

### VPS (Compose + Traefik)

Stack idéntico al local, detrás de Traefik con TLS automático y el LLM
conmutado a proveedor API vía LiteLLM (`NORMARAG_LLM_MODEL` y
`NORMARAG_LLM_API_BASE` apuntando a Groq/DeepInfra/OpenRouter... o a un
`ollama` CPU con un modelo 3-4B):

```yaml
# fragmento de compose.override.yaml en el VPS
services:
  api:
    labels:
      - traefik.enable=true
      - traefik.http.routers.normarag.rule=Host(`normarag.example.com`)
      - traefik.http.routers.normarag.tls.certresolver=letsencrypt
      - traefik.http.services.normarag.loadbalancer.server.port=8000
```

Flujo: el tag `v*` publica la imagen en GHCR (`docker.yml`, tras pasar lint y
tests) y `deploy-vps.yml` invoca el workflow reutilizable
[`jaisato/.github/deploy-vps`](https://github.com/jaisato/.github), que entra
por SSH nativo con la huella del servidor fijada (sin acciones de terceros: la
clave del VPS es el secreto más sensible), hace `compose pull && up -d` de
`api`, `worker` y `scheduler` con `IMAGE_TAG=<tag>` en `/opt/normarag`, consulta
`/health` con reintentos y, si no responde, vuelve a la imagen anterior. Los
servicios de datos (Qdrant, Postgres, RustFS, Redis) no se tocan en un
despliegue; sus imágenes se actualizan a mano. Solo despliega un tag `v*` de
este repositorio (nunca el `workflow_run` de una PR, tampoco desde un fork),
de uno en uno (`concurrency`) y sin volver atrás: si la imagen de un tag
termina después que la de un tag posterior, ese despliegue se omite.

- **`/health` y no `/ready`**: `/ready` responde 503 mientras la colección de
  Qdrant no exista, así que un primer despliegue (antes de ingerir) fallaría
  siempre y el rollback no tendría a qué volver. La comprobación usa la sonda
  de vida, con 60 intentos cada 5 s: con `NORMARAG_PRELOAD_MODELS=true`,
  `/health` no responde hasta tener los modelos cargados, y con la caché de
  modelos vacía (VPS nuevo o volumen borrado) la descarga puede superar los
  2,5 min de los 30 intentos por defecto y el rollback revertiría un
  despliegue válido.
- **Lo que esa comprobación no ve**: una versión que arranca pero no alcanza
  Qdrant o Postgres (configuración o credenciales rotas) responde en `/health`
  y se queda desplegada, y `worker` y `scheduler` no se comprueban (un worker
  que muere en bucle no provoca rollback). Tras desplegar, revisa
  `docker compose ps`: el `HEALTHCHECK` de la imagen sí consulta `/ready` y
  marca `api` como `unhealthy` si no puede atender, y un `worker` o un
  `scheduler` en `Restarting` delatan una versión rota.
- **El `compose.yaml` del VPS no lo actualiza el despliegue** (usa el de
  `/opt/normarag`). Al cambiarlo por uno que ya trae `rustfs` en lugar de
  `minio` ([ADR 0004](docs/adr/0004-rustfs-en-lugar-de-minio.md)), recrea una
  vez con `--remove-orphans` y la etiqueta de lo desplegado (el
  [comando de `IMAGE_TAG`](#operar-a-mano-en-el-vps-image_tag) con
  `--remove-orphans`): sin él, el contenedor `minio` sigue ocupando los puertos
  de `rustfs`, que no arranca, y compose no llega a recrear la API ni el
  worker, que esperan a que esté sano. El `.env` del VPS sigue valiendo
  (`MINIO_ROOT_*` hace de `RUSTFS_*`), y una imagen nueva con el `compose.yaml`
  anterior también: la app sigue leyendo las `NORMARAG_MINIO_*` que ese compose
  le pasa. Al revés no: el `compose.yaml` nuevo pasa `NORMARAG_S3_*` y el
  backend del `.env`, y con `NORMARAG_RAW_STORE_BACKEND=s3` o `minio` necesita
  una imagen publicada después de este cambio, también si un rollback vuelve a
  una anterior. Con `s3`, una imagen anterior no arranca (no conoce el valor);
  con `minio`, arranca pero no recibe las `NORMARAG_MINIO_*`, así que usa el
  endpoint y las credenciales por defecto y falla cada guardado de crudos.

#### Operar a mano en el VPS (`IMAGE_TAG`)

`compose.yaml` referencia la imagen como
`ghcr.io/jaisato/normarag:${IMAGE_TAG:-latest}`, así que el VPS necesita el
`compose.yaml` del repositorio (o uno que lea esa variable). El despliegue hace
`pull` de `:<tag>` y exporta `IMAGE_TAG` **solo en su sesión**: la etiqueta
**`:latest` del VPS no es necesariamente lo desplegado**. Se queda en la última
imagen que se bajó o se construyó con ese nombre (en un VPS que ya existía, la
de antes de adoptar este flujo), así que un `docker compose up -d` a secas
—por ejemplo, para aplicar un cambio del `.env` como `FORWARDED_ALLOW_IPS`—
recrea `api`, `worker` y `scheduler` con esa versión vieja **sin avisar** (y si
`:latest` no existe, compose intentaría bajarla de GHCR o construirla con el
`build:` pensado para `make up` en local). Para operar a mano, reutiliza la
etiqueta de lo que está en marcha (con `api` arrancado):

```bash
cd /opt/normarag
IMAGE_TAG=$(docker inspect -f '{{.Config.Image}}' $(docker compose ps -q api) | cut -d: -f2) docker compose up -d
```

No fijes `IMAGE_TAG` en el `.env` del VPS: cada despliegue exporta su propia
etiqueta, que manda sobre el `.env`, así que el valor fijado se queda atrás en
la siguiente versión y el siguiente `docker compose up -d` a mano volvería a
ella. A partir de la versión del reutilizable `deploy-vps` que lo incluya, el
despliegue reetiquetará como `:latest` la versión desplegada tras pasar la
comprobación de salud y un `docker compose up -d` a secas volverá a usar lo
desplegado; mientras tanto, usa el comando de arriba. Para volver a propósito a
una versión anterior, `IMAGE_TAG=v1.2.0 docker compose up -d` en el VPS: el
workflow no despliega un tag anterior al último publicado.

#### Ingesta local con OCR en el VPS

La imagen que publica `docker.yml` (la que despliega `deploy-vps.yml`) **no
trae OCR**: se construye sin `ocr` en `EXTRAS`, así que no lleva pypdfium2 ni
tesseract. Con esa imagen no pongas `NORMARAG_OCR_ENABLED=true` en el `.env`
del VPS: el worker no arrancaría (`NORMARAG_REQUIRE_EXTRAS=true`). Para ingerir
documentos locales allí, construye la variante con OCR de la **misma versión**
que está desplegada y úsala solo para esa ingesta, sin tocar los servicios en
marcha:

```bash
# Con el repositorio en la versión desplegada (en el VPS o en otra máquina):
git checkout v1.2.0
docker build --build-arg EXTRAS=embed-cpu,ratelimit,obs,rerank,s3,ocr \
  -t ghcr.io/jaisato/normarag:v1.2.0-ocr .
# (si se construyó fuera: docker save ghcr.io/jaisato/normarag:v1.2.0-ocr | ssh vps docker load)

# En el VPS: los ficheros al volumen de datos y una ingesta puntual con esa imagen.
cd /opt/normarag
docker compose exec worker mkdir -p /app/data/inbox
docker compose cp ./convenio.pdf worker:/app/data/inbox/
IMAGE_TAG=v1.2.0-ocr NORMARAG_OCR_ENABLED=true docker compose run --rm --no-deps worker \
  python -m normarag.ingestion.run --source local --path /app/data/inbox
```

`IMAGE_TAG` y `NORMARAG_OCR_ENABLED` solo valen para ese `run`: el contenedor
puntual comparte red, volúmenes y registro con el stack, y el worker y la API en
marcha siguen con la imagen desplegada (que tampoco cambia el siguiente
despliegue). Si la ingesta local va a ser habitual, lo propio es publicar esa
variante en la release y desplegarla en lugar de la estándar.

### Extras de la imagen y cabeceras de proxy

La imagen se construye con **`EXTRAS=embed-cpu,ratelimit,obs,rerank,s3`**
(valor por defecto del `Dockerfile` y de `IMAGE_EXTRAS` en `compose.yaml`;
`docker.yml` pasa su propia lista en `build-args`). Durante meses se construyó
solo con `embed-cpu` y nadie lo notó, porque cada grupo ausente degrada en
silencio:

| Grupo | Aporta | Sin él |
|---|---|---|
| `embed-cpu` | e5 + BM25 vía FastEmbed | no hay búsqueda |
| `ratelimit` | `slowapi` | `/search` y `/ask` anónimos **sin cuota** |
| `obs` | `prometheus-client` | sin `/metrics` |
| `otel` *(no incluido por defecto)* | `opentelemetry-sdk` + exportador OTLP/HTTP | sin trazas; con `NORMARAG_TRACING_ENABLED=true`, la API no arranca |
| `rerank` | `sentence-transformers` | orden RRF y, con `MIN_SCORE_THRESHOLD_RRF=0.0`, **sin abstención**: toda consulta llega al LLM |
| `s3` | `boto3` | con `NORMARAG_RAW_STORE_BACKEND=s3`, el worker falla en el primer guardado de un crudo (hoy boto3 llega también con litellm; el grupo lo declara como dependencia propia de la imagen, no heredada) |
| `ocr` *(no incluido por defecto ni en la imagen de GHCR)* | pypdfium2 + Pillow **y** los paquetes `tesseract-ocr` + `tesseract-ocr-spa` (~110 MB; el `Dockerfile` los instala solo si `ocr` está en `EXTRAS`) | la ingesta del BOE no cambia; `--source local` falla con el paquete a instalar |

Por eso la imagen lleva **`NORMARAG_REQUIRE_EXTRAS=true`**: si la configuración
da por activa una capacidad (`RATE_LIMIT_ENABLED`, `METRICS_ENABLED`,
`RERANK_ENABLED`, el backend de embeddings, `RAW_STORE_BACKEND=s3`) y su grupo
no está instalado, la API **no arranca** y el mensaje lista lo que falta. Con `OCR_ENABLED` el que no
arranca es el **worker**, que es quien reconoce documentos, y comprueba además
el binario y sus idiomas (`tesseract --list-langs`); la API no lo exige. En
desarrollo (`false`) se conserva la degradación elegante. Para una imagen con
OCR: `IMAGE_EXTRAS=embed-cpu,ratelimit,obs,rerank,s3,ocr` en el `.env` (o el
mismo valor en `--build-arg EXTRAS=...`; los espacios entre grupos se toleran) y
`NORMARAG_OCR_ENABLED=true`, que compose pasa a los contenedores (no leen el
`.env` del host). `docker compose exec worker python scripts/ocr_smoke.py`
comprueba la imagen con el binario de verdad.

Dos ajustes de red que antes estaban fijos en la imagen:

- **`FORWARDED_ALLOW_IPS`** (por defecto `127.0.0.1`): de qué proxies acepta
  uvicorn `X-Forwarded-For`, que es la IP que ve la cuota por IP. Antes el
  `CMD` llevaba `--forwarded-allow-ips "*"`, y con el puerto publicado
  cualquier cliente podía falsear su IP. En el VPS, con Traefik en la red de
  compose, pon en el `.env` la IP o la red del proxy, p. ej.
  `FORWARDED_ALLOW_IPS=172.16.0.0/12`, y aplícalo con la versión en marcha
  ([comando de `IMAGE_TAG`](#operar-a-mano-en-el-vps-image_tag)), no con un
  `docker compose up -d` a secas. Sin esto la cuota sigue activa, pero cuenta a
  todos los clientes como uno solo (la IP de Traefik).
- **`API_BIND`** (por defecto `127.0.0.1`): interfaz del host en la que se
  publica `8010`. Traefik alcanza el puerto `8000` del contenedor por la red de
  compose y el smoke test del despliegue usa `localhost`, así que no hace falta
  abrirlo; `API_BIND=0.0.0.0` lo hace explícito si de verdad se quiere.

Carga de modelos: el backend de embeddings y el reranker se cargan de forma
perezosa **bajo cerrojo** (una sola copia por proceso aunque lleguen peticiones
simultáneas en frío). Con `NORMARAG_PRELOAD_MODELS=true` se cargan en el
arranque y el proceso no acepta tráfico hasta tenerlos; compose monta el
volumen `model-cache` en `/home/appuser/.cache` (`HF_HOME`,
`FASTEMBED_CACHE_PATH`) para que recrear el contenedor no vuelva a descargarlos.

### Hugging Face Space

`deploy-hf.yml` sincroniza la carpeta [`space/`](space) con el Space
**`Jaisato/normarag-demo`** (Gradio CPU). La demo llama a la API del VPS
(`NORMARAG_API_URL` en los settings del Space); sin backend configurado arranca
en modo degradado sin romper el build.

### Secrets de GitHub

Secrets del repositorio (*Settings → Secrets and variables → Actions*). El job
de despliegue corre en el environment `production`, que GitHub crea en la
primera ejecución. Dos límites antes de configurarlo:

- **Revisores obligatorios**: en un repositorio privado solo existen con GitHub
  Enterprise (con Free, Pro o Team, los revisores y el temporizador de espera
  son exclusivos de los repositorios públicos). Sin ellos no hay aprobación
  manual del despliegue: lo que lo acota es que solo lo dispara un tag `v*` de
  este repositorio.
- **Ramas y tags permitidos**: el despliegue corre por `workflow_run`, que
  GitHub ejecuta sobre la rama por defecto (`master`) aunque la imagen venga de
  un tag. Si se limita el environment, tiene que admitir `master`: restringirlo
  a tags `v*` bloquearía todos los despliegues.

| Secret | Usado por | Descripción |
|---|---|---|
| `DEPLOY_HOST` | `deploy-vps.yml` | IP/hostname del VPS |
| `DEPLOY_USER` | `deploy-vps.yml` | Usuario SSH |
| `DEPLOY_SSH_KEY` | `deploy-vps.yml` | Clave privada OpenSSH sin passphrase |
| `DEPLOY_HOST_KEY` | `deploy-vps.yml` | Huella del servidor: salida de `ssh-keyscan -t ed25519 <host>` (con otro puerto, `ssh-keyscan -p PUERTO`). Obligatoria: no hay `ssh-keyscan` de respaldo, aceptar la huella en el primer contacto es aceptar la de cualquiera en la ruta |
| `HF_TOKEN` | `deploy-hf.yml` | Token de escritura de Hugging Face |
| `GITHUB_TOKEN` | `docker.yml` | Automático (push a GHCR) |

El puerto SSH no es un secreto: es la **variable** de repositorio
`DEPLOY_SSH_PORT` (opcional, 22 por defecto).

## CI/CD

El CI de Python y el despliegue al VPS son los workflows reutilizables de
[`jaisato/.github`](https://github.com/jaisato/.github) (`python-ci` y
`deploy-vps`, invocados por `@main`); los callers de este repositorio pasan solo
lo que lo distingue (rutas, umbral de cobertura, imagen, ruta del compose, URL
de salud). Las acciones de terceros que quedan en los workflows propios van
ancladas al SHA del commit con la versión en un comentario, y
[`dependabot.yml`](.github/dependabot.yml) las actualiza cada semana.

| Workflow | Disparador | Qué hace |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | push a `master` / PR | `python-ci` reutilizable: ruff estricto (`src tests scripts training ui space`), mypy, pytest con cobertura mínima del 70 %, pip-audit informativo del entorno de los tests con los avisos triados de [`.github/pip-audit-ignore.txt`](.github/pip-audit-ignore.txt) aparte (cada uno con su motivo y cuándo revisarlo; un triado que deja de aparecer sale como aviso para quitarlo) y build de validación de la imagen (sin push). Job propio: smoke de `eval_retrieval.py --self-test` y validación de `compose.yaml` con el Compose del runner |
| [`eval.yml`](.github/workflows/eval.yml) | manual (`workflow_dispatch`) | `eval_retrieval.py` y `eval_generation.py` con umbrales (quality gates) en el runner `[self-hosted, gpu]`. Sin ejecución programada: para tenerla hay que registrar ese runner y reactivar el `schedule` comentado en el workflow |
| [`docker.yml`](.github/workflows/docker.yml) | tag `v*` | lint + tests como puerta y buildx multi-stage → `ghcr.io/jaisato/normarag:<tag>` y `:latest` (`EXTRAS=embed-cpu,ratelimit,obs,rerank,s3`, el por defecto del `Dockerfile`) con caché |
| [`deploy-vps.yml`](.github/workflows/deploy-vps.yml) | tras `docker` OK (solo tags de este repositorio) | de uno en uno y sin volver a un tag anterior; `deploy-vps` reutilizable: SSH nativo con huella fijada → `compose pull && up -d` de `api`, `worker` y `scheduler` con `IMAGE_TAG=<tag>` → `/health` con reintentos (60 × 5 s) y rollback a la imagen anterior |
| [`deploy-hf.yml`](.github/workflows/deploy-hf.yml) | tag `v*` / manual | sube `space/` al Space `Jaisato/normarag-demo` |

## Puntos de extensión

Marcados en el código con `TODO(jairo):` (buscables con `grep -rn "TODO(jairo)"`):

- **Conector EUR-Lex/Cellar** con la misma interfaz que el conector BOE
  (`ingestion/boe.py`).
- **Multi-query expansion y HyDE** como flags con su fila de ablation
  (`retrieval/hybrid.py`).
- **Segunda etapa ColBERT** con los multivectores de BGE-M3
  (`retrieval/rerank.py`).
- **Parent-document expansion completa** en el ensamblado de contexto
  (`generation/context.py`, `processing/chunker.py`).
- **Snapshots automáticos de Qdrant al almacén S3** (`indexing/collection.py`;
  el almacén de crudos en S3 ya existe en `ingestion/storage.py`).
- **Fine-tuning del reranker** (`training/train_reranker.py`).
- **Caché semántica de respuestas** en Redis (`generation/llm.py`).
- **Panel Langfuse**: Langfuse acepta trazas OTLP/HTTP, así que con el grupo
  `otel` basta apuntar `OTEL_EXPORTER_OTLP_ENDPOINT` y `OTEL_EXPORTER_OTLP_HEADERS`
  a su endpoint OTLP; queda adaptar los atributos de `observe_span` a su modelo
  de observaciones (`observability.py`).
- **Enriquecimiento contextual con LLM** además de la plantilla
  (`processing/contextual.py`).

## Estructura del repositorio

```text
normarag/
├── compose.yaml              # profiles: default (stack), ui (gradio), gpu (ollama)
├── Dockerfile                # multi-stage, usuario no-root, ARG EXTRAS (producción por defecto)
├── .dockerignore             # fuera del contexto: .venv, .env, .git, modelos, datos
├── Makefile                  # up / down / test / lint / ingest / ingest-local / eval / demo
├── pyproject.toml            # deps core mínimas + grupos dev/embed-cpu/embed-gpu/rerank/ratelimit/obs/otel/s3/ocr/eval/ui
├── .env.example              # todas las variables comentadas
├── src/normarag/
│   ├── config.py             # Settings (pydantic-settings, prefijo NORMARAG_)
│   ├── observability.py      # métricas Prometheus (obs) y spans sin contenido; Langfuse TODO(jairo)
│   ├── privacy.py            # qué puede salir por telemetría: huellas, ids seguros, redacción de PII
│   ├── tracing.py            # exportación OTLP/HTTP con filtro de privacidad (grupo otel)
│   ├── ingestion/            # boe.py, arxiv.py, local.py (PDF/imágenes), registry.py,
│   │                         # storage.py (local/S3), pipeline.py, run.py (CLI),
│   │                         # worker.py (RQ), scheduler.py
│   ├── processing/           # parser.py (lxml), ocr.py (pypdfium2 + Tesseract), plaintext.py,
│   │                         # chunker.py, contextual.py, dedup.py
│   ├── indexing/             # embedder.py (2 backends lazy), collection.py, upsert.py,
│   │                         # maintenance.py (renumeración de orden en sitio)
│   ├── retrieval/            # hybrid.py (Query API+RRF), rerank.py, fusion.py, filters.py
│   ├── generation/           # llm.py (LiteLLM), prompts.py, context.py, citations.py
│   ├── api/                  # app.py (FastAPI+SSE), schemas.py, deps.py, readiness.py, extras.py
│   └── evaluation/           # retrieval_metrics.py, ragas_suite.py
├── training/                 # train_embeddings.py (MNRL), train_reranker.py (stub)
├── scripts/eval_retrieval.py # quality gate con umbrales (eval.yml, bajo demanda)
├── evals/golden.jsonl        # golden set (10 preguntas reales BOE)
├── ui/app.py                 # Gradio contra la API
├── space/                    # demo standalone para HF Spaces
├── tests/                    # 480+ tests sin red/GPU/binarios (fixtures XML/JSON reales, OCR simulado)
├── docs/adr/                 # 3 ADRs (RRF, embeddings, almacenamiento híbrido)
└── .github/workflows/        # ci, eval, docker, deploy-vps, deploy-hf
```

## Licencia

[MIT](LICENSE) © 2026 Jairo Sarabia. Los contenidos del BOE son reutilizables
conforme a su [aviso legal](https://www.boe.es/informacion/aviso_legal.php)
(cita de la fuente incluida en cada respuesta vía `url_oficial`).
