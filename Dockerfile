# syntax=docker/dockerfile:1
# ============================================================================
# NormaRAG — imagen multi-stage, usuario no-root.
# Stage builder: instala el paquete y sus dependencias en un prefix aislado.
# Stage runtime: imagen slim con solo lo necesario para ejecutar.
# ARG EXTRAS elige los grupos opcionales. Por defecto, el conjunto de
# producción: embeddings CPU + limitación de tasa + métricas + reranker + boto3
# para el almacén S3 de crudos (grupo s3: llegaba ya como dependencia de
# litellm, pero una dependencia de la imagen se declara, no se hereda). Durante
# meses la imagen se construyó solo con embed-cpu y cada pieza ausente calló
# educadamente (ver api/extras.py): API pública sin cuota, sin /metrics y sin
# la abstención calibrada del reranker. La UI Gradio se construye con EXTRAS=ui.
# ============================================================================

FROM python:3.12-slim AS builder

WORKDIR /build
ARG EXTRAS="embed-cpu,ratelimit,obs,rerank,s3"
# El grupo rerank arrastra torch. Desde PyPI llega la variante con CUDA y sus
# librerías nvidia (varios GB) que una API en CPU nunca usa; con el índice de
# PyTorch para CPU como índice extra, pip elige la variante "+cpu" del mismo
# torch. Vacío => solo PyPI (para una imagen con GPU).
ARG TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"

# libxml2/libxslt para lxml (usa wheels normalmente; toolchain como red de seguridad).
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Capa 1 — dependencias. Se resuelven a partir de un árbol mínimo con un paquete
# vacío, de modo que un cambio en src/ no invalide esta capa (la cara).
# Vive en /deps, no en /build: compartir directorio haría que setuptools
# reutilizara su carpeta `build/` obsoleta y la instalación final acabara con el
# __init__.py del marcador en lugar del real.
COPY pyproject.toml README.md /deps/
RUN mkdir -p /deps/src/normarag \
    && touch /deps/src/normarag/__init__.py /deps/src/normarag/py.typed \
    && cd /deps \
    && pip install --no-cache-dir --prefix=/install . \
    # Driver Postgres: fuera de las deps core mínimas a propósito (ver README).
    && pip install --no-cache-dir --prefix=/install "psycopg[binary]>=3.1" \
    # Sin espacios: "embed-cpu, ocr" vale lo mismo que "embed-cpu,ocr" aquí y
    # en la etapa runtime, que decide con este mismo valor si instala tesseract.
    && extras="$(printf '%s' "$EXTRAS" | tr -d '[:space:]')" \
    && if [ -n "$extras" ]; then \
         pip install --no-cache-dir --prefix=/install \
           ${TORCH_INDEX_URL:+--extra-index-url "$TORCH_INDEX_URL"} ".[${extras}]"; \
       fi

# Capa 2 — el código real, con sus dependencias ya resueltas arriba.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps --prefix=/install --force-reinstall .

FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.source="https://github.com/jaisato/normarag" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.description="NormaRAG: RAG normativo con Qdrant híbrido y RAGAS"

# Mismo ARG que en el builder (un ARG no cruza etapas): decide si se instala
# el binario de Tesseract.
ARG EXTRAS="embed-cpu,ratelimit,obs,rerank,s3"

# curl para el HEALTHCHECK. Tesseract (motor OCR de la ingesta local, con el
# idioma español; tesseract-ocr trae además eng y osd como dependencias) solo
# cuando el grupo "ocr" está en EXTRAS: son ~110 MB de binario, modelos de
# idioma y librerías de imagen que la ingesta del BOE no usa. El mismo EXTRAS
# instala arriba pypdfium2 + Pillow, así que un único valor (IMAGE_EXTRAS en
# compose) activa las dos mitades del OCR. Los espacios se quitan antes de
# comparar, como en el builder: con "rerank, ocr" el case no casaba y la imagen
# salía con pypdfium2 pero sin tesseract.
RUN extras="$(printf '%s' "$EXTRAS" | tr -d '[:space:]')" \
    && apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && case ",${extras}," in \
         *,ocr,*) apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-spa ;; \
       esac \
    && rm -rf /var/lib/apt/lists/*

# Usuario no-root.
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --create-home appuser

WORKDIR /app
COPY --from=builder /install /usr/local
# NO se copia src/: el paquete ya está instalado en /usr/local y /app/src no
# está en sys.path, así que solo era peso muerto (y una segunda copia del código
# que podía divergir de la instalada).
COPY --chown=appuser:appgroup ui ./ui
COPY --chown=appuser:appgroup scripts ./scripts
COPY --chown=appuser:appgroup evals ./evals

# /app/data: datos locales. /home/appuser/.cache: modelos descargados (HF y
# FastEmbed); compose lo monta como volumen para que un despliegue (que recrea
# el contenedor) no vuelva a bajar varios GB de modelos en cada arranque.
RUN mkdir -p /app/data /home/appuser/.cache \
    && chown -R appuser:appgroup /app/data /home/appuser/.cache

USER appuser
# NORMARAG_REQUIRE_EXTRAS: en esta imagen, una capacidad activa en la
# configuración cuyo grupo opcional no está instalado es un fallo de arranque.
# FORWARDED_ALLOW_IPS: uvicorn la lee como valor de --forwarded-allow-ips. Antes
# el CMD llevaba "*", que con el puerto publicado permitía a cualquier cliente
# falsear su IP con X-Forwarded-For (y con ella la cuota por IP). Por defecto,
# solo loopback; detrás de Traefik hay que poner la IP o la red del proxy
# (p. ej. FORWARDED_ALLOW_IPS=172.16.0.0/12 en el .env del VPS).
ENV PYTHONUNBUFFERED=1 \
    NORMARAG_REQUIRE_EXTRAS=true \
    FORWARDED_ALLOW_IPS=127.0.0.1 \
    HF_HOME=/home/appuser/.cache/huggingface \
    FASTEMBED_CACHE_PATH=/home/appuser/.cache/fastembed

EXPOSE 8000

# /ready comprueba Qdrant y el registro; /health solo diría que el proceso vive.
# start-period generoso: el arranque en frío carga los modelos de embeddings.
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD curl -fsS http://localhost:8000/ready || exit 1

# --proxy-headers es necesario detrás de Traefik para que la IP del cliente
# llegue correcta (la usa la limitación de tasa); de qué proxies se acepta la
# cabecera lo decide FORWARDED_ALLOW_IPS (arriba), no un "*" fijo aquí.
# --ws none: la API no usa WebSocket, y con el soporte activo uvicorn acepta el
# handshake de cualquier ruta y escribe en su log la ruta con la query
# ("WebSocket /ws?q=..." 403).
CMD ["uvicorn", "normarag.api.app:app", \
     "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--ws", "none"]
