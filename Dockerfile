# syntax=docker/dockerfile:1
# ============================================================================
# NormaRAG — imagen multi-stage, usuario no-root.
# Stage builder: instala el paquete y sus dependencias en un prefix aislado.
# Stage runtime: imagen slim con solo lo necesario para ejecutar.
# ARG EXTRAS permite añadir grupos opcionales (embed-cpu para la API/worker,
# ui para el servicio Gradio).
# ============================================================================

FROM python:3.12-slim AS builder

WORKDIR /build
ARG EXTRAS=""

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
    && if [ -n "$EXTRAS" ]; then \
         pip install --no-cache-dir --prefix=/install ".[${EXTRAS}]"; \
       fi

# Capa 2 — el código real, con sus dependencias ya resueltas arriba.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps --prefix=/install --force-reinstall .

FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.source="https://github.com/jairosarabia/normarag" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.description="NormaRAG: RAG normativo con Qdrant híbrido y RAGAS"

# curl para el HEALTHCHECK.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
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

RUN mkdir -p /app/data && chown -R appuser:appgroup /app/data

USER appuser
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

# /ready comprueba Qdrant y el registro; /health solo diría que el proceso vive.
# start-period generoso: el arranque en frío carga los modelos de embeddings.
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD curl -fsS http://localhost:8000/ready || exit 1

# --proxy-headers es necesario detrás de Traefik para que la IP del cliente
# llegue correcta (la usa la limitación de tasa).
CMD ["uvicorn", "normarag.api.app:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--forwarded-allow-ips", "*"]
