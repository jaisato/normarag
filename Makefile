# NormaRAG — atajos de desarrollo (ejecutar desde WSL2/Linux).
.PHONY: install install-rerank up down test lint ingest eval demo clean secrets

DATE ?= $(shell date +%F)
GOLDEN ?= evals/golden.jsonl

## install: entorno editable con dev + embeddings CPU (sin torch)
## El reranker vive en el grupo "rerank" (arrastra torch): sin él la API degrada
## al orden de la fusión RRF y usa NORMARAG_MIN_SCORE_THRESHOLD_RRF como umbral.
install:
	pip install -e ".[dev,embed-cpu]"

## install-rerank: añade el reranker cross-encoder (descarga torch, ~2 GB)
install-rerank:
	pip install -e ".[dev,embed-cpu,rerank]"

## secrets: genera un .env con credenciales aleatorias (no sobrescribe uno existente)
secrets:
	@if [ -f .env ]; then \
	  echo ".env ya existe: no se toca. Bórralo si quieres regenerarlo."; \
	else \
	  { \
	    echo "# Generado por 'make secrets'. NUNCA subas este fichero al repo."; \
	    echo "POSTGRES_PASSWORD=$$(openssl rand -hex 24)"; \
	    echo "REDIS_PASSWORD=$$(openssl rand -hex 24)"; \
	    echo "MINIO_ROOT_PASSWORD=$$(openssl rand -hex 24)"; \
	    echo "QDRANT_API_KEY=$$(openssl rand -hex 24)"; \
	    echo "NORMARAG_ADMIN_API_KEY=$$(openssl rand -hex 24)"; \
	  } > .env; \
	  chmod 600 .env; \
	  echo ".env creado con credenciales aleatorias (permisos 600)."; \
	fi

## up: stack completo (qdrant+postgres+minio+redis+api+worker)
up: secrets
	docker compose up -d --build

## down: parar el stack (conserva volúmenes)
down:
	docker compose down

## test: suite de tests (sin red, sin GPU)
test:
	pytest -q

## lint: ruff estricto + mypy informativo (no bloquea)
lint:
	ruff check src tests scripts training
	-mypy src

## ingest: ingesta del BOE del día DATE (make ingest DATE=2026-07-30)
ingest:
	python -m normarag.ingestion.run --date $(DATE) --source boe

## eval: métricas de recuperación con umbrales (gate de CI)
eval:
	python scripts/eval_retrieval.py --golden $(GOLDEN)

## demo: stack + interfaz Gradio (perfil ui) en http://localhost:7860
demo:
	docker compose --profile ui up -d --build

## clean: cachés locales de Python/herramientas
clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
