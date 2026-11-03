# NormaRAG — atajos de desarrollo (ejecutar desde WSL2/Linux).
.PHONY: install install-rerank install-ocr up down test lint ingest ingest-local eval demo clean secrets rotate-secrets

DATE ?= $(shell date +%F)
GOLDEN ?= evals/golden.jsonl
INBOX ?= data/inbox

## install: entorno editable con dev + embeddings CPU (sin torch)
## El reranker vive en el grupo "rerank" (arrastra torch): sin él la API degrada
## al orden de la fusión RRF y usa NORMARAG_MIN_SCORE_THRESHOLD_RRF como umbral.
install:
	pip install -e ".[dev,embed-cpu]"

## install-rerank: añade el reranker cross-encoder (descarga torch, ~2 GB)
install-rerank:
	pip install -e ".[dev,embed-cpu,rerank]"

## install-ocr: añade la lectura de PDF e imágenes locales (pypdfium2 + Pillow).
## El motor OCR es el binario del sistema: apt-get install tesseract-ocr tesseract-ocr-spa
install-ocr:
	pip install -e ".[dev,embed-cpu,ocr]"

## secrets: genera un .env con credenciales aleatorias (no sobrescribe uno existente;
## en uno existente, rellena NORMARAG_TELEMETRY_HASH_KEY si falta o esta vacia)
secrets:
	@if [ -f .env ]; then \
	  echo ".env ya existe: no se regenera."; \
	  if grep -q '^QDRANT_API_KEY=' .env && ! grep -q '^NORMARAG_QDRANT_API_KEY=' .env; then \
	    K=$$(grep '^QDRANT_API_KEY=' .env | cut -d= -f2-); \
	    printf 'NORMARAG_QDRANT_API_KEY=%s\n' "$$K" >> .env; \
	    echo "Anadido NORMARAG_QDRANT_API_KEY (lo necesitan los scripts del host)."; \
	  fi; \
	  V=$$(grep '^NORMARAG_TELEMETRY_HASH_KEY=' .env | tail -n 1 | cut -d= -f2- | tr -d "\"' \r"); \
	  if [ -z "$$V" ]; then \
	    K=$$(openssl rand -hex 32); \
	    if grep -q '^NORMARAG_TELEMETRY_HASH_KEY=' .env; then \
	      sed -i "s/^NORMARAG_TELEMETRY_HASH_KEY=.*/NORMARAG_TELEMETRY_HASH_KEY=$$K/" .env; \
	      echo "Rellenada NORMARAG_TELEMETRY_HASH_KEY, que estaba vacia (clave de las huellas de la telemetria)."; \
	    else \
	      printf 'NORMARAG_TELEMETRY_HASH_KEY=%s\n' "$$K" >> .env; \
	      echo "Anadida NORMARAG_TELEMETRY_HASH_KEY (clave de las huellas de la telemetria)."; \
	    fi; \
	  elif [ $${#V} -lt 32 ]; then \
	    echo "AVISO: NORMARAG_TELEMETRY_HASH_KEY tiene $${#V} caracteres; usa al menos 32"; \
	    echo "(openssl rand -hex 32 da 64). Cambiarla cambia las huellas y seudonimos e"; \
	    echo "invalida la cache de respuestas."; \
	  fi; \
	else \
	  { \
	    echo "# Generado por 'make secrets'. NUNCA subas este fichero al repo."; \
	    echo "POSTGRES_PASSWORD=$$(openssl rand -hex 24)"; \
	    echo "REDIS_PASSWORD=$$(openssl rand -hex 24)"; \
	    echo "RUSTFS_ACCESS_KEY=normarag"; \
	    echo "RUSTFS_SECRET_KEY=$$(openssl rand -hex 24)"; \
	    K=$$(openssl rand -hex 24); \
	    echo "QDRANT_API_KEY=$$K"; \
	    echo "# Mismo valor con el prefijo NORMARAG_: compose traduce las"; \
	    echo "# variables de arriba para los contenedores, pero los scripts que"; \
	    echo "# se ejecutan en el host (eval_retrieval.py, eval_generation.py)"; \
	    echo "# leen .env con pydantic-settings, que solo mira NORMARAG_*."; \
	    echo "NORMARAG_QDRANT_API_KEY=$$K"; \
	    echo "NORMARAG_ADMIN_API_KEY=$$(openssl rand -hex 24)"; \
	    echo "# Clave de las huellas y seudonimos de la telemetria (HMAC)."; \
	    echo "NORMARAG_TELEMETRY_HASH_KEY=$$(openssl rand -hex 32)"; \
	  } > .env; \
	  chmod 600 .env; \
	  echo ".env creado con credenciales aleatorias (permisos 600)."; \
	  if docker volume ls -q --filter name=normarag_pg-data | grep -q .; then \
	    echo ""; \
	    echo "AVISO: ya existe el volumen normarag_pg-data."; \
	    echo "POSTGRES_PASSWORD solo se aplica al INICIALIZAR el directorio de"; \
	    echo "datos, asi que la base conserva la contrasena anterior y la API"; \
	    echo "fallara con 'password authentication failed'."; \
	    echo "Ejecuta 'make rotate-secrets' tras levantar el stack."; \
	  fi; \
	fi

## rotate-secrets: aplica a los servicios ya creados las credenciales del .env.
## POSTGRES_PASSWORD solo actua al inicializar su volumen: sobre uno existente
## se cambia dentro de Postgres (ALTER ROLE). Despues, 'docker compose up -d'
## recrea los servicios cuya configuracion cambio: api, worker y scheduler con
## las URL y claves nuevas, y postgres, redis, qdrant y rustfs con las suyas
## (redis, qdrant y rustfs las leen al arrancar). 'docker compose restart' no
## basta: reinicia con el entorno de cuando se creo cada contenedor. Recrea con
## la etiqueta de imagen de la API en marcha (o con IMAGE_TAG, si esta
## definida): en el VPS, 'latest' no es necesariamente lo desplegado.
## Requiere el stack levantado. No destruye datos.
rotate-secrets:
	@test -f .env || { echo "No hay .env: ejecuta 'make secrets' primero."; exit 1; }
	@PW=$$(grep '^POSTGRES_PASSWORD=' .env | cut -d= -f2-); \
	test -n "$$PW" || { echo "POSTGRES_PASSWORD vacio en .env"; exit 1; }; \
	printf "ALTER ROLE normarag WITH PASSWORD :'pw';\n" \
	  | docker compose exec -T postgres psql -U normarag -d normarag -v pw="$$PW" \
	  && echo "Contrasena de Postgres actualizada." \
	  || { echo "Fallo al actualizar Postgres (¿esta levantado?)"; exit 1; }
	@API=$$(docker compose ps -q api | head -n 1); \
	IMG=$$(test -n "$$API" && docker inspect -f '{{.Config.Image}}' "$$API"); \
	TAG=$${IMAGE_TAG:-$${IMG##*:}}; \
	IMAGE_TAG=$${TAG:-latest} docker compose up -d \
	  || { echo "Fallo al recrear los servicios con el .env."; exit 1; }
	@echo "Recreados los servicios cuya configuracion cambio. Comprueba con: curl -s http://localhost:8010/ready"

## up: stack completo (qdrant+postgres+rustfs+redis+api+worker)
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

## ingest-local: PDF e imágenes de INBOX (make ingest-local INBOX=data/inbox).
## Los escaneos pasan por el OCR solo con NORMARAG_OCR_ENABLED=true.
ingest-local:
	python -m normarag.ingestion.run --source local --path $(INBOX)

## eval: métricas de recuperación con umbrales (quality gate; eval.yml lo ejecuta bajo demanda)
eval:
	python scripts/eval_retrieval.py --golden $(GOLDEN)

## demo: stack + interfaz Gradio (perfil ui) en http://localhost:7860
demo:
	docker compose --profile ui up -d --build

## clean: cachés locales de Python/herramientas
clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
