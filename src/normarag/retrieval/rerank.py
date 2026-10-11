"""Reranker cross-encoder (BAAI/bge-reranker-v2-m3) con fallback elegante.

El reranker reordena los candidatos de la fusión RRF y se queda con los mejores.
Es opcional en dos niveles:

1. Flag ``rerank_enabled`` en configuración.
2. Si las librerías no están instaladas (grupo ``rerank``) o el modelo no carga,
   se degrada al orden de la fusión sin romper (fallback elegante).

Cuatro cosas que un cross-encoder ingenuo hace mal y aquí están resueltas:

* **Escala de los scores.** Un umbral como ``min_score_threshold`` solo significa
  algo si los scores viven en un rango conocido. Según la librería y el modelo,
  ``predict`` devuelve probabilidades en [0, 1] o logits sin acotar; se normaliza
  explícitamente para que el umbral no dependa de qué haya instalado.
* **Tamaño del lote.** Puntuar 50 pares de golpe es un pico de memoria evitable y
  no deja margen para acotar la latencia: se procesa por sublotes.
* **Truncado del pasaje.** El modelo trunca por su cuenta a ``max_length`` y se
  come la cola del artículo. Se recorta antes, de forma controlada, conservando
  el encabezado (artículo y rúbrica), que es la señal que distingue fragmentos de
  la misma norma.
* **Concurrencia.** Es CPU-bound y el retriever es un singleton compartido por el
  threadpool: sin acotar, N peticiones simultáneas compiten por los mismos
  núcleos y todas se degradan.

TODO(jairo): segunda etapa de reranking con los vectores ColBERT de BGE-M3.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from normarag import privacy
from normarag.config import Settings

if TYPE_CHECKING:
    from normarag.retrieval.hybrid import RetrievedChunk

logger = logging.getLogger("normarag.retrieval.rerank")

#: Aproximación de caracteres por token para el tokenizador XLM-R en español.
#: Conservadora a propósito: pasarse de largo solo hace que el modelo trunque,
#: que es justo lo que se quiere evitar.
_CHARS_PER_TOKEN = 3.0


def _sigmoid(x: float) -> float:
    """Sigmoide numéricamente estable (evita overflow con logits grandes)."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def normalize_scores(scores: Sequence[float], mode: str = "auto") -> list[float]:
    """Lleva los scores a [0, 1] para que el umbral de evidencia sea comparable.

    Args:
        scores: puntuaciones tal y como las devuelve el modelo.
        mode: ``auto`` aplica la sigmoide solo si algún valor se sale de [0, 1]
            (que es la señal de que son logits); ``sigmoid`` la aplica siempre;
            ``none`` los deja intactos.

    El modo ``auto`` es el que hace que ``NORMARAG_MIN_SCORE_THRESHOLD`` signifique
    lo mismo con sentence-transformers (que suele aplicar sigmoide cuando el
    modelo tiene una sola etiqueta), con FlagEmbedding (``normalize=True``) y con
    un modelo de varias etiquetas que devolvería logits sin acotar.
    """
    valores = [float(s) for s in scores]
    if mode == "none" or not valores:
        return valores
    if mode == "sigmoid":
        return [_sigmoid(v) for v in valores]
    fuera_de_rango = any(v < 0.0 or v > 1.0 for v in valores)
    return [_sigmoid(v) for v in valores] if fuera_de_rango else valores


class CrossEncoderReranker:
    """Reranker perezoso: no carga ningún modelo hasta la primera llamada."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._predict: Callable[[list[tuple[str, str]]], list[float]] | None = None
        self._unavailable = False
        # El retriever es un singleton compartido por los hilos del threadpool:
        # sin cerrojo, dos búsquedas concurrentes en frío cargaban el modelo dos
        # veces (cientos de MB por duplicado).
        self._lock = threading.Lock()
        # Acota cuántas peticiones puntúan a la vez. El cross-encoder satura la
        # CPU: dejar entrar los 40 hilos del threadpool no acelera nada y
        # multiplica la latencia de todas.
        self._slots = threading.Semaphore(max(1, settings.rerank_max_concurrency))

    def _load(self) -> None:
        """Intenta cargar sentence-transformers y, si no, FlagEmbedding.

        Se capturan **todas** las excepciones, no solo ``ImportError``. La
        librería puede estar instalada y aun así fallar la carga: descarga del
        modelo sin red ni caché de Hugging Face, disco lleno, CUDA que no
        inicializa... Nada de eso es un ``ImportError``, así que antes la
        excepción subía y *todas* las búsquedas devolvían 500 — justo lo
        contrario del "fallback elegante" que documentan el README y el ADR.
        """
        if self._predict is not None or self._unavailable:
            return
        with self._lock:
            if self._predict is not None or self._unavailable:
                return
            # Los dos avisos de abajo llevan la traza original (exc_info) a
            # propósito: cargar el modelo no toca datos de usuario (su nombre es
            # configuración) y el mensaje (sin red ni caché de Hugging Face,
            # disco lleno, CUDA) es lo que el operador necesita. Es la única
            # excepción de tests/test_privacy_lint.py.
            model_name = self._settings.rerank_model
            max_length = self._settings.rerank_max_length
            try:
                # Import lazy (grupo rerank / embed-gpu).
                from sentence_transformers import CrossEncoder

                model = CrossEncoder(model_name, max_length=max_length)

                def _predict(pairs: list[tuple[str, str]]) -> list[float]:
                    return [float(s) for s in model.predict(pairs)]

                self._predict = _predict
                logger.info("Reranker cargado con sentence-transformers: %s", model_name)
                return
            except ImportError:
                pass
            except Exception:
                logger.warning(
                    "sentence-transformers está instalado pero el reranker '%s' no cargó; "
                    "se intenta con FlagEmbedding",
                    model_name,
                    exc_info=True,
                )
            try:
                # Alternativa: FlagEmbedding (mismo modelo, normaliza a [0, 1]).
                from FlagEmbedding import FlagReranker

                flag_model = FlagReranker(model_name, use_fp16=True)

                def _predict_flag(pairs: list[tuple[str, str]]) -> list[float]:
                    scores = flag_model.compute_score([list(p) for p in pairs], normalize=True)
                    if isinstance(scores, float):
                        scores = [scores]
                    return [float(s) for s in scores]

                self._predict = _predict_flag
                logger.info("Reranker cargado con FlagEmbedding: %s", model_name)
                return
            except ImportError:
                self._unavailable = True
                logger.warning(
                    "Reranker no disponible (instala el grupo 'rerank'); "
                    "se usará el orden de la fusión RRF (fallback elegante)"
                )
            except Exception:
                self._unavailable = True
                logger.warning(
                    "El reranker '%s' no se pudo cargar; se usará el orden de la fusión "
                    "RRF (fallback elegante)",
                    model_name,
                    exc_info=True,
                )

    def warmup(self) -> None:
        """Carga el modelo ahora (arranque con ``NORMARAG_PRELOAD_MODELS``).

        Si no está disponible no falla: deja el fallback preparado, igual que
        haría la primera búsqueda.
        """
        self._load()

    def _pair_text(self, payload: dict[str, object]) -> str:
        """Texto del pasaje que se compara con la consulta.

        El encabezado va delante porque es lo que distingue un fragmento de
        otro, y se recorta el cuerpo —no el encabezado— cuando el par no cabe en
        la ventana del modelo. Dejar que trunque el tokenizador significaba
        perder el final del artículo sin control y, en pasajes largos, empujar
        el encabezado fuera de la ventana.

        Lleva **tres** señales, y las tres están medidas:

        * ``titulo_norma``: la identidad de la norma. Al quitarla (primera
          versión del par compacto), el MRR de las consultas léxicas —"Ley
          39/2015 artículo 21"— cayó de 1,000 a 0,875: sin el título, el
          cross-encoder no puede confirmar que el pasaje pertenece a la norma
          citada. La misma lección que en la rama BM25: la identidad de la
          norma es señal, no ruido.
        * ``articulo — rúbrica``: lo que distingue fragmentos dentro de la norma.
        * el cuerpo, recortado al presupuesto restante.
        """
        articulo = str(payload.get("articulo", "")).strip()
        rubrica = str(payload.get("rubrica", "")).strip()
        titulo = str(payload.get("titulo_norma", "")).strip()
        texto = str(payload.get("texto", ""))
        etiqueta = " — ".join(p for p in (articulo, rubrica) if p)
        encabezado = ". ".join(p for p in (titulo, etiqueta) if p)

        presupuesto = int(self._settings.rerank_max_length * _CHARS_PER_TOKEN)
        if encabezado:
            disponible = max(0, presupuesto - len(encabezado) - 1)
            return f"{encabezado}\n{texto[:disponible]}"
        return texto[:presupuesto]

    def _score_all(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Puntúa por sublotes y normaliza el resultado."""
        assert self._predict is not None  # garantizado por el llamante
        tamano = max(1, self._settings.rerank_batch_size)
        crudos: list[float] = []
        for inicio in range(0, len(pairs), tamano):
            crudos.extend(self._predict(pairs[inicio : inicio + tamano]))
        return normalize_scores(crudos, self._settings.rerank_score_normalization)

    def rerank(
        self, query: str, chunks: Sequence[RetrievedChunk], top_k: int
    ) -> tuple[list[RetrievedChunk], bool]:
        """Reordena los candidatos. Devuelve (top_k, ¿se aplicó reranking?)."""
        if not self._settings.rerank_enabled or not chunks:
            return list(chunks[:top_k]), False
        self._load()
        if self._predict is None:
            return list(chunks[:top_k]), False

        # Acota cuántos candidatos llegan al modelo: es el parámetro que fija el
        # techo de latencia, porque el coste del cross-encoder es lineal en ellos.
        candidatos = list(chunks[: max(top_k, self._settings.rerank_candidates)])
        pairs = [(query, self._pair_text(c.payload)) for c in candidatos]
        try:
            with self._slots:
                scores = self._score_all(pairs)
        except Exception as exc:  # noqa: BLE001 - se degrada al orden de la fusión
            # Un fallo de inferencia (OOM de GPU, tensor mal formado) no debe
            # tumbar la búsqueda: se degrada al orden de la fusión. Su mensaje
            # puede llevar los pares (consulta y pasajes): la traza va saneada.
            privacy.log_exception(
                logger,
                "Fallo al puntuar con el reranker; se usa el orden RRF",
                exc,
                level=logging.WARNING,
                secrets=[query, *(texto for _, texto in pairs)],
            )
            return list(chunks[:top_k]), False

        peso = self._settings.rerank_rrf_blend
        if peso > 0:
            # Mezcla con la señal de la fusión: el cross-encoder ve cada pasaje
            # aislado, mientras que el rango RRF resume el acuerdo entre la rama
            # densa y la léxica. Conservar algo de esa señal amortigua los fallos
            # puntuales del reranker. Se usa el rango, no el score bruto de RRF,
            # porque el rango es comparable entre consultas y el score no.
            n = len(candidatos)
            scores = [
                (1.0 - peso) * s + peso * (1.0 - i / n) for i, s in enumerate(scores)
            ]

        order = sorted(range(len(candidatos)), key=lambda i: scores[i], reverse=True)
        reranked = []
        for i in order[:top_k]:
            chunk = candidatos[i]
            reranked.append(type(chunk)(id=chunk.id, score=scores[i], payload=chunk.payload))
        return reranked, True
