"""Reranker cross-encoder (BAAI/bge-reranker-v2-m3) con fallback elegante.

El reranker reordena los ~50 candidatos de la fusión RRF y se queda con los 8
mejores. Es opcional en dos niveles:

1. Flag ``rerank_enabled`` en configuración.
2. Si las librerías no están instaladas (grupos ``embed-gpu``), se degrada al
   orden de la fusión sin romper (fallback elegante), avisando por log una vez.

TODO(jairo): segunda etapa de reranking con los vectores ColBERT de BGE-M3 y
fine-tuning del reranker con tripletes minados del corpus (training/).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from normarag.config import Settings

if TYPE_CHECKING:
    from normarag.retrieval.hybrid import RetrievedChunk

logger = logging.getLogger("normarag.retrieval.rerank")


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
            model_name = self._settings.rerank_model
            try:
                # Import lazy (grupo rerank / embed-gpu).
                from sentence_transformers import CrossEncoder

                model = CrossEncoder(model_name, max_length=512)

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

    def rerank(
        self, query: str, chunks: Sequence[RetrievedChunk], top_k: int
    ) -> tuple[list[RetrievedChunk], bool]:
        """Reordena los candidatos. Devuelve (top_k, ¿se aplicó reranking?)."""
        if not self._settings.rerank_enabled or not chunks:
            return list(chunks[:top_k]), False
        self._load()
        if self._predict is None:
            return list(chunks[:top_k]), False

        # El par lleva el artículo y su rúbrica delante del cuerpo: son la señal
        # que distingue un fragmento de otro dentro de la misma norma, y el
        # payload ya no arrastra la cabecera contextual completa (que ocupaba
        # ventana del modelo sin aportar al contraste entre candidatos).
        pairs = [
            (query, self._pair_text(c.payload))
            for c in chunks
        ]
        try:
            scores = self._predict(pairs)
        except Exception:
            # Un fallo de inferencia (OOM de GPU, tensor mal formado) no debe
            # tumbar la búsqueda: se degrada al orden de la fusión.
            logger.warning("Fallo al puntuar con el reranker; se usa el orden RRF", exc_info=True)
            return list(chunks[:top_k]), False
        order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
        reranked = []
        for i in order[:top_k]:
            chunk = chunks[i]
            reranked.append(type(chunk)(id=chunk.id, score=scores[i], payload=chunk.payload))
        return reranked, True

    @staticmethod
    def _pair_text(payload: dict[str, object]) -> str:
        """Texto del pasaje que se compara con la consulta."""
        articulo = str(payload.get("articulo", "")).strip()
        rubrica = str(payload.get("rubrica", "")).strip()
        texto = str(payload.get("texto", ""))
        encabezado = " — ".join(p for p in (articulo, rubrica) if p)
        return f"{encabezado}\n{texto}" if encabezado else texto
