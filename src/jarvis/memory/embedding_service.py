import logging
from typing import Any

try:
    from sentence_transformers import SentenceTransformer
    HAVE_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAVE_SENTENCE_TRANSFORMERS = False

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None
        
        if not HAVE_SENTENCE_TRANSFORMERS:
            logger.warning(
                "sentence-transformers not installed. "
                "Vector search will fallback to dummy embeddings unless installed."
            )

    def _get_model(self) -> Any:
        if self._model is None and HAVE_SENTENCE_TRANSFORMERS:
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_text(self, text: str) -> list[float]:
        model = self._get_model()
        if model:
            # sentence-transformers returns numpy arrays, we convert to list of floats for Chroma
            embedding = model.encode(text)
            return embedding.tolist()
        
        # Fallback dummy embedding if library not present (for testing/graceful degradation)
        logger.debug("Returning dummy embedding (sentence-transformers missing)")
        return [0.0] * 384  # MiniLM-L6-v2 dimension

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        if model:
            embeddings = model.encode(texts)
            return [emb.tolist() for emb in embeddings]
        
        return [[0.0] * 384 for _ in texts]
