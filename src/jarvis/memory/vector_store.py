"""Optional Chroma-backed vector storage with graceful semantic-search fallback support."""

import logging
from pathlib import Path
from typing import Any, cast

try:
    import chromadb
    from chromadb.api.types import QueryResult
    HAVE_CHROMADB = True
except ImportError:
    HAVE_CHROMADB = False

from jarvis.memory.embedding_service import EmbeddingService
from jarvis.memory.memory_models import AdvancedMemoryRecord

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, persist_dir: Path, embedding_service: EmbeddingService) -> None:
        self.persist_dir = persist_dir
        self.embedding_service = embedding_service
        self._client: Any = None
        self._collection: Any = None
        self.collection_name = "jarvis_memory"

        if not HAVE_CHROMADB:
            logger.warning("chromadb not installed. Semantic search will be disabled.")
            return

        self._init_db()

    def _init_db(self) -> None:
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        
        # We don't pass an embedding function to Chroma; we compute embeddings manually 
        # so we can easily swap embedding providers without coupling to Chroma's abstractions.
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, record: AdvancedMemoryRecord) -> None:
        if not self._collection:
            return

        embedding = self.embedding_service.embed_text(record.content)
        
        metadata = {
            "memory_type": record.memory_type.value,
            "category": record.category,
            "importance_score": record.importance_score,
            "feedback_score": record.feedback_score,
            "created_at": record.created_at.isoformat()
        }
        
        self._collection.upsert(
            ids=[record.id],
            embeddings=[embedding],
            documents=[record.content],
            metadatas=[metadata]
        )

    def delete(self, memory_id: str) -> None:
        if not self._collection:
            return
        
        try:
            self._collection.delete(ids=[memory_id])
        except Exception as e:
            logger.error(f"Error deleting from vector store: {e}")

    def search(
        self, 
        query: str, 
        limit: int = 5, 
        memory_type: str | None = None
    ) -> list[dict[str, Any]]:
        """
        Returns list of matching records with their semantic similarity score.
        Format: [{"id": str, "score": float, "metadata": dict}]
        """
        if not self._collection:
            return []

        query_embedding = self.embedding_service.embed_text(query)
        
        where = None
        if memory_type:
            where = {"memory_type": memory_type}

        results: QueryResult = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=limit,
            where=where,
            include=["metadatas", "distances"]
        )
        
        matches = []
        if results and results["ids"] and len(results["ids"]) > 0:
            ids = results["ids"][0]
            distances = results["distances"][0] if results["distances"] else []
            metadatas = results["metadatas"][0] if results["metadatas"] else []
            
            for i, record_id in enumerate(ids):
                distance = distances[i] if i < len(distances) else 1.0
                # Convert cosine distance to similarity score
                similarity = 1.0 - distance
                
                matches.append({
                    "id": record_id,
                    "score": similarity,
                    "metadata": metadatas[i] if i < len(metadatas) else {}
                })
                
        return matches
