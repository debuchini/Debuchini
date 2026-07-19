import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
import logging

logger = logging.getLogger(__name__)


class KnowledgeManager:
    def __init__(self, config: dict):
        # КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: реальная embedding-функция
        self.ef = OllamaEmbeddingFunction(
            model_name=config.get("embedding_model", "nomic-embed-text"),
            url="http://localhost:11434/api/embeddings"
        )
        self.client = chromadb.PersistentClient(path="./data/vectorstore")
        self.collection = self.client.get_or_create_collection(
            name="geophd_docs",
            embedding_function=self.ef
        )
        self.chunk_size = config.get("chunk_size", 1000)

    async def ingest_text(self, text: str, metadata: dict) -> int:
        chunks = [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]
        ids = [f"{metadata.get('filename', 'doc')}_{i}" for i in range(len(chunks))]
        metadatas = [metadata for _ in chunks]

        self.collection.add(documents=chunks, ids=ids, metadatas=metadatas)
        return len(chunks)

    async def retrieve(self, query: str, top_k: int = 3) -> list:
        try:
            results = self.collection.query(query_texts=[query], n_results=top_k)
            return results.get("documents", [[]])[0]
        except Exception as e:
            logger.error(f"RAG retrieval failed: {e}")
            return []
