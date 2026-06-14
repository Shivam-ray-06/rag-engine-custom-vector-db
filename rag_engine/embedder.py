from typing import List
from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initializes the sentence transformer model.
        Default model creates 384-dimensional embeddings.
        """
        print(f"Loading embedding model '{model_name}'...")
        self.model = SentenceTransformer(model_name)
        # Verify dimension
        self.dimension = self.model.get_embedding_dimension()
        print(f"Embedding model loaded. Dimension: {self.dimension}")

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generates embeddings for a list of texts.
        Returns a list of float vectors.
        """
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """
        Generates an embedding for a single query.
        """
        embedding = self.model.encode(query, convert_to_numpy=True)
        return embedding.tolist()
