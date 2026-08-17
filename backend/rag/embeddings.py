"""
Embedding generation using Sentence Transformers
"""
from typing import List
import numpy as np

class EmbeddingGenerator:
    """Generates embeddings for text"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        print(f"Loading embedding model: {model_name}")
        
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
        except ImportError:
            print("Warning: sentence-transformers not available. Using fallback.")
            self.model = None
            self.dimension = 384  # Default dimension
        
        print(f"Embedding dimension: {self.dimension}")
    
    def generate_embeddings(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Generate embeddings for texts"""
        if self.model is None:
            # Fallback to simple hashing
            return self._fallback_embeddings(texts)
        
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(batch, show_progress_bar=True)
            embeddings.extend(batch_embeddings)
        
        return np.array(embeddings, dtype=np.float32)
    
    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query"""
        if self.model is None:
            return self._fallback_embedding(query)
        
        return self.model.encode([query])[0].astype(np.float32)
    
    def _fallback_embeddings(self, texts: List[str]) -> np.ndarray:
        """Fallback embedding using TF-IDF-like approach"""
        embeddings = []
        for text in texts:
            embeddings.append(self._fallback_embedding(text))
        return np.array(embeddings, dtype=np.float32)
    
    def _fallback_embedding(self, text: str) -> np.ndarray:
        """Simple bag-of-words embedding"""
        # Create a simple hash-based embedding
        embedding = np.zeros(self.dimension, dtype=np.float32)
        words = text.lower().split()
        
        for word in words:
            # Simple hash function
            hash_value = hash(word) % self.dimension
            embedding[hash_value] += 1
        
        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
