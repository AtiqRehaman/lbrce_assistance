"""
Vector index management using FAISS
"""
import os
import pickle
from typing import List, Dict, Optional
import numpy as np

class VectorIndex:
    """Manages vector index for RAG"""
    
    def __init__(self, index_path: str, metadata_path: str):
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.index = None
        self.metadata = []
        
        # Try to load existing index
        self.load()
    
    def build_index(self, embeddings: np.ndarray, metadata: List[Dict]):
        """Build FAISS index from embeddings"""
        try:
            import faiss
            
            dimension = embeddings.shape[1]
            
            # Use L2 normalized index for cosine similarity
            self.index = faiss.IndexFlatIP(dimension)
            
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)
            self.index.add(embeddings)
            
            self.metadata = metadata
            
            # Save to disk
            self.save()
            print(f"Built index with {self.index.ntotal} vectors")
            
        except ImportError:
            print("Warning: FAISS not available. Using numpy fallback.")
            self.embeddings = embeddings
            self.metadata = metadata
            self.index = None
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict]:
        """Search for similar vectors"""
        if self.index is not None:
            return self._search_faiss(query_embedding, k)
        else:
            return self._search_numpy(query_embedding, k)
    
    def _search_faiss(self, query_embedding: np.ndarray, k: int) -> List[Dict]:
        """Search using FAISS"""
        import faiss
        
        # Normalize query
        faiss.normalize_L2(query_embedding.reshape(1, -1))
        
        # Search
        scores, indices = self.index.search(query_embedding.reshape(1, -1), k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx < len(self.metadata):
                results.append({
                    'score': float(score),
                    'metadata': self.metadata[idx]
                })
        
        return results
    
    def _search_numpy(self, query_embedding: np.ndarray, k: int) -> List[Dict]:
        """Search using numpy (fallback)"""
        # Normalize
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        embeddings_norm = self.embeddings / np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        
        # Compute similarities
        similarities = np.dot(embeddings_norm, query_norm)
        
        # Get top k
        top_indices = np.argsort(similarities)[-k:][::-1]
        
        results = []
        for idx in top_indices:
            if idx < len(self.metadata):
                results.append({
                    'score': float(similarities[idx]),
                    'metadata': self.metadata[idx]
                })
        
        return results
    
    def save(self):
        """Save index and metadata to disk"""
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        
        if self.index is not None:
            import faiss
            faiss.write_index(self.index, self.index_path)
        
        with open(self.metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        
        print(f"Saved index to {self.index_path}")
    
    def load(self) -> bool:
        """Load index and metadata from disk"""
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            try:
                import faiss
                self.index = faiss.read_index(self.index_path)
                
                with open(self.metadata_path, 'rb') as f:
                    self.metadata = pickle.load(f)
                
                print(f"Loaded index with {self.index.ntotal} vectors")
                return True
            except:
                pass
        
        return False
