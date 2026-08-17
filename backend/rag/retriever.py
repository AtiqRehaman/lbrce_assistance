"""
RAG Retriever combining embeddings and vector search
"""
from typing import List, Dict
import config

class RAGRetriever:
    """Retrieves relevant context for queries"""
    
    def __init__(self, embedding_generator, vector_index):
        self.embedding_generator = embedding_generator
        self.vector_index = vector_index
    
    def retrieve(self, query: str, top_k: int = None) -> List[Dict]:
        """Retrieve relevant chunks for query"""
        if top_k is None:
            top_k = config.RAG_TOP_K
        
        # Generate query embedding
        query_embedding = self.embedding_generator.encode_query(query)
        
        # Search vector index
        results = self.vector_index.search(query_embedding, k=top_k)
        
        # Filter by similarity threshold
        filtered_results = [
            r for r in results 
            if r['score'] > config.RAG_SIMILARITY_THRESHOLD
        ]
        
        return filtered_results if filtered_results else results[:2]
    
    def format_context(self, results: List[Dict]) -> str:
        """Format retrieved chunks as context for LLM"""
        context_parts = []
        
        for i, result in enumerate(results, 1):
            source = result['metadata'].get('source', 'Unknown')
            category = result['metadata'].get('category', 'General')
            content = result['metadata'].get('content', '')
            
            context_parts.append(
                f"[Document {i}]\n"
                f"Source: {source}\n"
                f"Category: {category}\n"
                f"Content: {content}\n"
            )
        
        return "\n".join(context_parts)
