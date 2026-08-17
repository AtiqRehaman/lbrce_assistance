"""
Test RAG system functionality
"""
import sys
sys.path.append('../backend')

from rag.retriever import RAGRetriever
from rag.embeddings import EmbeddingGenerator
from rag.index import VectorIndex
import config

def test_rag_system():
    """Test RAG retrieval"""
    print("Testing RAG System...")
    
    # Initialize components
    embedding_gen = EmbeddingGenerator(config.EMBEDDING_MODEL)
    vector_index = VectorIndex(
        index_path=str(config.RAG_INDEX_PATH / "faiss_index.bin"),
        metadata_path=str(config.RAG_INDEX_PATH / "metadata.pkl")
    )
    retriever = RAGRetriever(embedding_gen, vector_index)
    
    # Test queries
    test_queries = [
        "What courses are offered?",
        "Tell me about hostel facilities",
        "Admission process",
        "Contact information",
        "Scholarship details"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        results = retriever.retrieve(query)
        
        if results:
            print(f"Found {len(results)} relevant chunks:")
            for i, result in enumerate(results, 1):
                source = result['metadata'].get('source', 'Unknown')
                score = result['score']
                print(f"  {i}. {source} (score: {score:.3f})")
        else:
            print("No relevant results found")
    
    print("\nRAG System Test Complete!")

if __name__ == "__main__":
    test_rag_system()
