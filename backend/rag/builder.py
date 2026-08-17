"""
RAG System Builder
"""
from pathlib import Path
import config
from rag.loader import DocumentLoader
from rag.chunker import TextChunker
from rag.embeddings import EmbeddingGenerator
from rag.index import VectorIndex

def build_rag_system():
    """Build complete RAG system from knowledge base"""
    print("=" * 60)
    print("Building RAG System")
    print("=" * 60)
    
    # 1. Load documents
    print("\n[1/4] Loading documents...")
    loader = DocumentLoader(config.KNOWLEDGE_BASE_PATH)
    documents = loader.load_all_documents()
    
    if not documents:
        print("No documents found in knowledge base!")
        return None, None
    
    # Clean documents
    cleaned_docs = []
    for doc in documents:
        doc['content'] = loader.clean_text(doc['content'])
        cleaned_docs.append(doc)
    
    # 2. Chunk documents
    print("\n[2/4] Chunking documents...")
    chunker = TextChunker(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = chunker.chunk_documents(cleaned_docs)
    
    # 3. Generate embeddings
    print("\n[3/4] Generating embeddings...")
    embedding_gen = EmbeddingGenerator(config.EMBEDDING_MODEL)
    
    texts = [chunk['content'] for chunk in chunks]
    metadata = [
        {
            'content': chunk['content'],
            'source': chunk['source'],
            'category': chunk['category'],
            'filename': chunk['filename'],
            'chunk_id': chunk['chunk_id']
        }
        for chunk in chunks
    ]
    
    embeddings = embedding_gen.generate_embeddings(texts)
    
    # 4. Build vector index
    print("\n[4/4] Building vector index...")
    vector_index = VectorIndex(
        index_path=str(config.RAG_INDEX_PATH / "faiss_index.bin"),
        metadata_path=str(config.RAG_INDEX_PATH / "metadata.pkl")
    )
    vector_index.build_index(embeddings, metadata)
    
    print("\n" + "=" * 60)
    print("RAG System built successfully!")
    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print("=" * 60)
    
    return embedding_gen, vector_index

if __name__ == "__main__":
    build_rag_system()
