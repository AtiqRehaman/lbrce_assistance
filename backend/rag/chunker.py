"""
Text chunking for RAG
"""
from typing import List, Dict
import re

class TextChunker:
    """Splits documents into manageable chunks"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk_documents(self, documents: List[Dict]) -> List[Dict]:
        """Chunk all documents"""
        chunks = []
        
        for doc in documents:
            doc_chunks = self.chunk_text(doc['content'])
            
            for i, chunk_text in enumerate(doc_chunks):
                chunks.append({
                    'content': chunk_text,
                    'source': doc['source'],
                    'category': doc['category'],
                    'filename': doc['filename'],
                    'chunk_id': f"{doc['source']}_chunk_{i}",
                    'metadata': {
                        'source': doc['source'],
                        'category': doc['category'],
                        'filename': doc['filename'],
                        'chunk_index': i,
                        'total_chunks': len(doc_chunks)
                    }
                })
        
        print(f"Created {len(chunks)} chunks from {len(documents)} documents")
        return chunks
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into chunks with overlap"""
        # Clean text first
        text = re.sub(r'\s+', ' ', text).strip()
        
        if len(text) <= self.chunk_size:
            return [text] if text else []
        
        chunks = []
        start = 0
        
        while start < len(text):
            # Find end of chunk
            end = start + self.chunk_size
            
            if end >= len(text):
                chunks.append(text[start:])
                break
            
            # Try to break at sentence boundary
            for separator in ['. ', '! ', '? ', '\n']:
                last_separator = text.rfind(separator, start, end)
                if last_separator > start + self.chunk_size * 0.5:
                    end = last_separator + 1
                    break
            
            chunks.append(text[start:end].strip())
            start = max(end - self.chunk_overlap, start + 1)
            
            # Avoid infinite loop
            if start <= end:
                start = end + 1
        
        return chunks
