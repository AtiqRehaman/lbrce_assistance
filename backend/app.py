"""
Main FastAPI application for College AI Assistant
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, List, AsyncGenerator
import json
import config
from llm.model import GLMModel
from rag.retriever import RAGRetriever
from rag.embeddings import EmbeddingGenerator
from rag.index import VectorIndex
from memory.conversation import ConversationMemory
from website.navigator import WebsiteNavigator

# Initialize FastAPI
app = FastAPI(title="College AI Assistant")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
llm_model = GLMModel()
conversation_memory = ConversationMemory()

# Initialize RAG
try:
    embedding_gen = EmbeddingGenerator(config.EMBEDDING_MODEL)
    vector_index = VectorIndex(
        index_path=str(config.RAG_INDEX_PATH / "faiss_index.bin"),
        metadata_path=str(config.RAG_INDEX_PATH / "metadata.pkl")
    )
    rag_retriever = RAGRetriever(embedding_gen, vector_index)
    rag_available = True
except Exception as e:
    print(f"RAG initialization failed: {e}")
    rag_available = False

# Initialize website navigator
website_navigator = WebsiteNavigator()

class ChatController:
    """Controls chat flow between components"""
    
    def __init__(self):
        self.llm = llm_model
        self.memory = conversation_memory
        self.rag = rag_retriever if rag_available else None
        self.website = website_navigator
    
    def build_prompt(
        self,
        query: str,
        session_id: str,
        use_rag: bool = True,
        use_website: bool = False
    ) -> tuple:
        """Build prompt with context"""
        context_parts = []
        sources = []
        links = []
        
        # Get conversation context
        conversation_context = self.memory.get_context(session_id)
        if conversation_context:
            context_parts.append(f"Conversation Context:\n{conversation_context}")
        
        # Get RAG context
        if use_rag and self.rag:
            rag_results = self.rag.retrieve(query)
            if rag_results:
                rag_context = self.rag.format_context(rag_results)
                context_parts.append(f"College Information:\n{rag_context}")
                
                for result in rag_results:
                    sources.append({
                        'title': result['metadata'].get('source', 'Unknown'),
                        'type': 'document',
                        'category': result['metadata'].get('category', '')
                    })
        
        # Get website context
        if use_website:
            website_results = self.website.search_pages(query)
            if website_results:
                website_context = "Relevant Website Pages:\n"
                for page in website_results:
                    website_context += f"- {page['title']}: {page['url']}\n"
                    links.append({
                        'title': page['title'],
                        'url': page['url']
                    })
                context_parts.append(website_context)
        
        # Build final prompt
        system_prompt = config.SYSTEM_PROMPT
        
        if context_parts:
            context_text = "\n\n".join(context_parts)
            prompt = f"{system_prompt}\n\n{context_text}\n\nUser Question: {query}\n\nAssistant:"
        else:
            prompt = f"{system_prompt}\n\nUser Question: {query}\n\nAssistant:"
        
        return prompt, sources, links
    
    async def stream_chat(self, request) -> AsyncGenerator[str, None]:
        """Stream chat response"""
        from api.chat import ChatRequest
        
        # Build prompt
        prompt, sources, links = self.build_prompt(
            request.message,
            request.session_id,
            request.use_rag,
            request.use_website
        )
        
        # Add user message to memory
        self.memory.add_message(request.session_id, 'user', request.message)
        
        # Prepare response metadata
        metadata = {
            'session_id': request.session_id,
            'sources': sources,
            'links': links
        }
        
        # Send metadata first
        yield f"data: {json.dumps({'type': 'metadata', 'data': metadata})}\n\n"
        
        # Stream LLM response
        full_response = ""
        try:
            for chunk in self.llm.generate(prompt, stream=True):
                full_response += chunk
                yield f"data: {json.dumps({'type': 'chunk', 'content': chunk})}\n\n"
            
            # Add assistant response to memory
            self.memory.add_message(request.session_id, 'assistant', full_response)
            
            # Send completion signal
            yield f"data: {json.dumps({'type': 'complete'})}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
    
    async def chat(self, request):
        """Non-streaming chat"""
        from api.chat import ChatRequest, ChatResponse
        
        # Build prompt
        prompt, sources, links = self.build_prompt(
            request.message,
            request.session_id,
            request.use_rag,
            request.use_website
        )
        
        # Add user message to memory
        self.memory.add_message(request.session_id, 'user', request.message)
        
        # Generate response
        response_text = self.llm.generate_complete(prompt)
        
        # Add assistant response to memory
        self.memory.add_message(request.session_id, 'assistant', response_text)
        
        return ChatResponse(
            response=response_text,
            session_id=request.session_id,
            sources=sources,
            links=links
        )

# Initialize chat controller
chat_controller = ChatController()

# Include API routes
from api.chat import router as chat_router
app.include_router(chat_router, prefix="/api")

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "College AI Assistant",
        "version": "1.0.0",
        "status": "running",
        "rag_available": rag_available
    }

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    website_navigator.close()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=config.API_HOST,
        port=config.API_PORT,
        log_level="info"
    )
