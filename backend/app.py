# ============================================
# College AI Assistant - Main Application
# ============================================

import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"

import sys
sys.path.insert(0, "/content/college-ai-assistant/backend")

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import threading
import subprocess
import time
import re
import json
from typing import Optional, List, Dict
import uuid

from llama_cpp import Llama
from rag.loader import DocumentLoader
from rag.chunker import TextChunker
from rag.embeddings import EmbeddingGenerator
from rag.index import VectorIndex
from rag.retriever import RAGRetriever
from memory.conversation import ConversationMemory

# ── App ────────────────────────────────────────────────────
app = FastAPI(title="College AI Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request Models ─────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    use_rag: bool = True
    use_website: bool = False
    stream: bool = False
    top_k: int = 5

class ChatResponse(BaseModel):
    response: str
    session_id: str
    sources: List[Dict] = []
    links: List[Dict] = []

# ── Configuration ──────────────────────────────────────────
SYSTEM_PROMPT = """You are a helpful college information assistant. 
Use the provided college information to answer questions accurately.
If information is not available in the provided context, say so clearly.
Do not make up or hallucinate college-specific information.
When providing website links, ensure they are from the provided context.
Be helpful, concise, and accurate in your responses."""

# ── Load LLM ───────────────────────────────────────────────
print("=" * 60)
print("[1/4] Loading LLM...")
print("=" * 60)

# Try multiple model paths
model_paths = [
    "/content/college-ai-assistant/backend/models/glm-4-9b-chat.Q4_K_M.gguf",
    "/content/models/glm-4-9b-chat.Q4_K_M.gguf",
    "/content/glm-4-9b-chat-Q4_K_M.gguf",
    "backend/models/glm-4-9b-chat.Q4_K_M.gguf",
    "models/glm-4-9b-chat.Q4_K_M.gguf"
]

model_path = None
for path in model_paths:
    if os.path.exists(path):
        model_path = path
        break

if not model_path:
    raise FileNotFoundError(
        "GLM model not found! Please ensure the model is downloaded."
    )

print(f"Loading model from: {model_path}")

llm = Llama(
    model_path=model_path,
    n_gpu_layers=-1,  # Use all GPU layers
    n_ctx=8192,
    n_batch=512,
    verbose=False,
)
print("      LLM loaded ✓")

# ── Init RAG ───────────────────────────────────────────────
print("\n[2/4] Initializing RAG components...")

conversation_memory = ConversationMemory()

# Try to initialize RAG
rag_available = False
rag_retriever = None

try:
    # Initialize embedding generator
    embedding_gen = EmbeddingGenerator("all-MiniLM-L6-v2")
    
    # Initialize vector index
    vector_index = VectorIndex(
        index_path="backend/rag_index/faiss_index.bin",
        metadata_path="backend/rag_index/metadata.pkl"
    )
    
    # Initialize retriever
    rag_retriever = RAGRetriever(embedding_gen, vector_index)
    
    rag_available = True
    print("      RAG ready ✓")
except Exception as e:
    print(f"      ⚠️ RAG initialization failed: {e}")
    print("      Running without RAG (baseline mode)")

# ── Helper Functions ───────────────────────────────────────
def build_prompt(query: str, session_id: str, use_rag: bool = True, top_k: int = 5):
    """Build prompt with context"""
    context_parts = []
    sources = []
    links = []
    
    # Get conversation context
    conversation_context = conversation_memory.get_context(session_id)
    if conversation_context:
        context_parts.append(f"Conversation Context:\n{conversation_context}")
    
    # Get RAG context
    if use_rag and rag_available and rag_retriever:
        try:
            rag_results = rag_retriever.retrieve(query, top_k=top_k)
            if rag_results:
                rag_context = rag_retriever.format_context(rag_results)
                context_parts.append(f"College Information:\n{rag_context}")
                
                for result in rag_results:
                    sources.append({
                        'title': result['metadata'].get('source', 'Unknown'),
                        'type': 'document',
                        'category': result['metadata'].get('category', '')
                    })
        except Exception as e:
            print(f"      ⚠️ RAG retrieval failed: {e}")
    
    # Build final prompt
    if context_parts:
        context_text = "\n\n".join(context_parts)
        prompt = f"{SYSTEM_PROMPT}\n\n{context_text}\n\nUser Question: {query}\n\nAssistant:"
    else:
        prompt = f"{SYSTEM_PROMPT}\n\nUser Question: {query}\n\nAssistant:"
    
    return prompt, sources, links

# ── Routes ─────────────────────────────────────────────────
@app.get("/")
async def root():
    return {
        "service": "College AI Assistant",
        "status": "running",
        "rag_available": rag_available,
        "model": model_path
    }

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "rag_available": rag_available,
        "model_loaded": llm is not None
    }

@app.get("/api/health")
async def api_health():
    return {
        "status": "healthy",
        "service": "college-ai-assistant",
        "rag_available": rag_available
    }

@app.post("/api/chat")
async def chat(req: ChatRequest):
    """Chat endpoint - supports both streaming and non-streaming"""
    
    # Generate session ID if not provided
    if not req.session_id:
        req.session_id = str(uuid.uuid4())
    
    # Build prompt
    prompt, sources, links = build_prompt(
        req.message,
        req.session_id,
        req.use_rag,
        req.top_k
    )
    
    # Add user message to memory
    conversation_memory.add_message(req.session_id, 'user', req.message)
    
    # Handle streaming vs non-streaming
    if req.stream:
        def event_stream():
            """Stream response tokens"""
            full_response = ""
            
            # Send metadata first
            metadata = {
                'session_id': req.session_id,
                'sources': sources,
                'links': links
            }
            yield f"data: {json.dumps({'type': 'metadata', 'data': metadata})}\n\n"
            
            try:
                # Stream LLM response
                stream = llm(
                    prompt,
                    max_tokens=512,
                    temperature=0.7,
                    top_p=0.9,
                    stream=True,
                    echo=False
                )
                
                for chunk in stream:
                    text = chunk['choices'][0]['text']
                    if text:
                        full_response += text
                        # Escape for SSE
                        safe = text.replace("\\", "\\\\").replace("\n", "\\n")
                        yield f"data: {json.dumps({'type': 'chunk', 'content': safe})}\n\n"
                
                # Add assistant response to memory
                conversation_memory.add_message(req.session_id, 'assistant', full_response)
                
                # Send completion signal
                yield f"data: {json.dumps({'type': 'complete'})}\n\n"
                
            except Exception as e:
                error_msg = str(e).replace("\\", "\\\\").replace("\n", "\\n")
                yield f"data: {json.dumps({'type': 'error', 'error': error_msg})}\n\n"
        
        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
                "Access-Control-Allow-Origin": "*",
            }
        )
    else:
        # Non-streaming response
        try:
            response = llm(
                prompt,
                max_tokens=512,
                temperature=0.7,
                top_p=0.9,
                stream=False,
                echo=False
            )
            
            response_text = response['choices'][0]['text']
            
            # Add assistant response to memory
            conversation_memory.add_message(req.session_id, 'assistant', response_text)
            
            return ChatResponse(
                response=response_text,
                session_id=req.session_id,
                sources=sources,
                links=links
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

@app.post("/stream")
async def stream_chat(req: ChatRequest):
    """Streaming chat endpoint"""
    req.stream = True
    return await chat(req)

@app.post("/query")
async def query(req: ChatRequest):
    """Simple query endpoint (non-streaming)"""
    req.stream = False
    return await chat(req)

# ── Cloudflare Tunnel ──────────────────────────────────────
def start_cloudflare(port: int = 8000):
    """Starts cloudflared quick tunnel and extracts the public URL."""
    
    # Download cloudflared if not present
    if not os.path.exists("/usr/local/bin/cloudflared"):
        print("      Downloading cloudflared...")
        os.system(
            "wget -q https://github.com/cloudflare/cloudflared/releases/latest/"
            "download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared "
            "&& chmod +x /usr/local/bin/cloudflared"
        )
    
    # Start tunnel and capture output
    proc = subprocess.Popen(
        ["cloudflared", "tunnel", "--url", f"http://localhost:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    
    # Read output until URL appears
    url = None
    for line in proc.stdout:
        print(f"      [cloudflare] {line.strip()}")
        match = re.search(r"https://[a-z0-9\-]+\.trycloudflare\.com", line)
        if match:
            url = match.group(0)
            break
    
    return proc, url

# ── Main ───────────────────────────────────────────────────
if __name__ == "__main__":
    
    print("\n[3/4] Starting FastAPI server...")
    
    # Start uvicorn in background thread
    t = threading.Thread(
        target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning"),
        daemon=True,
    )
    t.start()
    time.sleep(3)
    print("      Server running on port 8000 ✓")
    
    # Start Cloudflare tunnel
    print("\n[4/4] Opening Cloudflare tunnel...")
    cf_proc, public_url = start_cloudflare(port=8000)
    
    if public_url:
        print(f"\n{'='*60}")
        print(f"  🚀 College AI Assistant Backend live at:")
        print(f"  {public_url}")
        print(f"\n  📚 API Endpoints:")
        print(f"  - Health: {public_url}/health")
        print(f"  - Chat: {public_url}/api/chat")
        print(f"  - Stream: {public_url}/stream")
        print(f"\n  ⚠️  Save this URL — it changes each session")
        print(f"  Tip: Update your React frontend .env with:")
        print(f"  REACT_APP_API_URL={public_url}")
        print(f"{'='*60}\n")
        
        # Save URL to file
        with open("public_url.txt", "w") as f:
            f.write(public_url)
    else:
        print("✗ Could not extract URL — check cloudflare logs above")
    
    # Keep alive
    try:
        while True:
            time.sleep(60)
            print("  ✓ Server running...")
    except KeyboardInterrupt:
        print("\nShutting down...")
        cf_proc.terminate()