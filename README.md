# College AI Assistant

An AI-powered chatbot for college websites that provides accurate information about the college.

## Features
- Local GLM-based LLM (GGUF format)
- Retrieval-Augmented Generation (RAG)
- College-specific knowledge base
- Website navigation with Selenium
- Conversation memory
- Streaming responses
- React frontend

## Architecture
- Backend: FastAPI + llama-cpp-python
- RAG: Sentence Transformers + FAISS
- Frontend: React.js
- LLM: GLM-4-9B-Chat (GGUF)

## Setup

### Backend
```bash
cd backend
pip install -r requirements.txt
# Download GLM model to models/ directory
# Add college documents to knowledge_base/
python -c "from rag.builder import build_rag_system; build_rag_system()"
python app.py
