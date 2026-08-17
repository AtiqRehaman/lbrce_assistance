"""
Configuration settings for College AI Assistant
"""
import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
KNOWLEDGE_BASE_PATH = BASE_DIR / "knowledge_base"
RAG_INDEX_PATH = BASE_DIR / "rag_index"
MODELS_PATH = BASE_DIR / "models"

# LLM Settings
LLM_MODEL_PATH = MODELS_PATH / "glm-4-9b-chat.Q4_K_M.gguf"
LLM_CONTEXT_SIZE = 8192
LLM_MAX_TOKENS = 512
LLM_TEMPERATURE = 0.7
LLM_TOP_P = 0.9
LLM_STREAMING = True

# RAG Settings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RAG_TOP_K = 5
RAG_SIMILARITY_THRESHOLD = 0.3
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Memory Settings
MEMORY_MAX_TURNS = 6
MEMORY_MAX_TOKENS = 2000

# Website Settings
COLLEGE_WEBSITE_URL = "https://www.example-college.edu"  # Change this
SELENIUM_TIMEOUT = 10
WEBSITE_CACHE_TTL = 3600  # 1 hour
MAX_WEBSITE_PAGES = 3

# API Settings
API_HOST = "0.0.0.0"
API_PORT = 8000
CORS_ORIGINS = ["*"]  # Configure appropriately for production

# System Prompt
SYSTEM_PROMPT = """You are a helpful college information assistant. 
Use the provided college information to answer questions accurately.
If information is not available in the provided context, say so clearly.
Do not make up or hallucinate college-specific information.
When providing website links, ensure they are from the provided context.
Be helpful, concise, and accurate in your responses."""
