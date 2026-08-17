#!/bin/bash

echo "Setting up College AI Assistant Backend..."
echo "=========================================="

# Install Python dependencies
echo -e "\n[1/3] Installing Python dependencies..."
pip install -r requirements.txt

# Download GLM model if not present
echo -e "\n[2/3] Checking GLM model..."
if [ ! -f "models/glm-4-9b-chat.Q4_K_M.gguf" ]; then
    echo "Model not found!"
    echo "Please download GLM-4-9B-Chat Q4_K_M GGUF model from:"
    echo "https://huggingface.co/THUDM/glm-4-9b-chat"
    echo "And place it in the models/ directory"
fi

# Build RAG index if knowledge base exists
echo -e "\n[3/3] Building RAG index..."
if [ "$(ls -A knowledge_base/ | grep -v '^\.')" ]; then
    echo "Found documents in knowledge base. Building index..."
    python -c "from rag.builder import build_rag_system; build_rag_system()"
else
    echo "No documents found in knowledge base."
    echo "Please add college documents to backend/knowledge_base/"
    echo "Then run: python -c 'from rag.builder import build_rag_system; build_rag_system()'"
fi

echo -e "\nSetup complete!"
echo "To start the backend: python app.py"
