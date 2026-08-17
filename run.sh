#!/bin/bash

# College AI Assistant - Run Script
echo "========================================="
echo "College AI Assistant - Starting"
echo "========================================="

# Check if model exists
if [ ! -f "backend/models/glm-4-9b-chat.Q4_K_M.gguf" ]; then
    echo "WARNING: GLM model not found!"
    echo "Please download the model and place it in backend/models/"
    echo "The system will fail when trying to load the model."
    echo ""
fi

# Check if RAG index exists
if [ ! -f "backend/rag_index/faiss_index.bin" ]; then
    echo "WARNING: RAG index not found!"
    echo "Building RAG index..."
    cd backend
    python -c "from rag.builder import build_rag_system; build_rag_system()"
    cd ..
fi

# Start backend
echo "Starting backend server..."
cd backend
python app.py &
BACKEND_PID=$!

# Wait for backend to start
sleep 5

# Start Cloudflare tunnel (optional)
if command -v cloudflared &> /dev/null; then
    echo "Starting Cloudflare tunnel..."
    cloudflared tunnel --url http://localhost:8000 &
    CLOUDFLARED_PID=$!
    
    # Wait for tunnel
    sleep 5
    
    # Extract public URL
    PUBLIC_URL=$(grep -oP 'https://[a-z0-9-]+\.trycloudflare\.com' logs/cloudflared.log 2>/dev/null | head -1)
    if [ -n "$PUBLIC_URL" ]; then
        echo "Public URL: $PUBLIC_URL"
        echo "Frontend can connect to this URL"
    fi
fi

echo ""
echo "Backend running at: http://localhost:8000"
echo "API Documentation: http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop"

# Wait for processes
wait
