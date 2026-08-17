"""
Chat API endpoints
"""
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional, List, Dict
import json
import uuid

router = APIRouter()

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    use_rag: Optional[bool] = True
    use_website: Optional[bool] = False
    stream: Optional[bool] = True

class ChatResponse(BaseModel):
    response: str
    session_id: str
    sources: List[Dict] = []
    links: List[Dict] = []

@router.post("/chat")
async def chat(request: ChatRequest):
    """Chat endpoint with streaming"""
    from app import chat_controller
    
    if request.session_id is None:
        request.session_id = str(uuid.uuid4())
    
    if request.stream:
        return StreamingResponse(
            chat_controller.stream_chat(request),
            media_type="text/event-stream"
        )
    else:
        response = await chat_controller.chat(request)
        return response

@router.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "healthy", "service": "college-ai-assistant"}
