"""
Conversation memory management
"""
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import config

class ConversationMemory:
    """Manages conversation history per session"""
    
    def __init__(self):
        self.sessions = {}
        self.max_turns = config.MEMORY_MAX_TURNS
        self.max_tokens = config.MEMORY_MAX_TOKENS
    
    def add_message(self, session_id: str, role: str, content: str):
        """Add message to session"""
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        
        self.sessions[session_id].append({
            'role': role,
            'content': content,
            'timestamp': datetime.now()
        })
        
        # Trim old messages
        self._trim_session(session_id)
    
    def get_context(self, session_id: str) -> str:
        """Get recent conversation context"""
        if session_id not in self.sessions:
            return ""
        
        session = self.sessions[session_id]
        recent = session[-self.max_turns * 2:]  # Last N turns (user + assistant)
        
        context_parts = []
        for msg in recent:
            role = msg['role'].capitalize()
            content = msg['content'][:200]  # Truncate long messages
            context_parts.append(f"{role}: {content}")
        
        context = "Recent conversation:\n" + "\n".join(context_parts)
        
        # Truncate to token limit (approximate)
        return self._truncate_tokens(context, self.max_tokens)
    
    def get_full_history(self, session_id: str) -> List[Dict]:
        """Get full conversation history"""
        return self.sessions.get(session_id, [])
    
    def clear_session(self, session_id: str):
        """Clear a session"""
        if session_id in self.sessions:
            del self.sessions[session_id]
    
    def _trim_session(self, session_id: str):
        """Trim old messages to prevent memory growth"""
        if session_id in self.sessions:
            max_messages = self.max_turns * 4  # Keep last 4x turns
            if len(self.sessions[session_id]) > max_messages:
                self.sessions[session_id] = self.sessions[session_id][-max_messages:]
    
    def _truncate_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to approximate token limit"""
        # Approximate: 1 token ≈ 4 characters
        max_chars = max_tokens * 4
        
        if len(text) > max_chars:
            return text[-max_chars:]
        
        return text
    
    def summarize_if_long(self, session_id: str):
        """Summarize conversation if too long (placeholder for future)"""
        # This would integrate with LLM to summarize old context
        pass
