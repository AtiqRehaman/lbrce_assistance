"""
GLM LLM Model wrapper with streaming support
"""
from typing import Generator, Optional
from llama_cpp import Llama
import config

class GLMModel:
    """Wrapper for GLM GGUF model using llama-cpp-python"""
    
    def __init__(self):
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load the GLM model"""
        print(f"Loading GLM model from {config.LLM_MODEL_PATH}...")
        
        if not config.LLM_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {config.LLM_MODEL_PATH}. "
                "Please download the GLM model and place it in the models directory."
            )
        
        self.model = Llama(
            model_path=str(config.LLM_MODEL_PATH),
            n_ctx=config.LLM_CONTEXT_SIZE,
            n_threads=8,
            n_gpu_layers=-1,  # Use GPU if available
            verbose=False
        )
        print("Model loaded successfully")
    
    def generate(
        self,
        prompt: str,
        stream: bool = True,
        max_tokens: Optional[int] = None
    ) -> Generator[str, None, None]:
        """Generate response with optional streaming"""
        if not self.model:
            self.load_model()
        
        if max_tokens is None:
            max_tokens = config.LLM_MAX_TOKENS
        
        if stream:
            # Streaming generation
            stream = self.model(
                prompt,
                max_tokens=max_tokens,
                temperature=config.LLM_TEMPERATURE,
                top_p=config.LLM_TOP_P,
                stream=True,
                echo=False
            )
            
            for chunk in stream:
                text = chunk['choices'][0]['text']
                if text:
                    yield text
        else:
            # Non-streaming generation
            response = self.model(
                prompt,
                max_tokens=max_tokens,
                temperature=config.LLM_TEMPERATURE,
                top_p=config.LLM_TOP_P,
                stream=False,
                echo=False
            )
            
            yield response['choices'][0]['text']
    
    def generate_complete(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        """Generate complete response without streaming"""
        if max_tokens is None:
            max_tokens = config.LLM_MAX_TOKENS
        
        response = self.model(
            prompt,
            max_tokens=max_tokens,
            temperature=config.LLM_TEMPERATURE,
            top_p=config.LLM_TOP_P,
            stream=False,
            echo=False
        )
        
        return response['choices'][0]['text']
