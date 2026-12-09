import os 
import logging
from typing import Optional
from llama_cpp import Llama

logger = logging.getLogger(__name__)

MODEL_PATH = "models/qwen2.5-1.5b-instruct-q8_0.gguf"
_SHARED_LLM: Optional[Llama] = None

def get_llm(model_path: str = MODEL_PATH) -> Llama:
    global _SHARED_LLM
    if _SHARED_LLM is None:
        physicial_threads = max(2, (os.cpu_count() or 4 ) // 2)
        logger.info(f"Loading pipeline LLM from {model_path} (threads= {physicial_threads}).....")
        _SHARED_LLM = Llama ( 
            model_path=model_path,
            n_ctx=1536,
            n_batch=512,
            n_threads=physicial_threads,
            use_mmap=True,
            verbose=False
        )
    return _SHARED_LLM