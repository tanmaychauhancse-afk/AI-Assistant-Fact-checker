import os
import json
import threading
import logging
from pathlib import Path
from functools import lru_cache
from typing import Callable, List, Literal, Optional, Type, TypeVar
from pydantic import BaseModel, Field
from llama_cpp import Llama, LlamaRAMCache
from dotenv import load_dotenv
import spacy

load_dotenv()

logger = logging.getLogger(__name__)
MODEL_PATH = os.getenv("MODEL_PATH", "models/qwen2.5-1.5b-instruct-q8_0.gguf")
LLM_CONTEXT_SIZE = int(os.getenv("LLM_CONTEXT_SIZE", 2048))
LLM_BATCH_SIZE = int(os.getenv("LLM_BATCH_SIZE", 512))
LLM_THREADS = int(os.getenv("LLM_THREADS", max(2, (os.cpu_count() or 4) // 2)))
LLM_CACHE_BYTES = int(os.getenv("LLM_CACHE_MB", 256)) * 1024 * 1024
SPACY_MODEL = os.getenv("SPACY_MODEL", "en_core_web_md")

T = TypeVar("T", bound=BaseModel)

_NLP_INSTANCE = None
_NLP_LOCK = threading.Lock()
_LLM_ENGINE: Optional["Pipeline_LLM"] = None
_LLM_ENGINE_LOCK = threading.Lock()


def get_nlp():
    global _NLP_INSTANCE
    if _NLP_INSTANCE is None:
        with _NLP_LOCK:
            if _NLP_INSTANCE is None:
                try:
                    _NLP_INSTANCE = spacy.load(SPACY_MODEL)
                except OSError:
                    from spacy.cli import download
                    download(SPACY_MODEL)
                    _NLP_INSTANCE = spacy.load(SPACY_MODEL)
    return _NLP_INSTANCE


@lru_cache(maxsize=256)
def parse_doc(text: str):
    return get_nlp()(text)


class ExtractionSchema(BaseModel):
    is_checkworthy: bool = Field(
        description="Set to true if one or more statements assert a verifiable fact (historical, statistical, scientific, or news event)."
    )
    extracted_claims: List[str] = Field(
        description="Standalone verifiable factual statements without hashtags or handles."
    )
    reasoning: str = Field(
        description="Brief reason stating why text is or is not check-worthy."
    )


class VerificationSchema(BaseModel):
    verdict: Literal["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"] = Field(
        description=(
            "SUPPORTS when the claim states facts confirmed by the evidence; "
            "REFUTES when the evidence contradicts the claim's facts, dates, entities, or core event; "
            "NOT_ENOUGH_INFO when the evidence is insufficient or omits key subjects."
        )
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence score between 0.0 (uncertain) and 1.0 (certain)."
    )
    explanation: str = Field(
        description="Statement made of at most 25 words citing the evidence details."
    )


_JSON_SCHEMAS = {
    ExtractionSchema: ExtractionSchema.model_json_schema(),
    VerificationSchema: VerificationSchema.model_json_schema(),
}


class Pipeline_LLM:
    def __init__(self, model_path: str = MODEL_PATH):
        if not model_path or not Path(model_path).exists():
            raise FileNotFoundError(f"GGUF model not found at: {model_path}")

        self.system_prompt = Path("prompts/fact_checker.txt").read_text(encoding="utf-8")
        self.inference_lock = threading.Lock()

        logger.info(f"Loading pipeline LLM from {model_path} (threads={LLM_THREADS})...")
        self.llm = Llama(
            model_path=model_path,
            n_ctx=LLM_CONTEXT_SIZE,
            n_batch=LLM_BATCH_SIZE,
            n_threads=LLM_THREADS,
            use_mmap=True,
            verbose=False,
        )
        try:
            self.llm.set_cache(LlamaRAMCache(capacity_bytes=LLM_CACHE_BYTES))
        except Exception as e:
            logger.warning(f"RAM cache not available: {e}")

    def _generate_json(
        self,
        mode_header: str,
        user_body: str,
        schema_cls: Type[T],
        max_tokens: int,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> T:
        message = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"{mode_header}\n{user_body}"},
        ]
        response_format = {
            "type": "json_object",
            "schema": _JSON_SCHEMAS[schema_cls],
        }

        with self.inference_lock:
            if on_token is None:
                response = self.llm.create_chat_completion(
                    messages=message,
                    response_format=response_format,
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
                content = response["choices"][0]["message"]["content"]
            else:
                chunks: List[str] = []
                stream_resp = self.llm.create_chat_completion(
                    messages=message,
                    response_format=response_format,
                    temperature=0.0,
                    max_tokens=max_tokens,
                    stream=True,
                )
                for chunk in stream_resp:
                    delta = chunk["choices"][0].get("delta", {}).get("content", "")
                    if delta:
                        chunks.append(delta)
                        on_token(delta)
                content = "".join(chunks)

        parsed_json = json.loads(content, strict=False)
        return schema_cls.model_validate(parsed_json)

    def extract(
        self,
        input_text: str,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> ExtractionSchema:
        result = self._generate_json(
            mode_header="MODE: CLAIM EXTRACTION",
            user_body=f"Text: \"{input_text}\"",
            schema_cls=ExtractionSchema,
            max_tokens=160,
            on_token=on_token,
        )
        claims = [c.strip() for c in result.extracted_claims if c.strip()] if result.is_checkworthy else []
        return ExtractionSchema(
            is_checkworthy=result.is_checkworthy,
            extracted_claims=claims,
            reasoning=result.reasoning,
        )

    def verify(
        self,
        user_prompt: str,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> VerificationSchema:
        try:
            return self._generate_json(
                mode_header="MODE: EVIDENCE VERIFICATION",
                user_body=user_prompt,
                schema_cls=VerificationSchema,
                max_tokens=110,
                on_token=on_token,
            )
        except Exception as e:
            logger.error(f"[Fact-check verification Error]: {e}")
            return VerificationSchema(
                verdict="NOT_ENOUGH_INFO",
                confidence=0.0,
                explanation=f"Verification failed due to runtime error: {str(e)}",
            )


def get_llm(model_path: str = MODEL_PATH) -> Pipeline_LLM:
    global _LLM_ENGINE
    if _LLM_ENGINE is None:
        with _LLM_ENGINE_LOCK:
            if _LLM_ENGINE is None:
                _LLM_ENGINE = Pipeline_LLM(model_path=model_path)
    return _LLM_ENGINE