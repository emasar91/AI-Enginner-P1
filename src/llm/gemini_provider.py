import os
import time
from google import genai
from google.genai import types
from pydantic import BaseModel

from src.llm.base import LLMProvider, LLMResult


class GeminiProvider(LLMProvider):
    """Implementación de LLMProvider usando el SDK oficial google-genai."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError("Falta GEMINI_API_KEY en las variables de entorno.")

        self._model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self._client = genai.Client(api_key=resolved_key)

    def generate(
        self,
        user_prompt: str,
        system_prompt: str = "",
        model: str | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> LLMResult:
        active_model = model or self._model
        config = types.GenerateContentConfig(
            system_instruction=system_prompt or None,
            temperature=0.0,
            max_output_tokens=int(os.getenv("LLM_MAX_TOKENS", "250")),
            response_mime_type="application/json",
            response_schema=response_schema,
        )

        start = time.perf_counter()
        response = self._client.models.generate_content(
            model=active_model,
            contents=user_prompt,
            config=config,
        )
        latency = time.perf_counter() - start

        content = response.text or ""
        usage = response.usage_metadata
        prompt_tokens = (usage.prompt_token_count or 0) if usage else 0
        completion_tokens = (usage.candidates_token_count or 0) if usage else 0
        total_tokens = (usage.total_token_count or 0) if usage else (prompt_tokens + completion_tokens)

        return LLMResult(
            content=content,
            model=active_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_seconds=round(latency, 4),
        )
