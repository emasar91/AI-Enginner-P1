import os
import time
from groq import Groq
from pydantic import BaseModel

from src.llm.base import LLMProvider, LLMResult


class GroqProvider(LLMProvider):
    """Implementación de LLMProvider usando el SDK oficial de Groq."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if not resolved_key:
            raise ValueError("Falta GROQ_API_KEY en las variables de entorno.")

        self._model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        self._client = Groq(api_key=resolved_key)

    def generate(
        self,
        user_prompt: str,
        system_prompt: str = "",
        model: str | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> LLMResult:
        active_model = model or self._model
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        kwargs: dict = {
            "model": active_model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "250")),
        }
        if response_schema is not None:
            tool_name = response_schema.__name__
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "description": response_schema.__doc__ or f"Retorna {tool_name}",
                        "parameters": response_schema.model_json_schema(),
                    },
                }
            ]
            kwargs["tool_choice"] = {"type": "function", "function": {"name": tool_name}}
        else:
            kwargs["response_format"] = {"type": "json_object"}

        start = time.perf_counter()
        response = self._client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - start

        message = response.choices[0].message
        if response_schema is not None and message.tool_calls:
            content = message.tool_calls[0].function.arguments or ""
        else:
            content = message.content or ""
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        total_tokens = usage.total_tokens if usage else (prompt_tokens + completion_tokens)

        return LLMResult(
            content=content,
            model=active_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_seconds=round(latency, 4),
        )
