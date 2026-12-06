import os

from src.llm.base import LLMProvider
from src.llm.gemini_provider import GeminiProvider
from src.llm.groq_provider import GroqProvider

_PROVIDERS: dict[str, type[LLMProvider]] = {
    "groq": GroqProvider,
    "gemini": GeminiProvider,
}


def create_llm_provider(provider_name: str | None = None, model: str | None = None) -> LLMProvider:
    """Instancia el proveedor LLM configurado sin acoplar al llamador."""
    name = (provider_name or os.getenv("LLM_PROVIDER", "groq")).strip().lower()
    provider_cls = _PROVIDERS.get(name)
    if not provider_cls:
        supported = ", ".join(sorted(_PROVIDERS))
        raise ValueError(f"Proveedor '{name}' no soportado. Opciones: {supported}.")
    return provider_cls(model=model)
