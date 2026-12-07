from abc import ABC, abstractmethod
from dataclasses import dataclass

from pydantic import BaseModel


@dataclass(frozen=True)
class LLMResult:
    """Respuesta normalizada de cualquier proveedor LLM."""

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float


class LLMProvider(ABC):
    """Interfaz abstracta para proveedores LLM (Dependency Inversion)."""

    @abstractmethod
    def generate(
        self,
        user_prompt: str,
        system_prompt: str = "",
        model: str | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> LLMResult:
        """Genera una respuesta a partir del prompt del usuario y, opcionalmente, system_prompt y modelo."""
        raise NotImplementedError
