from typing import Literal
from pydantic import BaseModel, Field

CATEGORIAS = ["billing", "technical", "account", "other"]
TriageCategory = Literal.__getitem__(tuple(CATEGORIAS))

class TriageResponse(BaseModel):
    """Contrato de salida validado para el triaje de consultas de soporte."""

    answer: str = Field(..., min_length=1, description="Respuesta sugerida para el usuario.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Nivel de confianza entre 0.0 y 1.0.")
    category: TriageCategory = Field(..., description="Categoría asignada al ticket.")  # pyright: ignore[reportInvalidTypeForm]
    actions: list[str] = Field(default_factory=list, description="Acciones recomendadas de seguimiento.")
