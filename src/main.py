import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import ValidationError

from src.llm.factory import create_llm_provider
from src.schemas.triage import TriageResponse

DEFAULT_PROMPT_PATH = Path("prompts/v1_zeroshot.yaml")
MAX_RETRIES = 3
BASE_DELAY_SECONDS = 1.0


def load_prompt(prompt_path: Path) -> tuple[str, str]:
    """Carga system_prompt y user_template desde un archivo YAML."""
    data = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
    return data["system_prompt"], data["user_template"]


def _strip_code_fences(text: str) -> str:
    """Elimina bloques ```json ... ``` si el modelo los incluye."""
    cleaned = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else cleaned


def _is_transient_error(exc: Exception) -> bool:
    """Detecta errores transitorios típicos de API (429 rate limit o 5xx)."""
    msg = str(exc).lower()
    return any(code in msg for code in ("429", "rate limit", "500", "502", "503", "504", "timeout"))


def _call_with_retries(provider_name: str, system_prompt: str, user_prompt: str) -> TriageResponse:
    """Ejecuta la llamada al proveedor con reintentos ante errores transitorios o JSON inválido."""
    provider = create_llm_provider(provider_name=provider_name)
    last_error: Exception | None = None
    current_prompt = user_prompt

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = provider.generate(
                user_prompt=current_prompt,
                system_prompt=system_prompt,
                response_schema=TriageResponse,
            )
            raw_json = _strip_code_fences(result.content)
            return TriageResponse.model_validate_json(raw_json)
        except (ValidationError, json.JSONDecodeError) as exc:
            last_error = exc
            current_prompt = (
                f"{user_prompt}\n\n"
                f"El intento anterior falló la validación de esquema con este error:\n{exc}\n"
                "Corregí los campos o el formato JSON para cumplir exactamente con el esquema requerido."
            )
        except Exception as exc:
            last_error = exc
            if not _is_transient_error(exc):
                raise

        if attempt < MAX_RETRIES:
            jitter = random.uniform(0.0, 0.5)
            delay = BASE_DELAY_SECONDS * (2 ** (attempt - 1)) + jitter
            time.sleep(delay)

    raise RuntimeError(f"Falló {provider_name} tras {MAX_RETRIES} intentos: {last_error}") from last_error


def run_triage(query: str, provider_name: str | None = None, prompt_path: Path = DEFAULT_PROMPT_PATH) -> TriageResponse:
    """Ejecuta el triaje con proveedor principal y fallback automático al secundario."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("La consulta no puede estar vacía.")

    system_prompt, user_template = load_prompt(prompt_path)
    user_prompt = user_template.format(query=clean_query)

    primary = (provider_name or os.getenv("LLM_PROVIDER", "groq")).strip().lower()
    fallback = "gemini" if primary == "groq" else "groq"

    try:
        return _call_with_retries(primary, system_prompt, user_prompt)
    except Exception as primary_exc:
        print(f"[WARN] Proveedor '{primary}' falló ({primary_exc}). Usando fallback '{fallback}'...", file=sys.stderr)
        return _call_with_retries(fallback, system_prompt, user_prompt)


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Nubbix AI Triage CLI")
    parser.add_argument("query", type=str, help="Consulta de soporte en texto libre.")
    parser.add_argument("--provider", type=str, default=None, help="Proveedor LLM (groq | gemini).")
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT_PATH, help="Ruta al prompt YAML.")
    args = parser.parse_args()

    response = run_triage(query=args.query, provider_name=args.provider, prompt_path=args.prompt)
    print(response.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
