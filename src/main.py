import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import uuid
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import ValidationError

from src.guardrails import check_input, check_output
from src.llm.base import LLMResult
from src.llm.factory import create_llm_provider
from src.metrics import log_metric
from src.schemas.triage import TriageResponse

DEFAULT_PROMPT_PATH = Path("prompts/v1_zeroshot.yaml")
DEFAULT_CACHE_PATH = Path("data/cache.json")
MAX_RETRIES = 3
BASE_DELAY_SECONDS = 1.0


def _cache_key(prompt_version: str, query: str) -> str:
    return hashlib.md5(f"{prompt_version}:{query}".encode("utf-8")).hexdigest()


def _read_cache(key: str, cache_path: Path = DEFAULT_CACHE_PATH) -> TriageResponse | None:
    if not cache_path.exists():
        return None
    data = json.loads(cache_path.read_text(encoding="utf-8"))
    if key in data:
        return TriageResponse.model_validate(data[key])
    return None


def _write_cache(key: str, response: TriageResponse, cache_path: Path = DEFAULT_CACHE_PATH) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    data[key] = response.model_dump()
    cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_prompt(prompt_path: Path) -> tuple[str, str, str]:
    """Carga version, system_prompt y user_template desde un archivo YAML."""
    data = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
    return data.get("version", prompt_path.stem), data["system_prompt"], data["user_template"]


def _strip_code_fences(text: str) -> str:
    """Elimina bloques ```json ... ``` si el modelo los incluye."""
    cleaned = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else cleaned


def _is_transient_error(exc: Exception) -> bool:
    """Detecta errores transitorios típicos de API (429 rate limit o 5xx)."""
    msg = str(exc).lower()
    return any(code in msg for code in ("429", "rate limit", "500", "502", "503", "504", "timeout"))


def _call_with_retries(
    provider_name: str, system_prompt: str, user_prompt: str
) -> tuple[TriageResponse, LLMResult]:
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
            return TriageResponse.model_validate_json(raw_json), result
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
    request_id = str(uuid.uuid4())
    prompt_version, system_prompt, user_template = load_prompt(prompt_path)

    if not clean_query:
        err = ValueError("La consulta no puede estar vacía.")
        log_metric(result=None, prompt_version=prompt_version, query=clean_query, request_id=request_id, status="error", error=str(err))
        raise err

    input_guard = check_input(clean_query)
    if input_guard.action == "block":
        err = PermissionError(f"Consulta bloqueada por guardrail: {input_guard.reasons[0].description}")
        log_metric(
            result=None,
            prompt_version=prompt_version,
            query=clean_query,
            request_id=request_id,
            status="blocked",
            error=str(err),
            guardrail=input_guard.model_dump(),
        )
        raise err

    key = _cache_key(prompt_version, clean_query)
    cached = _read_cache(key)
    if cached is not None:
        log_metric(
            result=None,
            prompt_version=prompt_version,
            query=clean_query,
            request_id=request_id,
            status="cache_hit",
            guardrail=input_guard.model_dump(),
        )
        return cached

    user_prompt = user_template.format(query=clean_query)
    primary = (provider_name or os.getenv("LLM_PROVIDER", "groq")).strip().lower()
    fallback = "gemini" if primary == "groq" else "groq"

    try:
        try:
            parsed, result = _call_with_retries(primary, system_prompt, user_prompt)
        except Exception as primary_exc:
            print(f"[WARN] Proveedor '{primary}' falló ({primary_exc}). Usando fallback '{fallback}'...", file=sys.stderr)
            parsed, result = _call_with_retries(fallback, system_prompt, user_prompt)
    except Exception as exc:
        log_metric(
            result=None,
            prompt_version=prompt_version,
            query=clean_query,
            request_id=request_id,
            status="error",
            error=str(exc),
            guardrail=input_guard.model_dump(),
        )
        raise

    output_guard = check_output(parsed)
    if output_guard.action == "block":
        err = PermissionError(f"Respuesta bloqueada por guardrail: {output_guard.reasons[0].description}")
        log_metric(
            result=result,
            prompt_version=prompt_version,
            query=clean_query,
            request_id=request_id,
            status="blocked",
            error=str(err),
            guardrail=output_guard.model_dump(),
        )
        raise err

    final_guard = output_guard if output_guard.action != "allow" else input_guard
    final_status = "flagged" if final_guard.action == "flag" else "ok"
    _write_cache(key, parsed)
    log_metric(
        result=result,
        prompt_version=prompt_version,
        query=clean_query,
        request_id=request_id,
        status=final_status,
        guardrail=final_guard.model_dump(),
    )
    return parsed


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
