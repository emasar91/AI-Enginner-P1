import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.llm.base import LLMResult

DEFAULT_METRICS_PATH = Path("data/metrics.jsonl")
DEFAULT_PRICING_PATH = Path(__file__).with_name("pricing.yaml")


def _load_pricing(pricing_path: Path = DEFAULT_PRICING_PATH) -> dict[str, dict[str, float]]:
    if not pricing_path.exists():
        return {}
    return yaml.safe_load(pricing_path.read_text(encoding="utf-8")) or {}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estima el costo en USD según el modelo y los tokens consumidos."""
    pricing = _load_pricing().get(model, {})
    in_price = float(pricing.get("input", 0.0))
    out_price = float(pricing.get("output", 0.0))
    cost = (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000
    return round(cost, 8)


def log_metric(
    result: LLMResult | None,
    prompt_version: str,
    query: str,
    request_id: str,
    status: str = "ok",
    error: str | None = None,
    guardrail: dict | None = None,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> None:
    """Registra métricas de ejecución en formato JSONL (append-only, sin texto en crudo)."""
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_tokens = result.prompt_tokens if result else 0
    completion_tokens = result.completion_tokens if result else 0
    total_tokens = result.total_tokens if result else 0
    model = result.model if result else None
    latency = result.latency_seconds if result else 0.0
    cost = estimate_cost_usd(model, prompt_tokens, completion_tokens) if model else 0.0

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "status": status,
        "error": error,
        "guardrail": guardrail,
        "input_hash": hashlib.sha256(query.encode("utf-8")).hexdigest(),
        "model": model,
        "prompt_version": prompt_version,
        "tokens": {
            "prompt": prompt_tokens,
            "completion": completion_tokens,
            "total": total_tokens,
        },
        "latencia": latency,
        "costo_estimado": cost,
    }
    with metrics_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
