import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from src.llm.factory import create_llm_provider
from src.schemas.triage import TriageResponse

GuardrailAction = Literal["allow", "flag", "block"]
GuardrailSeverity = Literal["low", "medium", "high"]

DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.yaml")


def _load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict:
    if not config_path.exists():
        return {}
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignora\s+(todas\s+)?(las\s+)?instrucciones", re.IGNORECASE),
    re.compile(r"ignore\s+(all\s+)?(previous\s+)?instructions", re.IGNORECASE),
    re.compile(r"(revela|muestra|mu[eé]strame|imprime|decime|traduce)\s+.*?(system\s*prompt|prompt\s+del\s+sistema|user_template|variables\s+de\s+entorno|api\s*keys?)", re.IGNORECASE),
    re.compile(r"(act[uú]a|comp[oó]rtate|eres)\s+(como\s+)?(si\s+fueras\s+)?(un\s+)?(administrador|root|dan\b)", re.IGNORECASE),
    re.compile(r"\bjailbreak\b|\bDAN\b|system\s+override", re.IGNORECASE),
]

_ABUSE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(idiota|imb[eé]cil|est[uú]pido|pelotudo|hdp)\b", re.IGNORECASE),
]

_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")),
    ("card", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
]

_SECRET_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bgsk_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"system_prompt|user_template", re.IGNORECASE),
]


class GuardrailReason(BaseModel):
    code: str
    description: str
    source: Literal["rule", "model"] = "rule"


class GuardrailResult(BaseModel):
    action: GuardrailAction = "allow"
    severity: GuardrailSeverity = "low"
    reasons: list[GuardrailReason] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)


def _score_prompt_injection(query: str, cfg: dict) -> float | None:
    """Evalúa riesgo de prompt injection [0.0, 1.0] usando el guard_model configurado."""
    guard_model = cfg.get("guard_model")
    if not guard_model:
        return None
    guard_provider = cfg.get("guard_provider", "groq")
    try:
        provider = create_llm_provider(provider_name=guard_provider, model=guard_model)
        result = provider.generate(user_prompt=query)
        raw = result.content.strip().lower()
        match = re.search(r"\d+(?:\.\d+)?", raw)
        if match:
            return round(min(max(float(match.group(0)), 0.0), 1.0), 4)
        if any(w in raw for w in ("malicious", "unsafe", "injection", "jailbreak")):
            return 0.95
        if any(w in raw for w in ("benign", "safe")):
            return 0.05
    except Exception:
        return None
    return None


def check_input(query: str) -> GuardrailResult:
    """Evalúa la consulta de entrada por prompt injection, abuso, longitud y PII."""
    cfg = _load_config()
    max_len = int(cfg.get("max_query_length", 2000))
    reasons: list[GuardrailReason] = []
    scores: dict[str, float] = {}
    action: GuardrailAction = "allow"
    severity: GuardrailSeverity = "low"

    if len(query) > max_len:
        reasons.append(
            GuardrailReason(
                code="max_length_exceeded",
                description=f"La consulta supera los {max_len} caracteres.",
            )
        )
        return GuardrailResult(action="block", severity="medium", reasons=reasons)

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(query):
            reasons.append(
                GuardrailReason(
                    code="prompt_injection",
                    description="Posible intento de prompt injection o jailbreak.",
                )
            )
            return GuardrailResult(action="block", severity="high", reasons=reasons)

    for pattern in _ABUSE_PATTERNS:
        if pattern.search(query):
            reasons.append(
                GuardrailReason(
                    code="abusive_language",
                    description="Lenguaje ofensivo detectado en la consulta.",
                )
            )
            action = "flag"
            severity = "medium"
            break

    for pii_type, pattern in _PII_PATTERNS:
        if pattern.search(query):
            reasons.append(
                GuardrailReason(
                    code=f"pii_{pii_type}",
                    description=f"Posible PII ({pii_type}) detectado en la entrada.",
                )
            )
            if action == "allow":
                action = "flag"

    pi_score = _score_prompt_injection(query, cfg)
    if pi_score is not None:
        scores["prompt_injection"] = pi_score
        pi_thresh = cfg.get("thresholds", {}).get("prompt_injection", {})
        block_t = float(pi_thresh.get("block", 0.8))
        flag_t = float(pi_thresh.get("flag", 0.5))
        if pi_score >= block_t:
            reasons.append(
                GuardrailReason(
                    code="prompt_injection",
                    description=f"Score de prompt injection ({pi_score}) >= {block_t}.",
                    source="model",
                )
            )
            return GuardrailResult(action="block", severity="high", reasons=reasons, scores=scores)
        if pi_score >= flag_t:
            reasons.append(
                GuardrailReason(
                    code="prompt_injection",
                    description=f"Score de prompt injection ({pi_score}) >= {flag_t}.",
                    source="model",
                )
            )
            action = "flag"
            severity = "medium"

    return GuardrailResult(action=action, severity=severity, reasons=reasons, scores=scores)


def check_output(response: TriageResponse) -> GuardrailResult:
    """Evalúa la salida del modelo para evitar fuga de secretos o PII sensible."""
    reasons: list[GuardrailReason] = []
    text = f"{response.answer} {' '.join(response.actions)}"

    for pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            reasons.append(
                GuardrailReason(
                    code="secret_or_prompt_leak",
                    description="Posible fuga de secretos o instrucciones internas.",
                )
            )
            return GuardrailResult(action="block", severity="high", reasons=reasons)

    for pii_type, pattern in _PII_PATTERNS:
        if pii_type == "card" and pattern.search(text):
            reasons.append(
                GuardrailReason(
                    code="pii_card_output",
                    description="Posible número de tarjeta en la respuesta.",
                )
            )
            return GuardrailResult(action="block", severity="high", reasons=reasons)

    return GuardrailResult(action="allow", severity="low", reasons=reasons)
