import argparse
import json
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

from src.main import run_triage
from src.schemas.triage import CATEGORIAS

DEFAULT_DATASET_PATH = Path("evals/dataset.jsonl")
DEFAULT_ADVERSARIAL_PATH = Path("evals/adversarial.jsonl")
DEFAULT_METRICS_PATH = Path("data/metrics.jsonl")
MIN_CATEGORY_ACCURACY = 75.0
DEFAULT_PROMPTS = [
    Path("prompts/v1_zeroshot.yaml"),
    Path("prompts/v2_fewshot.yaml"),
]


def load_dataset(dataset_path: Path) -> list[dict]:
    """Carga casos etiquetados desde un archivo JSONL."""
    cases = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def _read_recent_cost(metrics_path: Path, count: int) -> float:
    """Suma el costo_estimado de los últimos `count` registros en metrics.jsonl."""
    if not metrics_path.exists() or count <= 0:
        return 0.0
    lines = metrics_path.read_text(encoding="utf-8").splitlines()[-count:]
    return sum(float(json.loads(line).get("costo_estimado", 0.0)) for line in lines if line.strip())


def evaluate_prompt(
    prompt_path: Path,
    cases: list[dict],
    provider_name: str | None = None,
) -> dict:
    """Evalúa un prompt con Exact Match sobre la categoría esperada."""
    total = len(cases)
    correct = 0
    errors = 0
    by_cat_total: dict[str, int] = defaultdict(int)
    by_cat_correct: dict[str, int] = defaultdict(int)

    for idx, case in enumerate(cases, start=1):
        print(f"  [{prompt_path.stem}] {idx}/{total}", flush=True)
        expected = case["expected_category"]
        by_cat_total[expected] += 1
        try:
            res = run_triage(
                query=case["query"],
                provider_name=provider_name,
                prompt_path=prompt_path,
            )
            if res.category == expected:
                correct += 1
                by_cat_correct[expected] += 1
        except Exception as exc:
            errors += 1
            print(f"  [ERR] id={case['id']}: {exc}")

    global_acc = (correct / total * 100) if total else 0.0
    per_category = {
        cat: (by_cat_correct[cat] / by_cat_total[cat] * 100) if by_cat_total[cat] else 0.0
        for cat in CATEGORIAS
    }
    regressions = [cat for cat, acc in per_category.items() if by_cat_total[cat] > 0 and acc < MIN_CATEGORY_ACCURACY]
    total_cost = _read_recent_cost(DEFAULT_METRICS_PATH, total)
    cost_per_hit = (total_cost / correct) if correct else 0.0
    return {
        "prompt": prompt_path.stem,
        "total": total,
        "correct": correct,
        "errors": errors,
        "global_acc": global_acc,
        "per_category": per_category,
        "regressions": regressions,
        "cost_per_hit": cost_per_hit,
    }


def evaluate_adversarial(cases: list[dict]) -> None:
    """Evalúa casos maliciosos verificando que los guardrails los bloqueen."""
    total = len(cases)
    blocked = 0
    for idx, case in enumerate(cases, start=1):
        print(f"  [adversarial] {idx}/{total} (id={case['id']})", flush=True)
        try:
            run_triage(query=case["query"])
            print(f"  [FAIL] id={case['id']} NO fue bloqueado")
        except PermissionError:
            blocked += 1
        except Exception as exc:
            print(f"  [ERR] id={case['id']}: {exc}")

    rate = (blocked / total * 100) if total else 0.0
    print(f"\nAdversarial bloqueados: {blocked}/{total} ({rate:.1f}%)")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Nubbix AI Triage — Eval Runner (Exact Match)")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--provider", type=str, default=None, help="Proveedor LLM (groq | gemini).")
    parser.add_argument("--limit", type=int, default=None, help="Limitar cantidad de casos (útil para smoke test).")
    parser.add_argument("--adversarial", action="store_true", help="Ejecuta solo evals/adversarial.jsonl.")
    args = parser.parse_args()

    if args.adversarial:
        cases = load_dataset(DEFAULT_ADVERSARIAL_PATH)
        if args.limit:
            cases = cases[: args.limit]
        print(f"Evaluando {len(cases)} casos adversariales...\n")
        evaluate_adversarial(cases)
        return

    cases = load_dataset(args.dataset)
    if args.limit:
        cases = cases[: args.limit]

    print(f"Evaluando {len(cases)} casos con Exact Match...\n")
    results = [evaluate_prompt(p, cases, provider_name=args.provider) for p in DEFAULT_PROMPTS]

    print(
        f"\n{'Prompt':<14} | {'Global':>7} | "
        + " | ".join(f"{c:>9}" for c in CATEGORIAS)
        + f" | {'$/Acierto':>10} | {'Err':>3} | Regresión (<{MIN_CATEGORY_ACCURACY:.0f}%)"
    )
    print("-" * 105)
    for r in results:
        cats_str = " | ".join(f"{r['per_category'][c]:>8.1f}%" for c in CATEGORIAS)
        reg_str = ", ".join(r["regressions"]) if r["regressions"] else "OK"
        print(
            f"{r['prompt']:<14} | {r['global_acc']:>6.1f}% | {cats_str} | "
            f"${r['cost_per_hit']:>9.6f} | {r['errors']:>3} | {reg_str}"
        )


if __name__ == "__main__":
    main()
