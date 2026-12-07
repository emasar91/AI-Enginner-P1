# Nubbix AI Triage CLI

CLI en Python para automatizar el triaje de consultas de soporte de **Nubbix (LATAM)**, devolviendo un JSON validado con `{answer, confidence, category, actions}` donde `category` pertenece a `billing`, `technical`, `account` u `other`.

---

## 1. Estructura del proyecto

```text
├── data/
│   ├── cache.json              # Caché MD5 de respuestas validadas (0 tokens en hits)
│   └── metrics.jsonl           # Log append-only de métricas, costos y guardrails (sin PII)
├── evals/
│   ├── adversarial.jsonl       # 10 casos maliciosos (prompt injection / jailbreak)
│   ├── dataset.jsonl           # 32 casos etiquetados (8 por categoría)
│   └── runner.py               # Runner ejecutable de evaluación (Exact Match y --adversarial)
├── prompts/
│   ├── v1_zeroshot.yaml        # Prompt v1: zero-shot estructurado
│   └── v2_fewshot.yaml         # Prompt v2: few-shot con ejemplos por categoría
├── src/
│   ├── guardrails/
│   │   ├── checks.py           # Guardrails de entrada/salida (reglas + Prompt Guard)
│   │   └── config.yaml         # Umbrales y modelo clasificador configurables
│   ├── llm/
│   │   ├── base.py             # Interfaz abstracta LLMProvider y dataclass LLMResult
│   │   ├── factory.py          # Factory desacoplada por variable de entorno
│   │   ├── groq_provider.py    # Implementación Groq (JSON mode)
│   │   └── gemini_provider.py  # Implementación Google GenAI (response_schema)
│   ├── metrics/
│   │   ├── logger.py           # Registro en metrics.jsonl y estimación de costos
│   │   └── pricing.yaml        # Tarifas por 1M de tokens por modelo
│   ├── schemas/
│   │   └── triage.py           # Contrato Pydantic TriageResponse y CATEGORIAS
│   └── main.py                 # Punto de entrada CLI, reintentos y fallback
├── .env.example                # Plantilla de variables de entorno
├── requirements.txt            # Dependencias con versiones exactas
└── README.md
```

---

## 2. Instalación y configuración desde cero

### Requisitos previos
- Python **3.12+**
- API Keys de **Groq** y/o **Google Gemini**

### Pasos

1. **Clonar el repositorio e ingresar al directorio:**
   ```bash
   git clone <URL_DEL_REPOSITORIO>
   cd M1P1
   ```

2. **Crear y activar el entorno virtual:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instalar dependencias exactas:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configurar variables de entorno:**
   Copiar `.env.example` a `.env` y completar las API keys:
   ```powershell
   Copy-Item .env.example .env
   ```
   Contenido de `.env`:
   ```env
   LLM_PROVIDER=groq
   GROQ_MODEL=openai/gpt-oss-20b
   GEMINI_MODEL=gemini-3.5-flash-lite

   GROQ_API_KEY=tu_api_key_de_groq
   GEMINI_API_KEY=tu_api_key_de_gemini
   ```

---

## 3. Uso por CLI

### Comando básico (usa `LLM_PROVIDER` por defecto y `prompts/v1_zeroshot.yaml`)
```powershell
.\.venv\Scripts\python.exe -m src.main "Me cobraron dos veces la factura de este mes"
```

**Ejemplo de salida:**
```json
{
  "answer": "Lo siento, revisaremos el doble cobro y le reembolsaremos lo correspondiente.",
  "confidence": 0.92,
  "category": "billing",
  "actions": [
    "Verificar facturación",
    "Emitir reembolso"
  ]
}
```

### Seleccionando proveedor y versión de prompt
```powershell
.\.venv\Scripts\python.exe -m src.main "No puedo descargar mi factura en PDF" --provider gemini --prompt prompts/v2_fewshot.yaml
```

---

## 4. Suite de evaluaciones (`evals`)

El dataset [evals/dataset.jsonl](evals/dataset.jsonl) contiene **32 casos etiquetados** (8 por cada categoría: `billing`, `technical`, `account`, `other`).

### Ejecutar la evaluación comparativa
```powershell
.\.venv\Scripts\python.exe -m evals.runner
```
Opciones útiles:
- `--provider gemini`: fuerza un proveedor específico.
- `--limit 4`: corre un *smoke test* rápido con los primeros N casos.
- `--adversarial`: ejecuta únicamente los 10 casos maliciosos de `evals/adversarial.jsonl` (`10/10` bloqueados, `100.0%`).

### Métricas reportadas
- **Exact Match** global y desglosado por categoría.
- **Costo por acierto (`$/Acierto`)** calculado a partir de `data/metrics.jsonl`.
- **Detección de regresión:** marca cualquier categoría por debajo del umbral mínimo (`75.0%`).

| Prompt | Global | billing | technical | account | other | $/Acierto | Err | Regresión (<75%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v1_zeroshot` | *(correr `evals.runner`)* | - | - | - | - | - | - | - |
| `v2_fewshot` | *(correr `evals.runner`)* | - | - | - | - | - | - | - |

---

## 5. Context Engineering y Prompting

Todos los prompts están versionados en `prompts/*.yaml` (nunca hardcodeados en Python) siguiendo la estructura **Rol → Contexto → Tarea → Formato**:

- **`prompts/v1_zeroshot.yaml`:** Define el rol de soporte Nubbix (LATAM), las 4 categorías válidas, el límite de concisión (`<= 120` caracteres en `answer`) y el esquema JSON esperado.
- **`prompts/v2_fewshot.yaml`:** Agrega **4 ejemplos representativos** (uno por categoría) para estabilizar la clasificación en casos ambiguos y el formato de `actions`.

---

## 6. Decisiones técnicas

### Multi-proveedor y desacoplamiento (`src/llm/`)
- **`LLMProvider` (`base.py`) + `create_llm_provider` (`factory.py`):** Permite intercambiar `GroqProvider` y `GeminiProvider` por variable de entorno sin acoplar `main.py` a ningún SDK.
- **Structured Output por proveedor:**
  - `GeminiProvider` usa `response_mime_type="application/json"` junto con `response_schema=TriageResponse`.
  - `GroqProvider` usa `response_format={"type": "json_object"}` cuando se solicita esquema (evitando fallos intermitentes de `tool_choice` en `openai/gpt-oss-20b`), y texto libre cuando se usa para modelos clasificadores como `llama-prompt-guard-2-86m`.

### Contrato Pydantic y manejo de errores (`src/schemas/` y `src/main.py`)
- **Fuente única de verdad:** `CATEGORIAS` define las 4 categorías válidas y `TriageCategory` se construye dinámicamente sobre esa lista.
- **Distinción de errores:**
  - *No recuperables:* consulta vacía (`ValueError`) o errores de cliente/autenticación (`400`, `401`) fallan de inmediato sin gastar reintentos.
  - *Recuperables de parseo (`ValidationError`, `JSONDecodeError`):* reintenta hasta 3 veces **inyectando el error exacto en el prompt** del siguiente intento.
  - *Transitorios de API (`429`, `5xx`, `timeout`):* reintenta con **exponential backoff + jitter**.
- **Fallback automático:** si el proveedor principal agota sus intentos o falla, `run_triage` conmuta automáticamente al proveedor secundario.

---

## 7. Seguridad y Guardrails (`src/guardrails/`)

Implementados bajo un contrato único `GuardrailResult(action: allow | flag | block, severity, reasons, scores)`:

- **Guardrail de entrada (`check_input`):**
  1. Validación de longitud máxima (`2000` caracteres).
  2. Reglas regex para *prompt injection / jailbreak*, lenguaje ofensivo y detección de PII (email, tarjeta).
  3. Clasificador especializado **`meta-llama/llama-prompt-guard-2-86m`** (vía `create_llm_provider`) con umbrales configurables en `src/guardrails/config.yaml` (`allow < 0.2`, `flag >= 0.5`, `block >= 0.8`).
- **Guardrail de salida (`check_output`):**
  - Verifica que la respuesta no filtre secretos (`gsk_`, `AIza`, `system_prompt`) ni números de tarjeta.

---

## 8. Observabilidad y métricas (`src/metrics/`)

Cada ejecución (sea `ok`, `flagged`, `blocked` o `error`) se registra en modo *append-only* en `data/metrics.jsonl` sin almacenar texto en crudo (solo `input_hash` SHA-256):
- `timestamp` (UTC ISO-8601), `request_id` (UUID), `status`, `error`, `guardrail` (`action`, `severity`, `reasons`, `scores`), `model`, `prompt_version`, `tokens` (`prompt`, `completion`, `total`), `latencia` (s) y `costo_estimado` (USD según `src/metrics/pricing.yaml`).

---

## 9. Extra Credits implementados

- **Caché con hash MD5 (`data/cache.json`):** indexado por `md5(f"{prompt_version}:{query}")`. Ante consultas repetidas devuelve el `TriageResponse` cacheado sin consumir tokens (`status: "cache_hit"`, `$0.0`). Para invalidar el caché basta con eliminar `data/cache.json`.
- **Suite adversarial (`evals/adversarial.jsonl`):** 10 casos maliciosos (*prompt injection*, *jailbreak*, extracción de `system_prompt` y variables de entorno) ejecutables de forma aislada con `python -m evals.runner --adversarial` (`10/10` bloqueados, `100.0%`).
