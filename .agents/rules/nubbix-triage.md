# Reglas del Agente — Proyecto Nubbix AI Triage

## Contexto y objetivo

Construir una CLI en Python para automatizar el triaje de soporte de **Nubbix** (LATAM), recibiendo una consulta en texto libre y devolviendo un JSON validado con `{answer, confidence, category, actions}` donde `category` es `billing`, `technical`, `account` u `other`. Consultar `proyectoIA.md` ante dudas de alcance o entregables.

## Estilo de trabajo y aprendizaje (Paso a paso)

- **Avance incremental:** Implementá de a un paso o componente pequeño por vez. Explicá brevemente las decisiones de diseño y esperá confirmación antes de avanzar al siguiente bloque.
- **Simplicidad y claridad:** Mantené archivos cortos, nombres explícitos y responsabilidades separadas (`llm/`, `schemas/`, `guardrails/`, `metrics/`, `main.py`). No crees frameworks propios ni abstracciones prematuras.
- **No tocar lo no pedido:** No agregues funcionalidades extra ni _extra credits_ hasta que el flujo principal funcione de punta a punta.

## Estándares técnicos obligatorios

- **Multi-proveedor LLM:** Abstracción simple (`LLMProvider`) con al menos 2 proveedores configurables por variables de entorno (nunca keys hardcodeadas).
- **Prompts en YAML:** Guardar prompts versionados en `prompts/*.yaml` (mínimo 2 versiones comparables en evals), nunca hardcodeados en Python.
- **Contrato y reintentos:** Validar salida con Pydantic y aplicar reintentos automáticos ante respuestas inválidas o mal formateadas.
- **Seguridad:** Incluir al menos un guardrail de entrada (moderación / detección de prompt injection) y uno de salida.
- **Observabilidad:** Registrar en `data/metrics.jsonl` (append-only) `timestamp`, `tokens` (`prompt`, `completion`, `total`), `latencia` (s) y `costo_estimado` (USD) de forma reproducible.
- **Evals:** Dataset en `evals/dataset.jsonl` (mínimo 30 casos) y runner ejecutable por comando (`evals/runner.py`, script simple) con métrica global y por categoría.

```[cite: 1]

---

### 3. Plan recomendado para llevarlo a cabo

1. **Base del repo y configuración (Paso 1)**
   * Crear estructura simple (`src/`, `prompts/`, `evals/`, `data/`), `.env.example`, `requirements.txt` y `.gitignore`[cite: 1].
   * Definir el esquema Pydantic `{answer, confidence, category, actions}` y el registro append-only en `data/metrics.jsonl`[cite: 1].
2. **Flujo mínimo viable por CLI con 1 proveedor (Paso 2)**
   * Crear la interfaz `LLMProvider`, una implementación inicial y `prompts/v1_zeroshot.yaml`[cite: 1].
   * Conectar `src/main.py` para aceptar texto por CLI, validar con Pydantic, reintentar si falla el parseo y guardar métricas[cite: 1].
3. **Segundo proveedor y guardrails básicos (Paso 3)**
   * Agregar el segundo proveedor configurable por entorno y manejo explícito de errores/rate limits[cite: 1].
   * Incorporar guardrail de entrada (detección de *prompt injection* / moderación) y guardrail de salida[cite: 1].
4. **Dataset, runner de evals y comparación de prompts (Paso 4)**
   * Armar `evals/dataset.jsonl` con al menos 30 casos etiquetados cubriendo las 4 categorías y casos borde[cite: 1].
   * Crear `evals/runner.py` (script directo, sin framework de testing), probar al menos una segunda versión de prompt (`prompts/v2_...yaml`) y comparar métricas globales y por categoría[cite: 1].
5. **Cierre, documentación y bonus opcional (Paso 5)**
   * Redactar `README.md` con instalación, ejecución limpia desde cero, justificación de prompting/proveedores y tabla de resultados[cite: 1].
   * Si querés sumar valor extra, agregar `evals/adversarial.jsonl` (10 casos maliciosos) o un *extra credit* (como caché MD5 o comparativa de modelos) y verificar todo en una ejecución limpia[cite: 1].
```
