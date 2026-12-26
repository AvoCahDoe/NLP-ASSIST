# Foundation architecture (Phase 06.1)

## Goals

Provide a tested, dependency-inverted skeleton on which later phases add real
NLP modules without reworking configuration, licences, orchestration or API
contracts. Every layer is importable and testable on a CPU-only machine with no
model weights.

## Layers and dependency direction

```mermaid
graph TD
  UI[Streamlit UI - ui/] --> API[FastAPI - api/]
  API --> ORCH[Orchestrator - orchestration/]
  ORCH --> ADAPT[Adapters - adapters/]
  ADAPT --> MM[Model manager - runtime/]
  MM --> GATE[Licence gate - registry/]
  MM --> RES[Resource manager - runtime/]
  GATE --> REG[Model registry - registry/]
  REG --> CONF[Settings - core/]
  RES --> CONF
  ORCH --> CONTRACT[ModuleResult - contracts/]
  ADAPT --> CONTRACT
  UI -. API down .-> CONF
  UI -. local fallback .-> REG
```

Rules:

- `contracts/` depends on nothing but pydantic.
- `core/` has no dependency on registry, runtime or API.
- `registry/` depends on `core/` only.
- `runtime/` may depend on `core/`, `registry/` and `adapters/base.py`.
- `orchestration/` depends on `contracts/`, `core/` and the graph model.
- `api/` wires everything; it is the only place where an application state is
  assembled.
- `ui/` only talks HTTP to the API, with a read-only local fallback.

## Components

| Component | File | Responsibility |
|---|---|---|
| Settings | `core/settings.py` | YAML load, env overrides, validation, path resolution |
| Errors | `core/errors.py` | Stable codes + HTTP statuses |
| Logging | `core/logging_config.py` | Rotating logs, log-safe payload summary |
| Test assets | `core/test_assets.py` | Detect the 3 optional test PDFs, never download |
| Contract | `contracts/module_result.py` | Single result envelope |
| Registry | `registry/model_registry.py` | Declarative model records, lookup, counts |
| Licence gate | `registry/license_gate.py` | Mode-aware allow/block decisions |
| Adapters | `adapters/base.py`, `adapters/dummy.py` | Lifecycle contract + placeholders |
| Task graph | `orchestration/task_graph.py` | Validation, cycles, pruning, order |
| Orchestrator | `orchestration/orchestrator.py` | Execution, isolation, statuses |
| Resources | `runtime/resources.py` | Hardware snapshot, admission, slots, idle unload |
| Model manager | `runtime/model_manager.py` | Licence → resource → adapter lifecycle |
| Native deps | `runtime/dependencies.py` | Tesseract/FFmpeg/GTK detection |
| API | `api/app.py` | Endpoints, error envelopes, state wiring |
| UI | `ui/streamlit_app.py` | French six-section light-mode dashboard |

## Request lifecycle (`POST /tasks/plan`)

```mermaid
sequenceDiagram
  participant U as UI / client
  participant A as FastAPI
  participant G as TaskGraph
  participant R as Registry
  participant L as LicenceGate
  participant M as ResourceManager
  U->>A: POST /tasks/plan {tasks:["NER"]}
  A->>G: plan(requested)
  G-->>A: closure + deterministic order + warnings
  loop each planned task
    A->>R: production models for task
    A->>L: evaluate each licence
    A->>M: evaluate_load(selected model)
  end
  A-->>U: plan + feasibility + warnings + snapshot
```

Planning never executes a module. Execution is only reachable through the
orchestrator API used by tests and future phases.

## Licence gating

`LicenseGate.evaluate` returns a `LicenseDecision` with `allowed`, `reason`,
`registry_status`, `effective_status`, `warnings`. `NOT_VERIFIED` is surfaced as
`LICENSE_UNKNOWN`. `COMMERCIAL` is fail-closed. `ModelManager.get_or_load`
calls `gate.ensure` **before** touching the resource manager, which makes the
“blocked models never load silently” invariant structural, not conventional.

## Resource model

- Hardware is measured with `psutil`; GPU is reported only when `nvidia-smi`
  answers with a device name.
- Admission requires `available_ram >= estimated_model_ram + 3 GB`.
- At most 1 heavy model (`memory_est_mb >= 300` or CUDA-only) and 4 light
  models simultaneously.
- Loading is lazy; `unload_idle` releases slots after 600 s by default.
- Unknown memory estimates are admitted with a conservative 512 MB assumption
  and an explicit warning.
- CUDA-only records are refused when no real GPU exists.

## Failure semantics

- `TaskGraph` rejects unknown tasks/dependencies, self-dependencies and cycles
  before execution.
- A failed or skipped dependency blocks only its transitive dependants.
  Independent branches continue.
- Unexpected executor exceptions are contained and converted into a `FAILED`
  `ModuleResult` with `MODULE_EXECUTION_ERROR`.
- Missing executors produce `SKIPPED` (`NO_EXECUTOR_REGISTERED`), never fake
  success.
- Disabled tasks produce `SKIPPED` (`TASK_DISABLED`).
- TTS and constituency parsing are deliberately refused with `TTS_DISABLED`
  and `CONSTITUENCY_UNAVAILABLE`.

## API error envelope

```json
{"error": {"code": "TASK_DEPENDENCY_ERROR", "message": "...", "details": {}}}
```

Codes: `CONFIGURATION_ERROR` (500), `MODEL_NOT_FOUND` (404),
`LICENSE_RESTRICTION` (403), `RESOURCE_UNAVAILABLE` (503),
`TASK_DEPENDENCY_ERROR` (422), `MODULE_EXECUTION_ERROR` (500),
`VALIDATION_ERROR` (422).

## Architecture inconsistencies addressed

- **C1**: mBART-50 is `LICENSE_PENDING_VERIFICATION`; blocked in commercial.
- **C2**: mT5-base, opus-mt-ar-fr, SVM and Benepar are present in the registry,
  overriding the incomplete `PRODUCTION_MODELS_MATRIX.csv` with
  `FINAL_MODEL_DECISION_MATRIX.csv` as authoritative.
- Old `ANALYSIS/` reports are untouched; the resolution lives in the new config
  and in these docs.

## Deliberate non-goals

No PDF parsing, OCR, NER, translation, summarisation, embeddings, ASR or TTS
implementation. No weights, no training, no downloads, no GPU simulation.
