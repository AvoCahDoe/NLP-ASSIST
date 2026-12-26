# Task orchestrator guide

The orchestrator turns a set of requested capabilities into a pruned,
deterministic DAG and executes it with strict failure isolation.

## `configs/tasks.yaml`

```yaml
schema_version: "1.0"
tasks:
  - name: "NER"
    module: "M05"
    description: "Reconnaissance des entites nommees"
    dependencies: ["TEXT_PREPROCESSING", "LANGUAGE_DETECTION"]
    outputs: ["entities"]
    enabled: true
```

Fields:

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | Unique task id |
| `module` | yes | Module code (`M01`…`M11`) |
| `description` | no | Human-readable French description |
| `dependencies` | no | Direct prerequisites, must exist |
| `outputs` | no | Declared output keys |
| `enabled` | no (default `true`) | `false` means explicit skip in execution |

The file contains 18 tasks. `TEXT_TO_SPEECH` is disabled by default.

## DAG validation (at load time)

`TaskGraph` rejects:

- duplicate task names (`ConfigurationError`);
- unknown dependencies (`TaskDependencyError`);
- self-dependencies (`TaskDependencyError`);
- cycles (`TaskDependencyError` with the cycle path in `details.cycle`).

Topological order uses Kahn's algorithm with declaration index as tie-break, so
the same file always produces the same order.

## Planning

`graph.plan(["NER"])`:

1. Reject empty requests and unknown task names.
2. Deduplicate requests while preserving order.
3. Compute the transitive dependency closure.
4. Prune every task outside the closure (e.g. no OCR, summarisation or
   translation branch for NER).
5. Emit `PlannedTask` entries with `explicitly_requested` and
   `added_as_dependency` flags.
6. Add `TASK_DISABLED:<name>` warnings for disabled tasks.
7. Return `ExecutionPlan` with `tasks`, `order`, `edges`, `warnings`.

Example result for `["NER"]`:

```
PDF_UPLOAD
→ PDF_EXTRACTION
→ TEXT_PREPROCESSING
→ LANGUAGE_DETECTION
→ NER
```

`PDF_EXTRACTION` is added as a dependency even if not requested.

## Execution

`Orchestrator.execute(plan, context=...)` walks `plan.order` and records one
`ModuleResult` per task.

Order of checks per task:

1. `enabled: false` → `SKIPPED` / `TASK_DISABLED`.
2. Any dependency not in `SUCCESS`/`PARTIAL_SUCCESS` → `SKIPPED` /
   `DEPENDENCY_NOT_SATISFIED`.
3. No executor → `SKIPPED` / `NO_EXECUTOR_REGISTERED`.
4. Executor called; non-`ModuleResult` return → `FAILED`.
5. `PdfNlpError` → `FAILED` with the error code.
6. Any other exception → contained `FAILED` / `MODULE_EXECUTION_ERROR`.

### Failure isolation

```mermaid
graph LR
  A[Task A - FAILED] --> B[Task B - SKIPPED]
  C[Task C - SUCCESS]
```

A failure propagates only along edges. Independent branches continue. This is
covered by `tests/test_orchestrator.py`.

### Context

Executors receive:

```python
{
  "execution_id": "exec-…",
  "started_at": "2026-…",
  "results": {"PDF_UPLOAD": ModuleResult(...), ...},
  # plus caller-provided keys such as license_mode
}
```

The `results` map is updated incrementally so a module can consume previous
outputs without global state.

## Explicit refusals

| Code | Where | Behaviour |
|---|---|---|
| `TTS_DISABLED` | `TEXT_TO_SPEECH` | `SKIPPED`, explicit warning |
| `CONSTITUENCY_UNAVAILABLE` | `CONSTITUENCY_PARSING` | `SKIPPED`, explicit warning |
| `NO_EXECUTOR_REGISTERED` | any task | `SKIPPED`, never fake output |
| `PLACEHOLDER_EXECUTOR` | phase 06.1 | `SKIPPED`, `placeholder: true` |

These are intentional: the architecture forbids silent omissions.

## API usage

### Request

```http
POST /tasks/plan
Content-Type: application/json

{"tasks": ["NER"]}
```

### Response (abridged)

```json
{
  "schema_version": "1.0",
  "license_mode": "ACADEMIC",
  "plan": {
    "requested": ["NER"],
    "order": ["PDF_UPLOAD", "PDF_EXTRACTION", "TEXT_PREPROCESSING",
              "LANGUAGE_DETECTION", "NER"],
    "tasks": [
      {"name": "PDF_EXTRACTION", "added_as_dependency": true, "order": 1}
    ],
    "edges": [["PDF_UPLOAD", "PDF_EXTRACTION"]]
  },
  "feasibility": {
    "NER": {
      "available": true,
      "selected_model": "xlm-roberta-base",
      "blocked_models": [],
      "models": [{"model_id": "xlm-roberta-base", "allowed": true}]
    }
  },
  "warnings": [],
  "resource_snapshot": {"gpu_available": false, "ram_available_mb": 7871.6}
}
```

In `COMMERCIAL` mode, a task whose available models are all blocked gets
`available: false` and a `LICENSE_*` reason. A disabled task gets
`TASK_DISABLED`.

`POST /tasks/plan` never executes anything. Phase 06.1 exposes no execution
endpoint.

## Extending the graph

1. Add a task to `configs/tasks.yaml` with existing dependencies.
2. Reference it from at least one registry record (`tasks:` list).
3. Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_orchestrator.py tests\test_config_files.py -q
```

The graph, API `/tasks`, UI selection and Mermaid diagram update automatically.
