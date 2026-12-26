# PDF NLP Assistant — Foundation (Phase 06.1)

Foundation layer of the PDF NLP Assistant: configuration, declarative model
registry, licence gating, module contract, task DAG orchestrator, resource
manager, FastAPI API and a French Streamlit UI.

> **Phase 06.1 delivers infrastructure only.** No PDF is parsed, no OCR is run,
> no model weight is downloaded and no NLP inference is performed. Every model
> execution path is a placeholder that returns `SKIPPED` with an explicit
> warning. This is deliberate and tested.

## What is implemented

| Area | Status |
|---|---|
| Dedicated `.venv` (Python 3.12.10) with pinned/locked dependencies | Done |
| YAML configuration + `PDFNLP_*` environment overrides | Done |
| Declarative registry — 29 models/tools/libraries (18 production, 11 academic) | Done |
| Licence modes `ACADEMIC`, `NON_COMMERCIAL`, `COMMERCIAL` + fail-closed gate | Done |
| `ModuleResult` contract (statuses, warnings, errors, execution metadata) | Done |
| 18-task DAG with pruning, cycle detection, deterministic order | Done |
| Orchestrator with dependency failure isolation and explicit skips | Done |
| Real hardware detection, 3 GB RAM safety margin, max 1 heavy model, lazy load | Done |
| FastAPI: `/health`, `/ready`, `/models`, `/tasks`, `/tasks/plan`, `/resources` | Done |
| Streamlit UI (French, light mode, 6 sections, API-down fallback) | Done |
| 127 automated tests (unit + integration, CPU only, no weights) | Done |
| C1 (mBART-50 pending licence) and C2 (missing models) resolved declaratively | Done |

## Explicit non-goals

- No real PDF extraction, OCR, NER, POS, translation, summarisation, embeddings,
  speech or export feature.
- No training, fine-tuning, model download or dataset download.
- No modification of `DATASETS/` or of previous phase reports.
- No GPU simulation: this machine has no NVIDIA GPU and the code reports
  `gpu_available: false`.
- No `DummyAdapter` result may be presented as a real model output; every such
  result carries `placeholder: true` and `real_inference: false`.

## Quickstart (Windows PowerShell)

```powershell
# 1. Dedicated virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# 2. Dependencies (loose constraints) or exact lock
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# .\.venv\Scripts\python.exe -m pip install -r requirements.lock

# 3. Editable install of the package
.\.venv\Scripts\python.exe -m pip install -e .

# 4. Environment report (measured, writes ANALYSIS/IMPLEMENTATION/PHASE_06_1/)
.\.venv\Scripts\python.exe scripts\environment_report.py

# 5. API (terminal 1)
.\.venv\Scripts\python.exe -m uvicorn pdf_nlp_assistant.api.app:app --host 127.0.0.1 --port 8000

# 6. UI (terminal 2)
.\.venv\Scripts\streamlit.exe run src\pdf_nlp_assistant\ui\streamlit_app.py

# 7. Tests
.\.venv\Scripts\python.exe -m pytest -q
```

Never use the global Python: every command above targets `.venv`.

## Measured environment (2026-12-12)

| Item | Value |
|---|---|
| OS | Windows 11 (`Windows-11-10.0.28000-SP0`) |
| Python | 3.12.10 (`.venv`, CPython) |
| CPU | 8 logical / 4 physical |
| RAM | 16,190 MB total, ~7,872 MB available at measurement |
| Disk free | ~105.8 GB |
| GPU | **none** (`nvidia-smi` absent, `gpu_available: false`) |
| FastAPI / Streamlit | 0.168.0 / 1.68.0 |
| NumPy / pandas | 2.5.5 / 3.1.2 |
| Tesseract / FFmpeg / GTK | all absent (non-blocking, reported by `/ready`) |
| Test PDFs (native, scanned, Arabic RTL) | absent — none downloaded |

The full snapshot is in
`ANALYSIS/IMPLEMENTATION/PHASE_06_1/environment_report.json`.

## Project layout

```
configs/
  app.yaml            # application, storage, logging, resources, licences
  models.yaml         # 29 registry entries (declarative, no weights)
  tasks.yaml          # 18-task DAG
src/pdf_nlp_assistant/
  core/               # errors, settings, logging, test-asset discovery
  contracts/          # ModuleResult / ModuleStatus
  registry/           # model registry + licence gate
  adapters/           # adapter interface, placeholder adapter/executors
  orchestration/      # task graph (DAG) + orchestrator
  runtime/            # hardware detection, resource manager, model manager
  api/                # FastAPI application
  ui/                 # Streamlit application (French, light mode)
tests/                # 127 tests
scripts/              # environment_report.py
docs/                 # architecture, configuration, registry, contracts, DAG
storage/              # runtime data (git-ignored, placeholders kept)
logs/                 # rotating logs (git-ignored)
.venv/                # dedicated virtual environment (git-ignored)
```

## Licence modes

Set `PDFNLP_LICENSES__MODE` or edit `configs/app.yaml`.

| Registry status | ACADEMIC | NON_COMMERCIAL | COMMERCIAL |
|---|---|---|---|
| `VERIFIED`, `commercial_use: true` | allowed | allowed | allowed |
| `VERIFIED`, `commercial_use: false` | allowed + warning | allowed + warning | **blocked** |
| `NOT_VERIFIED` / `LICENSE_UNKNOWN` | allowed + warning | **blocked** (fail-closed) | **blocked** |
| `LICENSE_PENDING_VERIFICATION` | allowed + warning | **blocked** | **blocked** |

`COMMERCIAL` is always fail-closed, even if `fail_closed: false` is set.
Blocked models never reach the adapter layer, and the API reports them in
`blocked_models`.

### C1 / C2 resolution

- **C1 — mBART-50 licence:** registered as `LICENSE_PENDING_VERIFICATION` with
  `commercial_use: null`; never allowed in `COMMERCIAL`, usable in `ACADEMIC`
  with an explicit warning.
- **C2 — incomplete production matrix:** `mT5-base`, `opus-mt-ar-fr`,
  `svm-linear` and `benepar` are restored in `configs/models.yaml` and covered
  by tests. Existing older reports were not edited.

## Documentation

- [Foundation architecture](docs/FOUNDATION_ARCHITECTURE.md)
- [Configuration guide](docs/CONFIGURATION_GUIDE.md)
- [Model registry guide](docs/MODEL_REGISTRY_GUIDE.md)
- [ModuleResult contract](docs/MODULE_RESULT_CONTRACT.md)
- [Task orchestrator guide](docs/TASK_ORCHESTRATOR_GUIDE.md)

## Known limitations

1. No real NLP pipeline: every executor is a placeholder or explicit refusal.
2. No test PDFs are present; PDF-related integration tests are deferred.
3. Tesseract, FFmpeg and GTK/Pango/HarfBuzz are absent; detection and messages
   exist, features are deferred.
4. No GPU: CUDA-only models (e.g. MMS ASR) are refused by the resource manager.
5. Heavy models are not auto-evicted to run another heavy model; the second
   load is refused (resource safety over throughput in this phase).
6. The UI runs against the API but falls back to read-only local configuration
   when the API is unavailable; write actions require the API.
7. `streamlit run` launches the real UI; automated coverage uses
   `streamlit.testing.v1.AppTest` (6 tabs, zero exceptions).
"# NLP-ASSIST" 
