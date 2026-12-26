# Phase 06.1 — Test report

**Date:** 2026-12-12  
**Command:** `.\.venv\Scripts\python.exe -m pytest -q`  
**Result:** **127 passed, 1 warning in 12.92 s**  
**Raw output:** `pytest_output.txt` in this directory.

---

## 1. Test environment

| Item | Value |
|---|---|
| Python | 3.12.10 (`.venv`, CPython) |
| OS | Windows 11 `10.0.28000` |
| CPU | 8 logical / 4 physical |
| RAM | 16,190 MB total, 7,872 MB available at measurement |
| GPU | none (`gpu_available: false`) |
| Device policy | CPU only |
| Model weights downloaded | **none** |
| Datasets downloaded/modified | **none** |

## 2. Test distribution

| Module | Tests | Focus |
|---|---:|---|
| `test_api.py` | 16 | `/health`, `/ready`, `/models`, `/tasks`, `/tasks/plan`, `/resources`, error envelopes, commercial blocking |
| `test_config_files.py` | 6 | DAG/model coherence, C1/C2 declarations, app constraints, no secrets |
| `test_environment.py` | 5 | Python version, PDF discovery (non-blocking), native dependency detection |
| `test_license_gate.py` | 22 | NLLB, MMS, XTTS-v2, LayoutLMv3, mBART-50 across 3 modes; fail-closed; `ensure` |
| `test_model_manager.py` | 9 | Licence-before-resource, lazy load/unload, heavy slot, CUDA refusal, dummy labelling |
| `test_module_result.py` | 7 | Contract fields, statuses, content redaction, finite metrics, serialization |
| `test_orchestrator.py` | 20 | Closure, pruning, stable order, cycles, failure isolation, disabled/missing executors, exceptions |
| `test_registry.py` | 12 | 29 records, C2 restoration, C1 status, lookups, duplicates, no hardcoded ids |
| `test_resources.py` | 14 | Real detection, 3 GB margin, 1 heavy / 4 light slots, CUDA-only refusal, idle unload |
| `test_settings.py` | 9 | YAML load, env overrides, invalid config, paths, directory creation |
| `test_ui.py` | 7 | Six sections, light mode, Mermaid, local rows, source compilation, AppTest |
| **Total** | **127** | |

## 3. Key scenarios proven

### Licence gate

- `ACADEMIC`: all five watched models allowed with explicit warnings.
- `NON_COMMERCIAL`: NLLB, MMS, XTTS-v2, LayoutLMv3 allowed; mBART-50 blocked.
- `COMMERCIAL`: all five blocked; reasons distinguish non-commercial licences
  from pending verification.
- XLM-R (unknown licence) blocked in commercial with
  `LICENSE_UNKNOWN_COMMERCIAL_BLOCKED`.
- Tesseract, BGE-M3 and BART-large-CNN allowed in commercial.
- `fail_closed: false` does **not** relax `COMMERCIAL`.
- `LicenseRestrictionError` carries model id and decision details.

### Orchestrator

- `plan(["NER"])` = `PDF_UPLOAD → PDF_EXTRACTION → TEXT_PREPROCESSING →
  LANGUAGE_DETECTION → NER`; no unrelated branch.
- Dependencies are flagged `added_as_dependency: true`.
- Cycles, self-dependencies, unknown dependencies and unknown tasks are rejected.
- A fails → B (dependant) skipped, C (independent) succeeds.
- `PARTIAL_SUCCESS` satisfies dependants.
- Exceptions are contained as `FAILED` / `MODULE_EXECUTION_ERROR`.
- Missing executor → `SKIPPED` / `NO_EXECUTOR_REGISTERED`.
- Disabled TTS → `SKIPPED` / `TASK_DISABLED`.

### Resources

- 3 GB margin is enforced to the megabyte (6,071.9 MB available < 6,072 MB
  required → refused).
- Second heavy model refused with `RESOURCE_HEAVY_SLOT_BUSY`.
- Fifth light model refused with `RESOURCE_LIGHT_SLOT_BUSY`.
- CUDA-only model refused without a real GPU.
- Unknown memory uses 512 MB + warning.
- Release and idle unload free slots.

### API

- `/ready` returns 200 with six checks, including non-blocking native tools and
  test PDF checks.
- `/models` returns 29 entries with per-model licence decisions.
- Commercial `/models` lists mBART-50, NLLB, XLM-R and XTTS-v2 as blocked.
- `/tasks/plan` returns the pruned plan and per-task feasibility.
- Unknown task → 422 `TASK_DEPENDENCY_ERROR` with `unknown_tasks`.
- Empty list / extra field → 422 `VALIDATION_ERROR`.

### Contract and safety

- `input_reference` rejects inline content keys.
- `NaN` metrics are rejected.
- Extra fields are rejected.
- JSON roundtrip preserves schema 1.0.
- No model id is hardcoded in business logic (API, orchestrator, adapters,
  runtime, core, UI).

## 4. Live smoke tests (outside pytest)

### API (uvicorn, port 8010)

```
HEALTH: ok 0.1.0 mode=ACADEMIC
READY: ready checks=6
MODELS: total=29 production=18 blocked=0
PLAN: PDF_UPLOAD -> PDF_EXTRACTION -> TEXT_PREPROCESSING -> LANGUAGE_DETECTION -> NER
```

### Streamlit (port 8511)

```
STREAMLIT HEALTH: ok
STREAMLIT HTTP: 200 bytes=7863
TITLE PRESENT: True
```

### Streamlit AppTest (headless execution of the real app)

```
EXCEPTIONS: 0
TABS: 6
TITLES: ['<div class="pdfnlp-banner">Fondation opérationnelle : config']
```

## 5. Failures encountered and fixed during implementation

| # | Failure | Cause | Fix | Re-test |
|---|---|---|---|---|
| 1 | `TypeError: can only concatenate list (not "tuple")` | `apply_env_overrides` started with `[]` then concatenated a tuple | start with `()` | passed |
| 2 | `LicenseGate.__init__() takes 2 positional arguments but 3 were given` | `fail_closed` is keyword-only; API/UI passed it positionally | pass `fail_closed=...` | passed |
| 3 | Hardcoded-id test flagged `tesseract` | UI copy named the native tool | generic copy ("outils natifs optionnels") | passed |
| 4 | `SyntaxError: invalid non-printable character U+FEFF` | PowerShell rewrite added a UTF-8 BOM to `streamlit_app.py` | stripped BOM; test scans all sources | passed |
| 5 | Streamlit `use_container_width` deprecation | API changed in 1.68 | `width="stretch"` | passed |

The final full run is 127/127 green. The only warning is
`StarletteDeprecationWarning` from `fastapi.testclient` about `httpx`; it does
not affect behaviour and is documented in remaining issues.

## 6. Coverage gaps (explicit)

- No real model inference, by design; adapters are placeholders.
- No PDF fixtures exist, so no PDF parsing/OCR integration test is possible.
- Tesseract, FFmpeg and GTK/Pango/HarfBuzz are absent; only detection is tested.
- No browser-driven Streamlit test; AppTest executes the script and the live
  server is health-checked, but no click-through automation.
- No `pytest-cov` measurement (not installed); coverage is asserted by scenario,
  not by percentage.
- No load/performance test; single-user local foundation only.
