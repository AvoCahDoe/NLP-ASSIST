# Phase 06.1 — Validation log

**Date:** 2026-12-12  
This log records the commands actually run and the measured results. Nothing
below is simulated.

---

## 1. Initial state inspection

```powershell
py -3.12 -c "import sys, platform; print(sys.version); print(platform.platform())"
```

Observed:

```
3.12.10 (tags/v3.12.10:0cc8128, Apr  8 2025, 12:21:36) [MSC v.1943 64 bit (AMD64)]
Windows-11-10.0.28000-SP0
```

- No `.venv` existed.
- No `src/`, `configs/`, tests or docs existed for the foundation.
- Global Python had some packages (psutil, httpx, numpy, torch) but **not**
  pydantic, fastapi, streamlit or pytest. No global install was used for the
  project.

## 2. Virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Observed: pip upgraded from 25.0.1 to 26.3.1; `.venv\Scripts\python.exe`
exists and is used for every subsequent command.

## 3. Dependency installation

```powershell
.\.venv\Scripts\python.exe -m pip install "pydantic>=2.7,<3" "pydantic-settings>=2.3,<3" `
  "fastapi>=0.115,<1" "uvicorn>=0.30,<1" "pyyaml>=6,<7" "python-dotenv>=1.0,<2" `
  "psutil>=6,<8" "streamlit>=1.40,<2" "httpx>=0.27,<1" "pytest>=8,<9"
```

Installed and verified via `importlib.metadata` (see
`environment_report.json`):

| Package | Version |
|---|---|
| fastapi | 0.168.0 |
| uvicorn | 0.56.0 |
| pydantic | 2.14.4 |
| pydantic-settings | 2.16.4 |
| PyYAML | 6.0.4 |
| python-dotenv | 1.2.4 |
| psutil | 7.2.2 |
| httpx | 0.29.0 |
| streamlit | 1.68.0 |
| pytest | 8.4.2 |
| pandas | 3.1.2 |
| numpy | 2.5.5 |
| pyarrow | 26.0.1 |

```powershell
.\.venv\Scripts\python.exe -m pip freeze --exclude-editable > requirements.lock
```

Observed: 52 exact pins written.

## 4. Editable install

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
```

Observed: `Successfully installed pdf-nlp-assistant-0.1.0`.

## 5. First import smoke test and fixes

### 5.1 Settings

First attempt:

```
TypeError: can only concatenate list (not "tuple") to list
```

in `apply_env_overrides`. Cause: path accumulator started as `[]` and a tuple
was concatenated. Fixed to start with `()`. Re-ran: settings loaded,
`ACADEMIC`, project root resolved.

### 5.2 Registry and graph

Observed after the settings fix:

```
registry 29 {'total': 29, 'production': 18, 'academic': 11,
             'verified_license': 21, 'unverified_license': 8}
graph 18 ['PDF_UPLOAD', 'PDF_EXTRACTION', 'OCR', 'PDF_LAYOUT', 'TEXT_PREPROCESSING']
plan ['PDF_UPLOAD', 'PDF_EXTRACTION', 'TEXT_PREPROCESSING',
      'LANGUAGE_DETECTION', 'TRANSLATION']
mbart commercial False
hw 8 15.81 False
```

### 5.3 API import

First attempt:

```
TypeError: LicenseGate.__init__() takes 2 positional arguments but 3 were given
```

Cause: `fail_closed` is keyword-only. Fixed all call sites to
`LicenseGate(mode, fail_closed=...)`.

After fix:

```
api routes ['/', '/docs', '/docs/oauth2-redirect', '/health', '/models',
            '/openapi.json', '/ready', '/redoc', '/resources', '/tasks', '/tasks/plan']
health 200
ready 200
models 200 {'total': 29, 'production': 18, 'academic': 11,
            'verified_license': 21, 'unverified_license': 8,
            'returned': 29, 'blocked_in_mode': 0, 'loadable_now': 0}
plan 200 ['PDF_UPLOAD', 'PDF_EXTRACTION', 'TEXT_PREPROCESSING',
          'LANGUAGE_DETECTION', 'TRANSLATION']
```

## 6. Test runs

### 6.1 First full run

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Result: **126 passed, 1 failed** in 113.58 s (cold caches). Failure:
`test_no_hardcoded_model_ids_in_business_logic` flagged `tesseract` in UI copy.
Fixed by making the copy generic. Re-ran `test_registry.py`: 12 passed.

### 6.2 After UI width update and AppTest addition

A PowerShell rewrite introduced a UTF-8 BOM in `streamlit_app.py`, producing:

```
SyntaxError: invalid non-printable character U+FEFF
```

The BOM was stripped from all project text files (one file affected).
`use_container_width=True` was replaced by `width="stretch"` (Streamlit 1.68
deprecation).

### 6.3 Final full run

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Result:

```
127 passed, 1 warning in 12.92s
```

Warning: `StarletteDeprecationWarning` from `fastapi.testclient` regarding
`httpx`. Non-blocking.

Raw output: `pytest_output.txt`.

### 6.4 Distribution of the 127 tests

```
tests/test_api.py              16
tests/test_config_files.py      6
tests/test_environment.py       5
tests/test_license_gate.py     22
tests/test_model_manager.py     9
tests/test_module_result.py     7
tests/test_orchestrator.py     20
tests/test_registry.py         12
tests/test_resources.py        14
tests/test_settings.py          9
tests/test_ui.py                7
```

## 7. Live API validation (uvicorn, port 8010)

```powershell
.\.venv\Scripts\python.exe -m uvicorn pdf_nlp_assistant.api.app:app `
  --host 127.0.0.1 --port 8010
```

Then `Invoke-RestMethod` on `/health`, `/ready`, `/models` and
`POST /tasks/plan` with `{"tasks":["NER"]}`:

```
HEALTH: ok 0.1.0 mode=ACADEMIC
READY: ready checks=6
MODELS: total=29 production=18 blocked=0
PLAN: PDF_UPLOAD -> PDF_EXTRACTION -> TEXT_PREPROCESSING -> LANGUAGE_DETECTION -> NER
```

The server process was stopped after the checks.

## 8. Live Streamlit validation (port 8511)

```powershell
.\.venv\Scripts\streamlit.exe run src\pdf_nlp_assistant\ui\streamlit_app.py `
  --server.port 8511 --server.headless true
```

Observed:

```
STREAMLIT HEALTH: ok
STREAMLIT HTTP: 200 bytes=7863
TITLE PRESENT: True
```

Headless script execution with `streamlit.testing.v1.AppTest`:

```
EXCEPTIONS: 0
TABS: 6
TITLES: ['<div class="pdfnlp-banner">Fondation opérationnelle : config']
```

## 9. Environment report

```powershell
.\.venv\Scripts\python.exe scripts\environment_report.py
```

Measured:

| Item | Value |
|---|---|
| Python | 3.12.10, venv = true |
| Executable | `…\PDF_NLP_ASSISTANT\.venv\Scripts\python.exe` |
| OS | Windows 11, `10.0.28000` |
| CPU | 8 logical, 4 physical |
| RAM | 16,190.28 MB total, 7,871.6 MB available |
| Disk free | 105.77 GB |
| GPU | none, `gpu_source: none`, `gpu_available: false` |
| Tesseract | absent |
| FFmpeg | absent |
| GTK/Pango/HarfBuzz | absent (Pango and HarfBuzz missing) |
| Test PDFs | 3 categories expected, 0 found |

Output file:
`ANALYSIS/IMPLEMENTATION/PHASE_06_1/environment_report.json`.

## 10. Test PDF check (no download)

Searched:

```
tests/fixtures/pdfs
tests/fixtures
data/test_pdfs
storage/test_pdfs
```

Found: **none**. Categories missing: `native_text`, `scanned`, `arabic_rtl`.
Message produced by the code:

> PDF de test absents (aucun telechargement effectue): native_text, scanned,
> arabic_rtl. La fondation reste testable sans eux.

No download was attempted; the foundation tests do not depend on these files.

## 11. Scope guard checks

- `DATASETS/` untouched (read-only use in earlier phases; no write in 06.1).
- No prior report edited.
- No model weight or dataset downloaded.
- No GPU reported available.
- No training/fine-tuning launched.
- No Phase 06.2 feature implemented.
- All 29 registry entries are metadata only; `storage/models/` is empty.
- `DummyAdapter` output is always `SKIPPED`, `placeholder: true`,
  `real_inference: false`.

## 12. Final verdict

**PASS WITH LIMITATIONS** — all Phase 06.1 acceptance criteria pass; the
limitations are the expected missing external assets (test PDFs, native tools,
GPU) plus tracked technical debt. See `PHASE_06_1_REMAINING_ISSUES.md`.
