# Phase 06.3 — Python Environment Recovery Report

**Date:** 2026-12-13  
**Final verdict: ENVIRONMENT RECOVERED WITH LIMITATIONS**

## 1. Summary

The old `.venv` did not launch in the restricted command context. Its `pyvenv.cfg` referenced Python 3.12.10. A broader Windows installation search found that Python at the referenced path, along with Python 3.15 and the Python launcher. Python 3.12.10 runs as 64-bit AMD64 with pip 26.3. The executable was accessible when run with the required filesystem permission; default sandbox execution could not see it.

As required, the old environment was preserved at `.venv_recovery_backup_20261213`; it was not deleted. A fresh `.venv` was created at the project path using Python 3.12.10. Declared project requirements were installed using `requirements.txt` constrained by `requirements.lock`, and the project was installed editable so its `src/` package could be imported. No model weights or datasets were downloaded.

The environment now runs the project and tests. Phase 06.1 and 06.2 suites pass. Phase 06.3 and full regression each have the same two failures because NLTK and spaCy are not declared by the project and consequently were not installed into the fresh environment. This is an environment/dependency declaration gap; no M04–M08 source or tests were changed.

## 2. Initial diagnosis and interpreter search

### Existing venv

The old `.venv/pyvenv.cfg` contained:

```text
home = C:\Users\USER\AppData\Local\Programs\Python\Python312
version = 3.12.10
executable = C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe
```

The initial verification attempt failed with `No Python at '"C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe"'`. The old venv could not be used in the restricted command context.

### Windows search results

Checked `where.exe python`, `where.exe py`, `Get-Command python -All`, `Get-Command py -All`, PATH, common `LOCALAPPDATA` and Program Files locations, PythonCore registry keys, Python uninstall entries, the Python Launcher directory and the Local Python installation directory. The ordinary sandbox view returned access errors for some user installation paths, so those paths were inspected with read-only elevated access.

Found:

| Interpreter | Location / evidence | Status |
|---|---|---|
| Python 3.12.10 | `C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe`; PythonCore registry 3.12 and installed-component entries | Required version; runs successfully |
| Python 3.15 | `C:\Users\USER\AppData\Local\Python\pythoncore-3.15-64\python.exe`; `py.exe -0p` marks it current/default | Present, not selected because the project venv and requirement target 3.12 |
| Python Launcher | `C:\Users\USER\AppData\Local\Programs\Python\Launcher\py.exe` | Present; `py.exe -0p` listed 3.15 and 3.12 |

Python 3.12.10 reported `MSC v.1943 64 bit (AMD64)`, `bits=64`, and pip 26.3. It is executable and compatible with `requires-python = ">=3.12"` in `pyproject.toml`. No other Python version was selected.

## 3. Recovery steps

1. Verified the existing `.venv` and checked that the backup destination did not already exist.
2. Moved the old environment intact to `.venv_recovery_backup_20261213` inside the project.
3. Created a new `.venv` with the already-installed Python 3.12.10. The resulting `.venv/pyvenv.cfg` points to that interpreter and states `version = 3.12.10`.
4. Installed declared dependencies with:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install --disable-pip-version-check --no-input -r requirements.txt -c requirements.lock
   ```

   The package output used cached wheels and the exact lock versions. Direct requirements include FastAPI, Uvicorn, Pydantic, pydantic-settings, PyYAML, python-dotenv, psutil, httpx, Streamlit, python-multipart, pytest, pypdf, pdfplumber, pytesseract, reportlab and python-bidi. Resolved versions are recorded in `requirements.lock` and the fresh venv's `pip freeze` output; key versions appear below.
5. The first test attempt then reported `ModuleNotFoundError: No module named 'pdf_nlp_assistant'`, because this is a `src/`-layout project and the project package itself had not yet been installed. Installed the project editable, without reinstalling runtime dependencies:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install --disable-pip-version-check --no-input --no-deps -e .
   ```

   `pyproject.toml` declares setuptools and wheel as build-system requirements; pip built and installed the editable package successfully.

No dependency manifest, application code, test, dataset or existing report was edited. NLTK and spaCy were **not** installed because they are absent from `requirements.txt`, `requirements.lock` and `pyproject.toml` dependency declarations. Heavy or model-serving libraries were not installed.

## 4. Environment validation

| Check | Result |
|---|---|
| Python | 3.12.10, 64-bit AMD64; executable is `.venv\Scripts\python.exe` |
| pip in fresh venv | 25.0.1 |
| FastAPI | 0.168.0, import OK |
| Streamlit | 1.68.0, import OK |
| Pydantic | 2.14.4, import OK |
| pytest | 8.4.2, import OK |
| PDF direct packages | pypdf 6.21.4, pdfplumber 0.11.11, pytesseract 0.3.13, reportlab 4.5.1, python-bidi 0.6.12; import specs available |
| Project package | Editable install `pdf-nlp-assistant==0.1.0`; import succeeds through tests and live app startup |
| NLTK | Not installed in fresh venv; not declared by project |
| spaCy | Not installed in fresh venv; not declared by project |
| PyTorch / Stanza / Transformers / Benepar / tokenizers | Not installed; not declared by project |
| WordNet | Unavailable: NLTK is absent and no corpus was provisioned; no download attempted |
| Local model weights | None in `storage/models/` (only `.gitkeep`) |

The old venv's site-packages had NLTK 3.10.4 and spaCy 3.8.21 metadata, but those packages were not declared. Their presence in the backup does not make them part of the recovered environment's supported dependency set.

## 5. Test execution

All test commands below were run in the recovered venv after the editable package install. The Phase 06.3 test command also included `test_ui.py` so UI integration was exercised with that phase.

| Scope | Command | Result |
|---|---|---|
| Phase 06.1 foundation | `.\.venv\Scripts\python.exe -m pytest tests/test_api.py tests/test_config_files.py tests/test_environment.py tests/test_license_gate.py tests/test_model_manager.py tests/test_module_result.py tests/test_orchestrator.py tests/test_registry.py tests/test_resources.py tests/test_settings.py tests/test_ui.py -q` | **127 passed**, 1 warning, 19.63 s |
| Phase 06.2 PDF | `.\.venv\Scripts\python.exe -m pytest tests/test_documents_api.py tests/test_pdf_extraction.py tests/test_pdf_ingestion.py tests/test_pdf_layout.py tests/test_pdf_ocr.py -q` | **51 passed**, 1 warning, 10.90 s |
| Phase 06.3 linguistic + UI | `.\.venv\Scripts\python.exe -m pytest tests/test_linguistic_preprocessing.py tests/test_linguistic_language.py tests/test_linguistic_ner.py tests/test_linguistic_pos.py tests/test_linguistic_parsing.py tests/test_linguistic_pipeline.py tests/test_linguistic_api.py tests/test_ui.py -q` | **87 passed, 2 failed**, 1 warning, 42.87 s |
| Full project regression | `.\.venv\Scripts\python.exe -m pytest -q` | **258 passed, 2 failed**, 1 warning, 44.31 s |

The two reproducible failures are:

1. `tests/test_linguistic_preprocessing.py::test_stemming_and_lemmatization_provenance` — expects an English Snowball stem for `running`; `stem_token` returns `None` without NLTK.
2. `tests/test_linguistic_ner.py::test_academic_demos_are_separated` — expects the spaCy Matcher academic demo to be available; it is unavailable without spaCy.

The test suite otherwise passed, including PDF upload/extraction/API tests, API validation and ModuleResult tests, pipeline/orchestrator tests, constituency refusal behavior, and the headless Streamlit AppTest. All runs produced the same single `StarletteDeprecationWarning` from `fastapi.testclient` about using `httpx` with `starlette.testclient`. Pytest reported no other errors or skips.

## 6. API and Streamlit smoke tests

Temporary hidden local processes were stopped after each smoke test.

### FastAPI

- Uvicorn started on loopback using the recovered `.venv`.
- `GET /health`: HTTP 200, `status=ok`.
- `GET /ready`: HTTP 200, `status=ready`; configuration, 29-model registry, 26-task graph, storage and test PDF checks passed. Optional OCR/layout tools were reported unavailable.
- `GET /documents?limit=2&offset=0`: succeeded, zero existing documents returned.
- `GET /api/linguistic/capabilities`: succeeded. Availability reported preprocessing and language detection available; NER engine `rules`; POS `hmm`; dependency `academic_heuristic`; constituency unavailable.
- Direct POST requests to `/api/linguistic/preprocess` (French), `/language` (mixed), `/ner` (French), `/pos` (English), `/dependency` (Arabic) returned `SUCCESS` ModuleResult envelopes with no errors.
- `/api/linguistic/constituency` (English) returned `SKIPPED`, with no fabricated tree.
- `/api/linguistic/analyze` for mixed French/Arabic returned `language=mixed`, all six analysis stages, and constituency `SKIPPED`.
- The `ready` response explicitly reported no Tesseract, FFmpeg or GTK/Pango/HarfBuzz; OCR and optional layout engines are not available. It reported NER production libraries and weights absent.

### Streamlit

- Headless Streamlit started on loopback.
- `GET /_stcore/health`: `ok`.
- Root page: HTTP 200, 7,863 bytes.
- The full pytest run also passed `test_streamlit_app_runs_headless_without_exception` and other UI tests; no click-through browser test was performed.

## 7. Remaining missing resources and limitations

- M06 production NER weights/libraries (XLM-R, CAMeLBERT, CamemBERT), Stanza Arabic/French/English models and Benepar weights remain absent. Current capability routes correctly report unavailable production paths; rule/HMM/heuristic behavior is not equivalent to those pretrained models.
- NLTK and spaCy are optional in the source but required by two current tests and by the corresponding stemmer/matcher features. The project dependency files do not declare either package. This mismatch is the direct cause of the two full-suite failures.
- WordNet corpus remains unavailable; no corpus download was attempted. M04 uses its documented fallback where applicable.
- OCR remains unavailable because Tesseract and `ara/fra/eng` language packs are missing. This does not block native PDF extraction.
- One Starlette/httpx deprecation warning remains non-blocking.
- Phase 06.3 is **not complete** solely because the Python environment is now executable. Two tests fail and production model resources remain unavailable.

## 8. Recommended next steps

1. Decide whether NLTK and spaCy are supported project dependencies. If so, add them to the appropriate dependency declarations and lock file in a separately approved change, then install and rerun Phase 06.3 and full regression. If they are intended to stay optional, align the tests and coverage claims with the documented fallbacks instead. No such change was made here.
2. Keep neural production inference marked unavailable until packages and local weights are provisioned and verified. Any provisioning should be a separate authorized task.
3. Preserve `.venv_recovery_backup_20261213` until the user confirms the recovered venv is usable in their normal local shell.
4. After resolving the NLTK/spaCy declaration decision, rerun the four test groups and update verification evidence from those new runs.

## 9. Final status

**ENVIRONMENT RECOVERED WITH LIMITATIONS.** Python 3.12.10, pip, declared dependencies, project import, tests, API and Streamlit now execute in the recovered environment. Phase 06.1 and 06.2 pass; Phase 06.3 and full regression each have two failures tied to undeclared NLTK and spaCy dependencies. No Phase 06.4 work was started.
