# Phase 06.1 — Remaining issues

**Date:** 2026-12-12  
**Verdict:** PASS WITH LIMITATIONS

No issue below blocks the Phase 06.1 foundation. They are either expected
external prerequisites, deliberate scope boundaries, or tracked technical debt
for Phase 06.2+.

---

## 1. Blocking for real features (not for the foundation)

| ID | Severity | Issue | Impact | Required action |
|---|---|---|---|---|
| R01 | High (06.2) | The 3 test PDFs are absent (native text, scanned, Arabic RTL) | No end-to-end PDF extraction/OCR test possible | Supply 3 PDFs in `tests/fixtures/pdfs/` with `native`, `scanned`, `arabic`/`rtl` in the filename |
| R02 | High (06.2) | Tesseract, FFmpeg and GTK/Pango/HarfBuzz are absent | OCR, audio conversion and WeasyPrint RTL unavailable | Install Tesseract 5 with `ara/fra/eng`, FFmpeg, GTK3 runtime; re-run `scripts/environment_report.py` |
| R03 | Medium | No NVIDIA GPU (`nvidia-smi` absent) | CUDA-only models (MMS ASR) are refused; heavy CPU inference is slow | Keep CPU policy or provide a real CUDA machine; never simulate a GPU |
| R04 | Expected | Every executor is a placeholder; no real NLP inference | The pipeline produces no real output | Implement Phase 06.2 with real adapters and weights |

## 2. Technical debt

| ID | Severity | Issue | Impact | Proposed action |
|---|---|---|---|---|
| R05 | Medium | Heavy models are not auto-evicted to run a second heavy model | A second heavy load is refused (`RESOURCE_HEAVY_SLOT_BUSY`); multi-heavy pipelines need explicit unload | Add an eviction policy (LRU) in Phase 06.2, with licence/resource checks preserved |
| R06 | Low | `StarletteDeprecationWarning` from `fastapi.testclient` about `httpx` | Test output warning only; tests pass | Wait for FastAPI/Starlette alignment or migrate tests to `httpx` ASGI transport (while keeping endpoint coverage) |
| R07 | Low | No authentication, TLS or rate limiting | API is local-only (`127.0.0.1`) and must not be exposed as-is | Add auth/TLS/reverse proxy before any networked deployment |
| R08 | Low | No `pytest-cov` measurement | Coverage is scenario-based, not percentage-based | Add `pytest-cov` and a threshold in a later phase |
| R09 | Low | `ModuleResult.data` has no size limit | Future modules could put large payloads in results | Enforce artifact storage + references for large outputs in 06.2 |
| R10 | Medium | No persistent job queue / worker pool | Foundation is synchronous; long jobs not supported | Implement the planned ThreadPool + SQLite queue (1 heavy / 4 light) in a later phase |
| R11 | Low | Windows-only validation | Linux/macOS behaviour (GTK, paths, encoding) is unverified | Add CI on at least one POSIX runner |
| R12 | Low | Streamlit online mode is health-checked but not click-through automated | UI interaction regressions could slip through | Add Playwright tests in a later phase |
| R13 | Low | `availability` is `not_downloaded` for every model; `loadable_now` is 0 | Expected: no weights exist | Update per model when weights are provisioned in 06.2 |
| R14 | Low | `numpy 2.5.5` / `pandas 3.1.2` are recent major versions | Future libraries may pin older versions | Keep the venv + lock; add constraints when adding ML dependencies |
| R15 | Low | Old architecture/model-selection reports still contain their original inconsistencies | Historical documents remain internally inconsistent (C1/C2 are resolved in the new layer, not by editing them) | Keep as historical record; reference this phase’s resolution in future reports |

## 3. Deliberate scope boundaries

- No PDF bytes are parsed, stored or returned by the API.
- No OCR, NER, POS, translation, summarisation, embeddings, ASR, TTS or PDF
  export implementation.
- No training, fine-tuning, weight download or dataset download.
- `TEXT_TO_SPEECH` is disabled by configuration and refuses with
  `TTS_DISABLED`.
- `CONSTITUENCY_PARSING` refuses with `CONSTITUENCY_UNAVAILABLE`.
- No Phase 06.2 work was started.

## 4. Gate before Phase 06.2

1. Provide the 3 test PDFs (R01).
2. Install/verify Tesseract, FFmpeg and GTK, or explicitly accept feature
   deferral (R02).
3. Confirm the licence mode for the next phase (`ACADEMIC` by default).
4. Decide whether heavy-model eviction is required for the first real pipeline
   (R05).
5. Keep `.venv` isolated and update `requirements.lock` after adding ML
   dependencies.

Until then, the foundation is usable for planning, licence inspection,
feasibility checks, resource inspection and UI demonstration.
