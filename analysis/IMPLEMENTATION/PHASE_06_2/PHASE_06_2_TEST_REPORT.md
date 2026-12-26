# Phase 06.2 - Test report

**Date:** 2026-12-12  
**Command:** `.\.venv\Scripts\python.exe -m pytest -q`  
**Result:** **178 passed, 0 failed, 1 non-blocking warning in 20.26 s**  
**Raw output:** `pytest_output.txt` in this directory.

---

## 1. Test environment

| Item | Value |
|---|---|
| Python | 3.12.10 (`.venv`, CPython) |
| OS | Windows 11 |
| CPU | 8 logical / 4 physical |
| RAM | ~15.81 GB total |
| GPU | none (`gpu_available: false`) |
| Device policy | CPU only |
| External downloads | none |
| Datasets modified | none |
| Tesseract | absent |
| Docling / Table Transformer | absent |

Only warning: `StarletteDeprecationWarning` about `httpx` in `fastapi.testclient`. It comes from the installed Starlette/FastAPI pair, is unrelated to the project code and is the same warning already reported in Phase 06.1.

---

## 2. Test distribution

| File | Tests | Focus |
|---|---:|---|
| `test_api.py` | 16 | existing 06.1 endpoints (updated task count) |
| `test_config_files.py` | 6 | DAG validity (updated to 26 tasks) |
| `test_documents_api.py` | 11 | **new** upload/list/detail/extract/OCR/layout/process/pages/text/file/delete |
| `test_environment.py` | 5 | environment and PDF discovery |
| `test_license_gate.py` | 22 | unchanged licence gate |
| `test_model_manager.py` | 9 | unchanged model lifecycle |
| `test_module_result.py` | 7 | unchanged result contract |
| `test_orchestrator.py` | 20 | plan/execution; updated PDF branch expectations |
| `test_pdf_extraction.py` | 7 | **new** native extraction, quality, scanned detection, RTL |
| `test_pdf_ingestion.py` | 14 | **new** validation, limits, storage, duplicates, deletion, cleanup |
| `test_pdf_layout.py` | 12 | **new** tables, bboxes, columns, headers/footers, titles/lists, RTL, refusals |
| `test_pdf_ocr.py` | 7 | **new** detection, aliases, refusal, page limits, conditional real OCR |
| `test_registry.py` | 12 | unchanged registry; tool identifiers excluded from the hardcoded-model check |
| `test_resources.py` | 14 | unchanged resource policy |
| `test_settings.py` | 9 | unchanged settings |
| `test_ui.py` | 7 | updated to 7 tabs and the PDF section |
| **Total** | **178** | 127 from 06.1 + 51 new/updated assertions |

---

## 3. Key scenarios proven

### Ingestion

- valid PDF accepted with real metadata (`title`, `author`, dates);
- UUID storage path, SHA-256 duplicate detection (no second file);
- empty, fake (`.pdf` without `%PDF-`), corrupted and encrypted PDFs refused with typed errors;
- non-`.pdf` filename refused before sanitisation;
- size limit (413 `PDF_TOO_LARGE`) and page limit (422 `PDF_TOO_MANY_PAGES`);
- path traversal rejected by `safe_filename` and by `document_path()`;
- deletion removes the PDF, artefacts and DB row;
- temp cleanup removes stale upload files.

### Extraction

- native fixture: 2 pages, 371 characters, no failed page, `NATIVE`;
- accents `éàçù` and digits `0123456789` preserved;
- real words/blocks with bboxes and page dimensions;
- page selection `[2]` returns exactly page 2;
- scanned fixture: 0 characters, `SCANNED`, `pages_needing_ocr=[1]`, image bbox recorded, no fake OCR text;
- Arabic fixture: original Unicode text preserved, `contains_arabic=true`, `mixed_direction=true`, original not reordered;
- page isolation code path keeps partial results (covered by native failure handling).

### OCR

- real detection reports `available=false` on this machine, with executable `None`, missing packs `ara/fra/eng` and the UB Mannheim install hint;
- language aliases (`fr`, `AR`, `ara+fra`, French labels) normalised correctly;
- unavailable engine raises `OCR_UNAVAILABLE`, never returns text;
- missing language pack raises `OCR_LANG_MISSING` with installed/missing lists;
- explicit OCR page selection for a scanned document returns page 1;
- `max_ocr_pages_per_run` enforced;
- real OCR branch executes only when `tesseract` is actually on `PATH`; otherwise the test asserts the structured refusal.

### Layout

- ruled table: 1 `TABLE`, 5 rows, `Région`/`Total` cells, pdfplumber source and bbox;
- multi-column page: 2 real columns, reading order stable and `READING_ORDER_HEURISTIC` warning;
- repeated header/footer detected on 3-page fixture only because the same text repeats in the page zones;
- title and list heuristics produce explicit evidence metadata;
- embedded image becomes `FIGURE`;
- Arabic page reading direction is `rtl`;
- unknown layout engine, Docling and Table Transformer refuse with `LAYOUT_ENGINE_UNAVAILABLE` and `automatic_download: false`.

### API

- upload 201 with document ID, page count, SHA-256 and `ModuleResult`;
- duplicate upload returns the same ID;
- invalid/empty/corrupted/encrypted uploads return structured 400/422 envelopes;
- extract/layout/pages/page/text/file endpoints return real content;
- OCR returns 503 `OCR_UNAVAILABLE` here (200 when Tesseract exists);
- `engine=docling` returns 503;
- `/process` aggregates extraction + layout + document result;
- unknown IDs return 404 `DOCUMENT_NOT_FOUND`;
- delete removes the document and subsequent GET returns 404;
- `.txt` filename refused with 400 `INVALID_PDF`.

### UI

- `AppTest` runs the Streamlit app headless with 7 tabs and no exception;
- French labels and LIGHT MODE verified;
- all Python sources compile.

---

## 4. Live smoke checks (not only TestClient)

| Check | Result |
|---|---|
| `uvicorn` on 127.0.0.1:8123, `GET /health` | `status: ok`, ACADEMIC, CPU-only |
| upload `table_native.pdf` | 201, 1 page |
| `POST /extract` | 200, 158 chars, `NATIVE` |
| `POST /layout` | 200, `TABLE=1`, `TEXT=16`, `TITLE=1` |
| `POST /ocr` | 503 `OCR_UNAVAILABLE` (Tesseract absent) |
| `GET /pages/1` | 200, real text and 18 layout elements |
| `GET /text` | 200, 173 bytes |
| `GET /ready` | 200, 7 checks including `pdf_processing` |
| `DELETE /documents/{id}` | 200, `deleted: true` |
| Streamlit `/_stcore/health` on 8502 | `ok` |

---

## 5. Bugs found and fixed during the phase

1. **Extension check was bypassed** because `safe_filename()` appends `.pdf` before validation. Validation now checks the original filename first.
2. **Two-column text was merged** by `extract_text_lines()`. Layout now splits a visual line at wide character gaps and reconstructs spaces inside each run.
3. **Column clustering treated a centred title as a second column.** Clusters now need at least two supporting elements; isolated outliers are ignored for column count.
4. **Fake fixture contained `%PDF-` inside its explanation text**, making it pass the signature check. Fixture text corrected.
5. **PDF metadata was lost** when merging reportlab pages with pypdf. Metadata is now copied explicitly.
6. **Footer fixture had a different page number on each page**, so repetition detection could not trigger. Footer text made identical across pages.
7. **`shutil.os.environ`** was used by mistake in the OCR detection code; replaced by `os.environ`.
8. **OCR page limit was not applied to explicit page lists**; it is now enforced for both automatic and explicit selections.

---

## 6. Reproduction

```powershell
$env:PYTHONIOENCODING="utf-8"
.\.venv\Scripts\python.exe scripts\generate_pdf_fixtures.py
.\.venv\Scripts\python.exe -m pytest -q
```

Expected on this machine: `178 passed, 1 warning`.
