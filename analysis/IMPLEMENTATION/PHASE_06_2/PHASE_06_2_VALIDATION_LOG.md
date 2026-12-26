# Phase 06.2 - Validation log

**Date:** 2026-12-12  
**Operator:** automated implementation session  
**Scope:** M01 ingestion, M02 extraction/OCR/RTL, M03 layout, pipeline, API, Streamlit, fixtures, tests, reports.  
**Final verdict:** **PASS WITH LIMITATIONS** (environment limits: Tesseract, Docling, Table Transformer absent).

---

## 1. Starting state

- Phase 06.1 foundation present and passing: 127 tests, 1 warning.
- Task DAG: 18 tasks, 6 Streamlit tabs, 29-entry model registry.
- No PDF engine installed; no Tesseract executable; no GPU.
- Tesseract, FFmpeg and GTK/Pango/HarfBuzz absent.

## 2. Environment measured

| Item | Value |
|---|---|
| OS | Windows 11 |
| Python | 3.12.10 (`.venv`) |
| CPU | 8 logical / 4 physical |
| RAM | 16,190 MB total |
| Disk free | 105.71 GB |
| GPU | none (`gpu_available: false`) |
| Tesseract | absent |
| Docling | not installed |
| Table Transformer | not installed |

Raw snapshot: `environment_report.json`.

## 3. Dependencies installed

```
pypdf 6.21.4
pdfplumber 0.11.11
pdfminer.six 20260107
pypdfium2 5.15.2
pytesseract 0.3.13
reportlab 4.5.1
python-bidi 0.6.12
cryptography 51.0.1
cffi 2.1.1
pycparser 3.12
```

Updated `requirements.txt`, `requirements.lock` and `pyproject.toml`. No model weights, datasets or training artefacts were downloaded.

## 4. Chronological work

1. Inspected `ANALYSIS/ARCHITECTURE`, `ANALYSIS/MODEL_SELECTION` and the Phase 06.1 implementation.
2. Extended settings (`storage.temp`, `PdfSettings`) and `configs/app.yaml`.
3. Added all Phase 06.2 typed errors.
4. Implemented `storage/files.py` (SQLite WAL, UUID storage, SHA-256, gzip artefacts, cleanup).
5. Implemented M01 (`inspect_pdf`, `ingest_pdf`).
6. Implemented M02 native extraction, quality/scanned detection, RTL utilities, preprocessing and Tesseract engine.
7. Implemented M03 layout/tables, Docling adapter and Table Transformer interface.
8. Added `processing/pipeline.py` and real orchestrator executors.
9. Extended `configs/tasks.yaml` from 18 to 26 tasks while preserving legacy task names.
10. Added `/documents/*` endpoints and wired store/pipeline into app state.
11. Added the seventh Streamlit tab « Traitement PDF ».
12. Created `scripts/generate_pdf_fixtures.py` and generated 9 local fixtures.
13. Updated 06.1 tests affected by the DAG and UI changes.
14. Added 51 new PDF tests.
15. Ran the full suite, live API smoke and live Streamlit health check.
16. Wrote the Phase 06.2 reports.

## 5. Test execution

Command:

```powershell
$env:PYTHONIOENCODING="utf-8"
.\.venv\Scripts\python.exe -m pytest -q
```

Output:

```
178 passed, 1 warning in 20.26s
```

The warning is `StarletteDeprecationWarning` from the installed FastAPI/Starlette test client, identical to Phase 06.1 and unrelated to project code. Full output: `pytest_output.txt`.

### Live API smoke

`uvicorn` on 127.0.0.1:8123:

- `GET /health` → 200, `status: ok`, ACADEMIC, CPU only;
- upload `table_native.pdf` → 201, 1 page;
- `POST /extract` → 200, 158 chars, `NATIVE`;
- `POST /layout` → 200, `TABLE=1`, `TEXT=16`, `TITLE=1`;
- `POST /ocr` → 503 `OCR_UNAVAILABLE` with install hint;
- `GET /pages/1` → 200, real text, 18 layout elements;
- `GET /text` → 200, 173 bytes;
- `GET /ready` → 200, 7 checks;
- `DELETE /documents/{id}` → 200, `deleted: true`.

### Live Streamlit smoke

`streamlit run ... --server.headless true --server.port 8502` → `/_stcore/health` returned `ok`.  
The headless `AppTest` also runs the app with 7 tabs and zero exceptions.

## 6. Fixture generation

`python scripts/generate_pdf_fixtures.py` produced:

```
native_text.pdf: 2552 octets
multipage_native.pdf: 3015 octets
table_native.pdf: 2019 octets
scanned_simulated.pdf: 8673 octets
arabic_rtl.pdf: 47568 octets
encrypted.pdf: 2851 octets
empty.pdf: 0 octets
fake.pdf: 111 octets
corrupted.pdf: 510 octets
```

## 7. Real extraction/layout measurements

| Fixture | Type | Chars | OCR pages | Tables | Layout elements |
|---|---|---:|---|---:|---:|
| native_text | NATIVE | 371 | — | 0 | 13 |
| table_native | NATIVE | 158 | — | 1 | 18 |
| multipage_native | NATIVE | 558 | — | 0 | 15 |
| scanned_simulated | SCANNED | 0 | [1] | 0 | 1 |
| arabic_rtl | NATIVE | 174 | — | 0 | 4 (1 RTL page) |

Headers/footers: 3 each on `multipage_native.pdf`, marked only because the same text repeats on 3 pages.

## 8. Bugs found and fixed

1. Extension validation bypassed by `safe_filename()` appending `.pdf` — fixed by validating the original name first.
2. Two-column text merged by `extract_text_lines()` — fixed by character-gap splitting and space reconstruction.
3. Centred title counted as a second column — fixed with support-based clustering (>= 2 elements).
4. Fake fixture contained `%PDF-` in its own text — fixture corrected.
5. Metadata lost when merging reportlab pages — pypdf metadata copy added.
6. Footer fixture had page-specific text — made identical for repetition detection.
7. `shutil.os.environ` misuse — replaced by `os.environ`.
8. OCR page limit skipped for explicit page lists — enforced.

## 9. What is proven / what is not

**Proven on this machine**

- real PDF validation, secure storage, duplicate detection, deletion and cleanup;
- real native extraction with bboxes and page selection;
- scanned-page detection without fabricated OCR;
- Arabic Unicode preservation and non-reversal;
- real pdfplumber tables, figures, headers/footers, titles/lists and two-column reading order;
- all API endpoints and typed error envelopes;
- Streamlit PDF tab in headless and live health checks;
- explicit refusal of Tesseract, Docling and Table Transformer when unavailable.

**Not proven**

- real Tesseract OCR output, accuracy, WER/CER, Arabic OCR quality;
- deskew correctness;
- Docling and Table Transformer output;
- real-world PDF corpora;
- GPU paths (never advertised).

## 10. Pre-06.3 state

- Phase 06.1 invariants preserved (licence gate, registry, resource policy, contracts, API base).
- DAG has 26 tasks; only M01/M02/M03 are real, all later NLP tasks remain explicit placeholders.
- Storage is empty of test documents and ignored by `.gitignore`.
- No training, fine-tuning, downloads or dataset modifications.
- The project is ready to stop for validation; **PHASE 06.3 was not started**.

## 11. Final verdict

**PASS WITH LIMITATIONS**

All implementable and testable requirements were implemented and passed (178/178). The only unvalidated capabilities are those whose external components are absent from the machine (Tesseract, Docling, Table Transformer) and they are reported as unavailable through typed errors, never simulated.
