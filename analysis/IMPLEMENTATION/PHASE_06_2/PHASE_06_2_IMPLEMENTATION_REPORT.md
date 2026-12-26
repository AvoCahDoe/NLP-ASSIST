# Phase 06.2 - Implementation report

**Date:** 2026-12-12  
**Scope:** real PDF ingestion, native extraction, scanned-page detection, Tesseract OCR, Arabic/RTL handling, layout/table extraction, API and Streamlit integration.  
**Constraint respected:** Phase 06.1 foundation was extended, not rebuilt. PHASE 06.3 was not started.

---

## 1. Delivered modules

| Module | Implementation | Real engine | Status |
|---|---|---|---|
| M01 ingestion | `modules/m01_ingestion/ingestion.py` | `pypdf` 6.21.4 | Implemented and tested |
| M02 native extraction | `modules/m02_extraction/native.py` | `pdfplumber` 0.11.11 / `pdfminer.six` | Implemented and tested |
| M02 page quality | `modules/m02_extraction/quality.py` | measured signals only | Implemented and tested |
| M02 RTL | `modules/m02_extraction/rtl.py` | Unicode + `python-bidi` (display only) | Implemented and tested |
| M02 preprocessing | `modules/m02_extraction/preprocess.py` | Pillow 13.0.0 | Implemented; OCR path not executable here |
| M02 OCR | `modules/m02_extraction/ocr.py` | Tesseract 5 via `pytesseract` | Implemented; **Tesseract absent on this machine** |
| M03 layout | `modules/m03_layout/layout.py` | `pdfplumber` geometry/heuristics | Implemented and tested |
| M03 Docling adapter | `modules/m03_layout/docling_adapter.py` | optional, lazy | Refuses cleanly (not installed) |
| M03 Table Transformer | `modules/m03_layout/table_transformer.py` | interface only | Refuses cleanly (no package/weights) |
| Pipeline | `processing/pipeline.py` | M01-M03 orchestration | Implemented and tested |
| Document storage | `storage/files.py` | SQLite WAL + gzip JSON | Implemented and tested |
| API | `api/documents.py` | FastAPI | Implemented and tested |
| UI | `ui/streamlit_app.py` | Streamlit "Traitement PDF" tab | Implemented; headless AppTest + live health check |

### License decision

PyMuPDF was **not** added: its AGPL licence requires a new review. `pdfplumber` uses `pypdfium2` for page rendering, so no Poppler or FFmpeg binary is needed.

---

## 2. M01 - ingestion and validation

Validation order (never trusts the extension alone):

1. original filename must end with `.pdf` (checked before sanitisation);
2. file must exist and be non-empty;
3. configured size limit (`limits.max_upload_size_mb`, default 50 MB);
4. `%PDF-` signature within the first 1024 bytes;
5. real parse with `pypdf` (`strict=False`);
6. encryption state (refused unless `pdf.allow_encrypted=true`; a non-empty password is always refused);
7. page count (`> 0`, `<= limits.max_pages`, default 500).

Metadata (`/Title`, `/Author`, `CreationDate`, `ModDate`) is bounded, parsed defensively and reported with warnings. It is explicitly documented as untrusted.

Storage:

- UUID4 hex identifiers; original file copied to `storage/uploads/<prefix>/<uuid>.pdf`;
- display filename sanitised (path traversal, Windows separators, control characters, reserved length);
- SHA-256 duplicate detection: the same bytes return the existing record, no second copy;
- SQLite WAL database `storage/documents.db` (stdlib only);
- per-document artefacts gzip-compressed under `storage/processed/<uuid>/` and `storage/results/<uuid>/`;
- configurable temp directory with age-based cleanup;
- `document_path()` re-checks that the resolved path stays inside `uploads/`.

Typed errors implemented in `core/errors.py`: `InvalidPDFError`, `CorruptedPDFError`, `EncryptedPDFError`, `FileTooLargeError`, `PageLimitExceededError`, `PDFExtractionError`, `OCRUnavailableError`, `OCRLanguageMissingError`, `LayoutEngineUnavailableError`, `ProcessingTimeoutError`, `InsufficientMemoryError`, plus `DocumentNotFoundError`.

---

## 3. M02 - extraction, quality, OCR and RTL

### Native extraction

- one `pdfplumber` page at a time;
- real text, words, lines/blocks, bounding boxes, page dimensions and rotation;
- embedded images recorded with bboxes;
- per-page error isolation: a failing page becomes `EXTRACTION_ERROR` while other pages are kept (`PARTIAL_EXTRACTION` warning);
- `page.flush_cache()` after every page to bound memory;
- configurable word/element limits.

### Page classification

Labels are derived from measured facts only: character/word counts, image presence, replacement/control characters and script profile.

`NATIVE`, `LOW_TEXT`, `SPARSE_TEXT`, `SCANNED`, `EMPTY`, `ENCODING_SUSPECT`, `EXTRACTION_ERROR`; document types `NATIVE`, `SCANNED`, `HYBRID`, `EMPTY`, `ERROR`, `UNKNOWN`.

A page is flagged for OCR only when it has little/no text **and** at least one image. No confidence score is invented.

### Arabic / RTL

- original Unicode text always preserved;
- optional NFC/whitespace `normalized_text`;
- optional database-safe `display_text` using `python-bidi`;
- no character-by-character reversal, no diacritic removal;
- mixed Arabic/Latin/digits/punctuation counted separately;
- the original is never replaced by the display form (`visual_reordering_applied_to_original: false`).

### OCR

- Tesseract binary, version, tessdata directory and installed language packs detected separately;
- aliases `ar/ara/arabic`, `fr/fra/french`, `en/eng/english`;
- `ara+fra+eng` only when the requested packs are really installed;
- explicit pages or pages flagged by extraction; never all pages automatically;
- per-page DPI clamping, pixel bound, timeout, page limit;
- preprocessing: grayscale, autocontrast, conditional Otsu, optional median denoise, optional deskew, bounded pixel count — steps recorded, not blindly stacked;
- result contains engine, version, languages, DPI/PSM/preprocessing/timeout, duration, warnings and Tesseract's own mean word confidence;
- confidence is explicitly labelled as engine confidence, **not WER/CER**;
- OCR text is integrated only on request, preserving `native_text`;
- Windows installation instructions are returned in `details.install_hint`.

---

## 4. M03 - layout and tables

Implemented with `pdfplumber` geometry:

- text elements with bboxes, font size and median font size;
- wide-gap splitting inside a visual line, needed for real two-column pages;
- `TITLE` only when font size >= 1.3 x median, page-top zone, bounded length;
- `LIST` only on bullet/number prefix;
- `HEADER`/`FOOTER` only when the same normalised text repeats in the top 8% / bottom 8% on at least two pages;
- `FIGURE` from real embedded-image bboxes;
- tables only from `page.find_tables()`; aligned text is not called a table;
- table content, row/column counts and an `incomplete` flag when cells are missing;
- reading order: column clustering, RTL column reversal when the page is Arabic-dominant;
- unsupported elements become `UNKNOWN`, never invented labels;
- optional Docling and Table Transformer adapters refuse explicitly with `LAYOUT_ENGINE_UNAVAILABLE` and `automatic_download: false`;
- Docling availability checks Python 3.12, the `docling` package, native `docling_parse`, and local weights before any use.

---

## 5. Pipeline and DAG integration

`processing/pipeline.py` exposes one API used by both the HTTP layer and orchestrator executors:

`ingest`, `inspect`, `metadata`, `extract`, `detect_scanned`, `ocr_pages`, `integrate_ocr`, `layout_pages`, `document_result`, `page`, `extracted_text`, `delete`.

`configs/tasks.yaml` grew from 18 to 26 tasks:

```
PDF_UPLOAD -> PDF_VALIDATION -> PDF_METADATA -> PDF_PAGE_ANALYSIS
  -> PDF_EXTRACTION -> NATIVE_TEXT_EXTRACTION -> SCANNED_PAGE_DETECTION
  -> OCR -> OCR_TEXT_INTEGRATION
  -> LAYOUT_EXTRACTION -> PDF_LAYOUT -> DOCUMENT_RESULT
```

Legacy task names (`PDF_EXTRACTION`, `PDF_LAYOUT`) are preserved as aliases/references so the 06.1 graph consumers keep working. Foundation NLP tasks remain placeholders.

Executors are registered in `api/app.py` and override the dummy foundation executors for real PDF processing. Without a `document_id` in the run context, PDF tasks are `SKIPPED` with `DOCUMENT_CONTEXT_MISSING` instead of pretending to run.

---

## 6. API endpoints

Existing 06.1 endpoints are unchanged. Added:

| Method | Path | Purpose |
|---|---|---|
| POST | `/documents/upload` | stream, validate and store a PDF |
| GET | `/documents` | paginated document list + storage summary |
| GET | `/documents/{id}` | metadata, artefacts, dependency status |
| GET | `/documents/{id}/file` | original PDF download |
| GET | `/documents/{id}/text` | extracted plain text download |
| POST | `/documents/{id}/extract` | native extraction |
| POST | `/documents/{id}/ocr` | explicit OCR |
| POST | `/documents/{id}/layout` | layout/tables |
| POST | `/documents/{id}/process` | sequential extraction + optional OCR + layout |
| GET | `/documents/{id}/pages` | page summaries |
| GET | `/documents/{id}/pages/{page}` | page-level extraction/OCR/layout |
| DELETE | `/documents/{id}` | delete files, artefacts and DB row |

All errors use the existing `{"error": {"code", "message", "details"}}` envelope; typed errors map to 400/404/413/422/503/504.

---

## 7. Streamlit UI

A seventh tab, **« Traitement PDF »**, was added in French LIGHT MODE. It provides:

- PDF uploader with explicit "Importer et valider" action;
- document metrics (pages, size, PDF version, encryption), SHA-256, duplicate notice and metadata warnings;
- page selection (`1-3,5`) with bounds validation;
- native extraction and page table (quality, chars, words, errors);
- OCR section displaying real Tesseract availability, missing packs, install hint, language selection, DPI, PSM and preprocessing;
- layout section with engine choice and explicit Docling warning;
- table/layout summary and per-page preview;
- errors/warnings and text download.

No processing starts automatically; each action is tied to a button.

---

## 8. Configuration

`configs/app.yaml` gained `storage.temp` and a `pdf:` section:

- `default_ocr_dpi=300`, `max_ocr_dpi=400`;
- `max_image_pixels=40_000_000`;
- `min_native_chars=25`, `scanned_max_chars=20`;
- `max_ocr_pages_per_run=100`, `ocr_timeout_seconds=120`, `page_batch_size=4`;
- `temp_retention_hours=24`;
- `max_tables_per_page`, `max_table_rows`, `max_table_columns`;
- `max_words_per_page`, `max_layout_elements_per_page`;
- `enable_docling=false`, `allow_encrypted=false`.

`PdfSettings` rejects unknown keys and validates ranges.

---

## 9. Dependencies and system tools

Installed in `.venv` (Windows, Python 3.12.10):

| Package | Version |
|---|---|
| pypdf | 6.21.4 |
| pdfplumber | 0.11.11 |
| pdfminer.six | 20260107 |
| pypdfium2 | 5.15.2 |
| pytesseract | 0.3.13 |
| reportlab | 4.5.1 (fixtures only) |
| python-bidi | 0.6.12 |
| cryptography | 51.0.1 |
| Pillow | 13.0.0 |

System tools detected: **Tesseract absent**, FFmpeg absent, GTK/Pango absent. No GPU (`gpu_available: false`). No weights downloaded. No dataset modified.

---

## 10. Fixtures

`scripts/generate_pdf_fixtures.py` creates local synthetic PDFs in `tests/fixtures/pdfs/`:

- `native_text.pdf` (native text, accents, digits, list, real two-column second page, metadata);
- `table_native.pdf` (ruled table detected by pdfplumber);
- `multipage_native.pdf` (3 pages, repeated header and footer);
- `scanned_simulated.pdf` (embedded raster image, no text layer);
- `arabic_rtl.pdf` (Arabic + Latin + Arabic-Indic digits, generated only when a Windows TTF is available);
- `empty.pdf`, `fake.pdf`, `corrupted.pdf`, `encrypted.pdf`.

No external download is used.

---

## 11. Known limitations at delivery

- Tesseract is absent, so the OCR execution path is implemented but **not validated on real text**.
- Docling and Table Transformer are absent; only their refusal paths are validated.
- Deskew is a bounded projection-profile heuristic, disabled by default and not validated against OCR.
- Reading-order and HEADER/FOOTER rules are evidence-based heuristics, not a trained layout model.
- The Arabic fixture is synthetic and unshaped (reportlab limitation); it proves code-point preservation, not typographic quality.
