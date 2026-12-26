# Phase 06.2 - Remaining issues

**Date:** 2026-12-12  
**State:** PHASE 06.2 complete, stopped before PHASE 06.3.

---

## 1. Blocking for full OCR validation

| ID | Issue | Impact | Mitigation |
|---|---|---|---|
| R1 | Tesseract 5 binary is absent | Real OCR cannot run; no OCR accuracy, WER or CER can be claimed | Install UB Mannheim Tesseract 5 + `ara/fra/eng` packs, add to `PATH`, re-run `tests/test_pdf_ocr.py` |
| R2 | No OCR language pack installed | `ara`, `fra`, `eng` all missing | Install packs via the Tesseract installer or drop `.traineddata` into `tessdata` |
| R3 | Deskew heuristic unvalidated | Projection-profile angle may be wrong on real scans | Disabled by default; enable only after an OCR comparison |
| R4 | Conditional real-OCR test never executed here | The success branch of `TesseractRunner` is unproven on this machine | Must be run on a Tesseract-enabled host |

These are environment limitations, not silent failures: every path returns a typed error and an installation hint.

## 2. Optional engines

| ID | Issue | Impact | Mitigation |
|---|---|---|---|
| R5 | Docling not installed | No Docling layout path | Install `docling` + native deps on Python 3.12 and provision local weights; enable `pdf.enable_docling` |
| R6 | Docling weights not provisioned | Adapter refuses even if installed | Place weights in `storage/models/docling`; no automatic download by design |
| R7 | Table Transformer absent | Interface only, no model output | Add `transformers` + `torch` and local weights; validate before claiming support |
| R8 | No GPU | CUDA paths remain refused | CPU-only operation is the supported mode |

## 3. Functional limitations of the native path

| ID | Issue | Impact | Mitigation |
|---|---|---|---|
| R9 | Scanned detection is heuristic | A page with a small text header and a large image may be flagged for OCR | Manual page selection is available; `pages_needing_ocr` is advisory |
| R10 | Multi-column detection relies on whitespace gaps | Tight/overlapping columns may be read as one column | Documented; a trained layout model (Docling/LayoutLMv3) is future work |
| R11 | Header/footer requires exact repeated text | Page-numbered footers with unique digits are not detected | Normalisation could strip digits in a later phase |
| R12 | Arabic fixture is synthetic and unshaped | Arabic typography/ligatures not validated | Test on a real Arabic PDF corpus in a later phase |
| R13 | Reading order is geometric | Complex magazine layouts may be misordered | Reading order is reported as a heuristic with warnings |
| R14 | `pdfplumber` cannot recover broken/vector-only text | Such pages become `EMPTY`/`ENCODING_SUSPECT` | OCR is the documented fallback |

## 4. API / UI limitations

| ID | Issue | Impact | Mitigation |
|---|---|---|---|
| R15 | Processing is synchronous | Long OCR runs hold the HTTP request | CPU-first page limits and timeouts; a job queue is future work |
| R16 | No fine-grained progress in Streamlit | User sees a spinner until completion | Page limits and explicit actions bound the wait |
| R17 | Upload streams to a temp file, then copies | Double disk write for large PDFs | Size limit (50 MB default) bounds the cost |
| R18 | No authentication | API is local/development only | Out of scope for Phase 06.2 |

## 5. Test-suite limitations

| ID | Issue | Impact | Mitigation |
|---|---|---|---|
| R19 | Office/real-world PDFs not tested | Only synthetic fixtures are covered | Add a local, licence-compatible PDF corpus in a later phase |
| R20 | One Starlette deprecation warning | Noise only | Comes from the installed FastAPI/Starlette pair, not project code |
| R21 | Conditional OCR test is skipped by refusal | Success branch unproven until Tesseract exists | Explicitly reported, not hidden |

## 6. Explicitly out of scope

- PHASE 06.3 (not started).
- Training, fine-tuning, dataset changes, external downloads.
- GPU execution.
- PyMuPDF (licence review required).
- Claiming OCR accuracy without Tesseract.
- Claiming Docling/Table Transformer support without dependencies and weights.
