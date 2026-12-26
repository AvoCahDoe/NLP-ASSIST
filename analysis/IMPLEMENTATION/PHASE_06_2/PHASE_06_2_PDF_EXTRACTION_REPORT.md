# Phase 06.2 - PDF extraction validation report

**Date:** 2026-12-12  
**Engine:** `pdfplumber` 0.11.11 (`pdfminer.six` 20260107), page by page, CPU only.  
All figures below come from a real run on the local synthetic fixtures.

---

## 1. Fixture inventory

| File | Pages | Size |
|---|---:|---:|
| `native_text.pdf` | 2 | 2,552 B |
| `table_native.pdf` | 1 | 2,019 B |
| `multipage_native.pdf` | 3 | 3,015 B |
| `scanned_simulated.pdf` | 1 | 8,673 B |
| `arabic_rtl.pdf` | 1 | 47,568 B |
| `encrypted.pdf` | 2 | 2,851 B |
| `empty.pdf` | — | 0 B |
| `fake.pdf` | — | 111 B |
| `corrupted.pdf` | — | 510 B (truncated real PDF) |

Generated locally by `scripts/generate_pdf_fixtures.py` (reportlab + Pillow + pypdf), no download.

---

## 2. Real extraction results

| Fixture | Pages | Characters | Document type | Pages needing OCR | Tables | Layout elements |
|---|---:|---:|---|---|---:|---:|
| `native_text.pdf` | 2 | 371 | `NATIVE` | none | 0 | 13 |
| `table_native.pdf` | 1 | 158 | `NATIVE` | none | 1 | 18 |
| `multipage_native.pdf` | 3 | 558 | `NATIVE` | none | 0 | 15 |
| `scanned_simulated.pdf` | 1 | 0 | `SCANNED` | `[1]` | 0 | 1 |
| `arabic_rtl.pdf` | 1 | 174 | `NATIVE` | none | 0 | 4 |

### Text fidelity

- `native_text.pdf` page 1 retains `Rapport de test natif`, accents `éàçù`, digits `0123456789` and punctuation;
- page 2 is a real two-column page; native text extraction returns both columns and layout separates them by character-gap analysis;
- `multipage_native.pdf` page selection `[2]` returns exactly page 2 with `Chapitre 2`;
- `table_native.pdf` text includes `Région Documents Pages`, `Casablanca 12 340`, `Total 25 670`;
- `scanned_simulated.pdf` has no text layer: text is the empty string, **no OCR text is injected**;
- `arabic_rtl.pdf` returns `مرحبا بالعالم هذا نص عربي للاختبار` in logical Unicode order, plus mixed Latin, dates and Arabic-Indic digits.

### Arabic / RTL checks

| Property | Value |
|---|---|
| `contains_arabic` | true |
| `mixed_direction` | true |
| `visual_reordering_applied_to_original` | false |
| original text | unchanged |
| display text | produced by `python-bidi`, never used as the stored original |

The fixture is synthetic and unshaped (reportlab does not apply Arabic shaping). It proves code-point and order preservation, not typographic quality.

---

## 3. Page quality and scanned detection

Quality labels are derived only from measurable signals:

- `NATIVE`: enough characters, no encoding anomaly;
- `SCANNED`: little/no text **and** at least one image;
- `EMPTY`: no text and no image;
- `LOW_TEXT`, `SPARSE_TEXT`, `ENCODING_SUSPECT`, `EXTRACTION_ERROR` for the intermediate cases.

`scanned_simulated.pdf` is the only fixture classified `SCANNED`, with `pages_needing_ocr=[1]`. Native extraction deliberately does not run OCR automatically.

Document-level type is `NATIVE`, `SCANNED`, `HYBRID`, `EMPTY`, `ERROR` or `UNKNOWN`; a mixed document would be `HYBRID`.

---

## 4. Validation and limits

| Scenario | Result |
|---|---|
| Empty file | `INVALID_PDF` (400) |
| Text file with `.pdf` extension (no `%PDF-`) | `INVALID_PDF` (400) |
| Corrupted/truncated real PDF | `INVALID_PDF` or `PDF_CORRUPT` (400/422) |
| Password-protected PDF | `PDF_ENCRYPTED` (422) |
| Non-`.pdf` filename | `INVALID_PDF` (400) |
| Size > configured limit | `PDF_TOO_LARGE` (413) |
| Pages > configured limit | `PDF_TOO_MANY_PAGES` (422) |
| Out-of-range page selection | `PDF_EXTRACTION_ERROR` (500) |
| Duplicate bytes | same document ID, no second file |
| Path traversal ID | `DOCUMENT_NOT_FOUND`; resolved paths confined to `uploads/` |

Per-page isolation: an exception on one page produces an `EXTRACTION_ERROR` page with a warning, while other pages are kept and the artefact reports `PARTIAL_EXTRACTION`.

---

## 5. Memory and CPU policy

- one page open at a time;
- `page.flush_cache()` after each page;
- no whole-document text kept in SQLite: only a gzip JSON artefact plus DB metadata;
- configurable word and element bounds;
- no GPU path, no model weights, no training.

---

## 6. Limitations

- Scanned detection is a heuristic based on text volume and image presence; a born-digital page with a tiny text header and a large image can be flagged for OCR.
- `pdfplumber` cannot recover text from vector outlines or broken font encodings; such pages are labelled `ENCODING_SUSPECT` or `EMPTY`.
- Real-world PDFs (RTL newspapers, complex ligatures, rotated scans) have not been tested.
- Arabic extraction was validated only on a synthetic font, not on a real Arabic PDF corpus.
