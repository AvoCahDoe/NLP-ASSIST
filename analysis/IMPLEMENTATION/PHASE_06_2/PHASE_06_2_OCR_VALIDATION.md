# Phase 06.2 - OCR validation report

**Date:** 2026-12-12  
**Verdict:** **OCR implemented, real execution NOT validated — Tesseract is absent from this machine.**  
No OCR text, confidence, WER or CER is fabricated anywhere in the project.

---

## 1. Detected state

`detect_tesseract()` returned:

| Field | Value |
|---|---|
| `available` | `false` |
| `executable` | `null` |
| `version` | `null` |
| `tessdata_dir` | `null` |
| `languages` | `[]` |
| `missing_supported` | `["ara", "fra", "eng"]` |
| `message` | "Tesseract introuvable dans PATH. L'OCR est indisponible; aucun texte ne sera invente." |
| `install_hint` | UB Mannheim URL + PATH + language pack instructions |

No `tesseract` executable was found on `PATH`; no language pack exists to be tested.

---

## 2. What was really executed

| Test / check | Result |
|---|---|
| Executable/version/pack detection | Passed; correctly reports unavailability |
| Language alias normalisation (`fr`, `AR`, `ara+fra`, French labels) | Passed |
| Unavailable engine raises `OCR_UNAVAILABLE` | Passed; `install_hint` present, no text returned |
| Missing pack raises `OCR_LANG_MISSING` | Passed; missing/installed lists exposed |
| Selection of scanned pages from extraction | Passed; page 1 only |
| `max_ocr_pages_per_run` limit | Passed; `PDF_TOO_MANY_PAGES` |
| API `POST /documents/{id}/ocr` | 503 `OCR_UNAVAILABLE` with install details |
| Real OCR execution | **Not executed** (binary absent) |
| WER / CER measurement | **Not measured** — no ground truth transcription and no OCR output |
| OCR confidence | **Not produced**; Tesseract's own mean confidence would be reported only on real output |

The test suite contains a conditional real-OCR test. On this machine it asserts the refusal path; on a machine with Tesseract 5 on `PATH` it would run `eng` OCR on `scanned_simulated.pdf` and check engine, version, DPI, duration and optional engine confidence. That branch has **not** run here.

---

## 3. Implementation details

### Engine invocation

- `pytesseract.image_to_data` with `--oem 3 --psm <n>`;
- CLI fallback (`tesseract stdin stdout -l ...`) if the Python wrapper is unusable;
- per-page timeout mapped to `PROCESSING_TIMEOUT`;
- missing binary mapped to `OCR_UNAVAILABLE`;
- per-page exceptions isolated as `FAILED`, successful pages preserved.

### Page rendering

- `pdfplumber` page rendered through `pypdfium2` at `default_ocr_dpi` (300), clamped to `max_ocr_dpi` (400);
- pixel count bounded by `max_image_pixels` (40 MP); DPI is reduced when the render exceeds the bound;
- no Poppler, Ghostscript or FFmpeg required.

### Preprocessing

Defaults: grayscale + autocontrast + conditional Otsu. Otsu is applied only when the grayscale standard deviation is below 50; otherwise it is skipped and a warning is emitted. Median denoise and deskew are opt-in. Every applied step and the estimated skew angle are stored in `parameters.preprocessing`.

Deskew is a bounded projection-profile heuristic (±5°, 0.5° steps, downscaled page). It is **not** validated against OCR accuracy.

### Result contract

Each page reports: `status`, `engine`, `engine_version`, `languages`, `parameters` (DPI, PSM, timeout, preprocessing steps), `duration_ms`, `char_count`, `word_count`, optional Tesseract mean word confidence, warnings and error. Text is stored in original, normalised and display forms; original order is never reversed.

---

## 4. Windows installation procedure for validation

1. Install Tesseract 5 from the UB Mannheim build: <https://github.com/UB-Mannheim/tesseract/wiki>.
2. During installation select the Arabic, French and English language data.
3. Add `C:\Program Files\Tesseract-OCR` to `PATH`.
4. Verify:
   ```powershell
   tesseract --version
   tesseract --list-langs
   ```
5. If packs are installed elsewhere, set `TESSDATA_PREFIX` to the `tessdata` directory.
6. Re-run:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests\test_pdf_ocr.py -q
   ```
   The conditional test will then execute real `eng` OCR on the synthetic scanned fixture.

`ara+fra+eng` is only sent to Tesseract when all three packs are detected. Requesting a missing pack returns `OCR_LANG_MISSING` before any OCR work starts.

---

## 5. Honest limitations

- No real OCR text was produced or compared, so OCR accuracy is **unknown**.
- No WER/CER can be claimed.
- No language-specific OCR quality (Arabic shaping, French accents) can be claimed.
- The synthetic scanned fixture uses rasterised Latin text; even with Tesseract it would only validate the plumbing, not a real-world corpus.
- PowerPoint/JPEG artefacts, rotation and low DPI remain unmeasured.
