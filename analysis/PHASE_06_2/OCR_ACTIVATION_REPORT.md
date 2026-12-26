# Phase 06.2 — OCR Activation Report

## Runtime and configuration

- Tesseract detected: `tesseract v5.5.3.20260724`.
- Configured executable: `C:\Program Files\Tesseract-OCR\tesseract.exe`.
- Configured tessdata: `C:\Program Files\Tesseract-OCR\tessdata`.
- Detected packs: `ara`, `eng`, `fra`, `osd`; all supported OCR languages are present.
- Settings use the existing `pdf` configuration in `configs/app.yaml` and `PdfSettings`. The existing M02 runner now applies the configured tessdata path safely on Windows paths containing spaces. No models, datasets, or packages were downloaded or installed.

## Execution and results

The existing PDF image-rendering and preprocessing path was exercised through FastAPI's `/documents/{id}/ocr` endpoint. Requests returned the existing `ModuleResult` envelope with `module_name: M02`, `status: SUCCESS`, `execution_metadata.real_inference: true`, and engine `tesseract`. OCR was integrated into the PDF extraction result and retrieved through `/documents/{id}/text`.

| Language | Known text | Actual OCR output | Comparison |
| --- | --- | --- | --- |
| English (`eng`) | `The quick brown fox jumps over the lazy dog.` | `The quick brown fox jumps over the lazy dog.` | Exact match; similarity 1.000; engine confidence 95.78. |
| French (`fra`) | `Bonjour, les accents : café, élève, forêt.` | `Bonjour, les aécents : café, élève, forêt.` | Similarity 0.968; engine confidence 86.57. The word “accents” was misrecognized as “aécents”. |
| Arabic (`ara`) | `مرحبا بالعالم هذا نص عربي للاختبار` | Raw Tesseract order: `رابتخالله يبرع صن اذه ملعلاب ابحرم` | On the isolated known line, raw output is in visual RTL order. Reversing token and character order for comparison yields the known text exactly (similarity 1.000; confidence 89.50). |

Arabic was tested both as a scanned PDF through the API and as a tightly cropped known line using the same M02 `TesseractRunner`. The full-page mixed Arabic/Latin fixture returned a successful OCR result but had low confidence (24.53); the isolated Arabic line was recognized accurately after accounting for the engine's visual RTL output order.

Native PDF extraction was also checked through the API: `native_text.pdf` returned `SUCCESS` and retained `Rapport de test natif` and the fixture's accented text. OCR integration did not replace this native extraction path.

## Focused test run

`tests/test_pdf_ocr.py` and `tests/test_documents_api.py`: **18 passed**. No full historical test suite was run.

After restarting the existing services, `/ready` reports Tesseract available at the configured executable with version `5.5.3.20260724` and packs `ara`, `eng`, `fra`, and `osd`. The Streamlit application responds with HTTP 200 at `http://127.0.0.1:8501/`.

## Remaining limitations

- Arabic raw OCR is returned in visual right-to-left order by this Tesseract path. Consumers comparing Arabic text should account for that representation; the original OCR text remains unchanged in M02 output.
- Recognition quality depends on scan/layout quality. The mixed-language Arabic fixture had much lower confidence than its isolated line.
- French had one accent-related word error in the tested sentence.
- No WordNet data, language models, pretrained weights, datasets, or extra dependencies were fetched.
