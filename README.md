# PDF NLP Assistant

PDF processing and NLP for Arabic, French and English: FastAPI backend and a
French Streamlit UI. Covers PDF extraction, OCR, layout, preprocessing,
language detection, NER, POS tagging, parsing, classification, search,
summarisation, translation, speech, Word2Vec and sentiment analysis.

## Setup (Windows PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Optional extras: `speech`, `sentiment` (TensorFlow), `table-transformer`.

## Run

- UI only: `START_PDF_NLP_ASSISTANT.bat` (http://localhost:8501)
- API: `.\.venv\Scripts\python.exe run_api.py` (http://127.0.0.1:8000)
- Tests: `.\.venv\Scripts\python.exe -m pytest -q`
- Hardware and dependency report: `.\.venv\Scripts\python.exe scripts\environment_report.py`

## Assets that are not in Git

Features that need a missing asset report themselves as unavailable.

| Path | Contents |
|---|---|
| `DATASETS/` | NER, parsing and classification datasets |
| `model resultats/` | Word2Vec and IMDB sentiment checkpoints |
| `storage/models/` | Local model weights (nothing is downloaded automatically) |

OCR needs Tesseract 5 with the `ara`, `fra` and `eng` language packs, either on
`PATH` or at `pdf.tesseract_executable` in `configs/app.yaml`.

Word2Vec and sentiment checkpoints are loaded as Python pickles, so only use
files you trust.

## Layout

```
configs/    application settings, model registry, task graph
src/        application code
tests/      tests and PDF fixtures
docs/       architecture and configuration guides
analysis/   dataset, architecture and model selection reports
```

`configs/models.yaml` records each model's licence; `licenses.mode` in
`configs/app.yaml` controls what may load.
