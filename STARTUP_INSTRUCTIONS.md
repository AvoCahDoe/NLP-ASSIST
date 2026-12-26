# Startup Instructions — PDF NLP Assistant (Streamlit-Only)

## Architecture

```
STREAMLIT UI  →  DIRECT PYTHON SERVICES  →  EXISTING NLP/ML MODELS
```

- FastAPI, Uvicorn, and internal HTTP API ports (`8000`, `8001`) are **NOT required**.
- Always use the project's virtual environment interpreter: `.venv\Scripts\python.exe`.

## Option 1 — One-Click Windows Launcher

Double-click or run from a terminal inside the project root:

```bat
START_PDF_NLP_ASSISTANT.bat
```

(`start_streamlit.bat` also delegates to `START_PDF_NLP_ASSISTANT.bat`.)

What the launcher does:
1. Changes directory to the project root (`%~dp0`).
2. Verifies `.venv\Scripts\python.exe` and `src\pdf_nlp_assistant\ui\streamlit_app.py`.
3. Checks whether TCP port `8501` is already in use (aborts with a clear message instead of killing unrelated processes).
4. Opens `http://localhost:8501` in the default browser.
5. Starts Streamlit only (no FastAPI / Uvicorn).
6. Keeps the terminal open if startup fails or exits with a non-zero error code.

## Option 2 — Direct Command

From `C:\Users\USER\Desktop\PDF_NLP_ASSISTANT`:

```powershell
.venv\Scripts\python.exe -m streamlit run src/pdf_nlp_assistant/ui/streamlit_app.py --server.port 8501
```

Then open:

```
http://localhost:8501
```

## Troubleshooting

### `python` is not recognized
Always call `.venv\Scripts\python.exe` explicitly instead of `python`.

### Port `8501` is already in use
Inspect which process holds port `8501`:

```powershell
Get-NetTCPConnection -LocalPort 8501 -State Listen | Select-Object LocalAddress, LocalPort, OwningProcess
Get-Process -Id <PID>
```

Stop only the previous Streamlit process if it belongs to this project; do not stop unrelated processes.

### Missing model weights (expected honest behavior)
- **Sentiment IMDB (LSTM / GRU / SimpleRNN)**: `.keras` checkpoint files are not present in `model resultats\RNN_LSTM_GRU_IMDB_COMPARISON\`. The UI displays a clear warning and refuses to retrain or simulate predictions.
- **Translation (`m2m100-418m`)**: Only config/tokenizer files exist in `storage/models/m2m100-418m/`; model weight files are absent.
- **Abstractive Summarization (`mT5_multilingual_XLSum`)**: Local weights are absent. Extractive TF-IDF summarization works fully offline on CPU.
- **Speech (ASR / TTS)**: Local Whisper/MMS weights and `faster_whisper` are not installed. The UI reports the exact missing requirement.

## Running Verification Tests

```powershell
.venv\Scripts\python.exe -m py_compile src\pdf_nlp_assistant\ui\streamlit_app.py
.venv\Scripts\python.exe -m pytest tests\test_ui.py tests\test_license_gate.py tests\test_resources.py tests\test_model_manager.py tests\test_orchestrator.py -v
```
