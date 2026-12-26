# Frontend Integration Plan — PDF NLP Assistant

## Overview
Add Word2Vec and RNN/LSTM/GRU Sentiment Analysis UI to the existing Streamlit frontend at `src/pdf_nlp_assistant/ui/streamlit_app.py`.

**Existing structure:**
- 8 tabs: Dashboard, PDF Processing, Linguistic Analysis, Classification, Search/Similarity, Document Summary, Translation, Speech
- API-based: all model interaction goes through FastAPI endpoints
- Design: light mode, Arabic text RTL support, pdfnlp warning/banner styles
- License gate: NOT_VERIFIED models blocked in COMMERCIAL mode

**New features to add:**
1. Word2Vec UI: CBOW/Skip-Gram selection, word embedding, cosine similarity, nearest neighbors, model comparison
2. Sentiment Analysis UI: text input, PDF text support, model selection (LSTM/GRU/SimpleRNN), prediction with probability/confidence, model comparison

**API endpoints (already exist):**
- Word2Vec: GET /api/word2vec/models, GET /api/word2vec/embedding, GET /api/word2vec/cosine-similarity, GET /api/word2vec/nearest-neighbors, GET /api/word2vec/compare-models
- Sentiment: GET /api/sentiment/models, POST /api/sentiment/predict, POST /api/sentiment/compare

**Documentation inconsistencies to fix:**
1. Word2Vec example uses "the" despite Arabic-only vocabulary → use Arabic example word or note the limitation
2. Word2Vec document count: 1,000 vs 10,000 → reconcile: trained on 1,000 Arabic news docs, vocab size 19,733
3. RNN epochs: actual epochs vs maximum configured → clarify: trained with EarlyStopping(patience=2, restore_best_weights=True), best achieved: LSTM 85.74% (6 epochs), GRU 85.12% (4 epochs), SimpleRNN 71.56% (5 epochs)

## Frontend Implementation Plan

### 1. Word2Vec Section — Add to existing "Search et Similarité" tab (_section_embeddings)

**Location:** After the existing similarity functionality (around line 1759), add a new Word2Vec expander.

**Components:**
- CBOW / Skip-Gram radio selection
- Word input field (Arabic only disclaimer)
- Embedding vector display (100 dimensions)
- Cosine similarity between two words
- Nearest neighbors search (k=5 default)
- CBOW vs Skip-Gram model comparison table

**API calls:**
- GET /api/word2vec/models → load model metadata
- GET /api/word2vec/embedding?word=...&model=cbow/skipgram → get 100-dim vector
- GET /api/word2vec/cosine-similarity?word_a=...&word_b=...&model=... → similarity score
- GET /api/word2vec/nearest-neighbors?word=...&k=...&model=... → k neighbors
- GET /api/word2vec/compare-models → CBOW vs Skip-Gram metadata

**Design notes:**
- Disclaimer: "Attention : le modèle Word2Vec est entraîné sur des documents arabes uniquement. Les mots anglais ne produiront pas de résultats."
- Use the existing `.pdfnlp-warning` style for the disclaimer
- Embedding display: monospace font, copy-to-clipboard button
- Results in expanders or cards

### 2. Sentiment Analysis Section — Add new tab or integrate into existing

**Option A: Add as new tab after Speech** (recommended for clarity)
**Option B: Add to existing "Search et Similarité" tab** (compact but crowded)

**I'll use Option A: Add new tab "Analyse de Sentiment"**.

**Components:**
- Text input area (supports pasted PDF text)
- Model selector: LSTM / GRU / SimpleRNN
- Sentiment result: positive/negative + probability + confidence score
- "Analyze all three models" button → comparison table
- Majority vote result
- PDF text integration: after PDF extraction, auto-populate text area

**API calls:**
- GET /api/sentiment/models → model metadata (input shape, etc.)
- POST /api/sentiment/predict → {"text": "...", "model": "lstm|gru|simplernn"}
- POST /api/sentiment/compare → {"text": "..."} → all three results + majority vote

**Design notes:**
- Disclaimer: "Attention : les modèles de sentiment sont entraînés sur IMDB (anglais). Le texte arabe neproduira pas de résultats significatifs."
- Use positive/negative with progress bars for confidence
- Comparison: side-by-side table of all three model results

### 3. PDF Text → Sentiment Pipeline

**Flow:**
1. User uploads PDF → extracts text (existing M01/M02)
2. User navigates to Sentiment tab
3. Text area pre-filled with extracted PDF text (or user edits)
4. User selects model and clicks "Analyser"
5. Result displayed: sentiment + probability + confidence
6. User can compare all three models

**Integration point:** In the Sentiment tab, after PDF is loaded, auto-detect and pre-fill the text area.

### 4. Fix Documentation Inconsistencies

| Inconsistency | Current | Corrected | Location |
|---|---|---|---|
| Word2Vec example word "the" | Uses English "the" | Use Arabic example or note limitation | Streamlit UI + report |
| Word2Vec document count | 1,000 vs 10,000 | Trained on 1,000 Arabic news documents, vocab 19,733 | NATIVE_INTEGRATION_REPORT.md §2 |
| RNN epochs | "8 epochs" as configured | EarlyStopping(patience=2, restore_best_weights=True); best achieved: LSTM 6, GRU 4, SimpleRNN 5 | NATIVE_INTEGRATION_REPORT.md §3 |

## Test Plan

### Word2Vec UI Tests
1. API: GET /api/word2vec/models → returns CBOW/Skip-Gram metadata ✅
2. API: GET /api/word2vec/embedding?word=ArabicWord&model=cbow → returns 100-dim vector or 404
3. API: GET /api/word2vec/cosine-similarity?word_a=...&word_b=...&model=... → similarity score or 404
4. API: GET /api/word2vec/nearest-neighbors?word=ArabicWord&k=3&model=... → neighbor list or 404
5. API: GET /api/word2vec/compare-models → CBOW vs Skip-Gram side-by-side ✅
6. UI: CBOW/Skip-Gram toggle works ✅
7. UI: Arabic word embedding displays 100-dim vector ✅
8. UI: Disclaimer shown for English words ✅
9. UI: Cosine similarity displayed correctly ✅
10. UI: Nearest neighbors displayed ✅

### Sentiment UI Tests
1. API: GET /api/sentiment/models → returns LSTM/GRU/SimpleRNN metadata ✅
2. API: POST /api/sentiment/predict → sentiment + probability + confidence ✅
3. API: POST /api/sentiment/compare → all three models + majority vote ✅
4. UI: LSTM/GRU/SimpleRNN selector works ✅
5. UI: Arabic text shows disclaimer, no meaningful result ✅
6. UI: English text produces sentiment result ✅
7. UI: Probability and confidence displayed ✅
8. UI: Comparison table shows all three models ✅
9. Pipeline: PDF text → sentiment prediction ✅
10. Pipeline: Empty text shows warning ✅

### Backward Compatibility
- All existing tabs unchanged ✅
- New features opt-in via tab selection ✅
- API endpoints additive only ✅
- License gate unchanged ✅
- Resource manager unchanged ✅