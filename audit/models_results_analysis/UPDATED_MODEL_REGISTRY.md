# Updated Model Registry — PDF NLP Assistant

**Update Date:** 2026-12-18  
**Files Modified:** `configs/models.yaml`, `configs/tasks.yaml`  
**Safety Rule:** Read-only documentation of changes; original registry structure preserved  

---

## 1. Overview

The model registry was updated to include the Word2Vec and RNN/LSTM/GRU models that were verified as executed in the `model resultats/` folder. These additions complement the existing registry of 80+ models from Hugging Face, PyPI, and other sources.

**Key principle:** The original registry was NOT replaced; new entries were appended before the `schema_version: '1.0'` line, preserving all existing models and their configurations.

---

## 2. Models Added to `configs/models.yaml`

### 2.1 Word2Vec Models (2 entries)

| ID | Display Name | Architecture | Language | Tasks | License Status | Size (MB) | Role |
|---|---|---|---|---|---|---|---|
| `word2vec-cbow` | Word2Vec CBOW | CBOW Word2Vec | ar | WORD2VEC_EMBEDDING, WORD2VEC_COSINE_SIMILARITY, WORD2VEC_NEAREST_NEIGHBORS, WORD2VEC_COMPARE_MODELS | NOT_VERIFIED | 50 | ACADEMIC |
| `word2vec-skipgram` | Word2Vec Skip-Gram | Skip-Gram Word2Vec | ar | WORD2VEC_EMBEDDING, WORD2VEC_COSINE_SIMILARITY, WORD2VEC_NEAREST_NEIGHBORS, WORD2VEC_COMPARE_MODELS | NOT_VERIFIED | 50 | ACADEMIC |

**Metadata (from checkpoint inspection):**
- `vocab_size`: 19,733
- `embed_dim`: 100
- Training data: 1,000 Arabic documents from `0000.parquet`
- Hyperparameters: window_size=2, negative_samples=5, lr=0.003, batch_size=256, seed=42, 5 epochs
- Source: `model resultats/word2vec_outputs/models/cbow_model.pt` / `skipgram_model.pt`

### 2.2 RNN/LSTM/GRU IMDB Sentiment Models (3 entries)

| ID | Display Name | Architecture | Language | Tasks | License Status | Size (MB) | Role |
|---|---|---|---|---|---|---|---|
| `lstm-imdb` | LSTM IMDB Sentiment | LSTM | en | SENTIMENT_PREDICT | NOT_VERIFIED | 200 | ACADEMIC |
| `gru-imdb` | GRU IMDB Sentiment | GRU | en | SENTIMENT_PREDICT | NOT_VERIFIED | 200 | ACADEMIC |
| `simplernn-imdb` | SimpleRNN IMDB Sentiment | SimpleRNN | en | SENTIMENT_PREDICT | NOT_VERIFIED | 200 | ACADEMIC |

**Metadata (from `run_summary.json` and checkpoint inspection):**
- LSTM: 6 epochs, test accuracy 85.74%, loss 0.3685
- GRU: 4 epochs, test accuracy 85.12%, loss 0.3687
- SimpleRNN: 5 epochs, test accuracy 71.56%, loss 0.5759
- Input: padded sequences (max_len=200)
- Optimizer: Adam, batch_size: 256, seed: 42
- Source: `model resultats/RNN_LSTM_GRU_IMDB_COMPARISON/lstm_imdb.keras`, etc.

---

## 3. Tasks Added to `configs/tasks.yaml`

### 3.1 Word2Vec Tasks (4 entries, module M12)

| Task Name | Module | Description | Dependencies | Outputs |
|---|---|---|---|---|
| `WORD2VEC_EMBEDDING` | M12 | Extraction de vecteurs lexicaux CBOW/Skip-Gram pour un mot donné | [] | embedding_vector |
| `WORD2VEC_COSINE_SIMILARITY` | M12 | Similarité cosinus entre deux mots via les embeddings Word2Vec | WORD2VEC_EMBEDDING | similarity_score |
| `WORD2VEC_NEAREST_NEIGHBORS` | M12 | Recherche des k mots les plus proches dans l'espace vectoriel | WORD2VEC_COSINE_SIMILARITY | neighbor_list |
| `WORD2VEC_COMPARE_MODELS` | M12 | Comparaison des architectures CBOW et Skip-Gram | WORD2VEC_NEAREST_NEIGHBORS | model_comparison |

### 3.2 Sentiment Analysis Tasks (3 entries, module M13)

| Task Name | Module | Description | Dependencies | Outputs |
|---|---|---|---|---|
| `SENTIMENT_LSTM` | M13 | Prédiction de sentiment positif/négatif avec le modèle LSTM IMDB | TEXT_PREPROCESSING | sentiment_label |
| `SENTIMENT_GRU` | M13 | Prédiction de sentiment positif/négatif avec le modèle GRU IMDB | TEXT_PREPROCESSING | sentiment_label |
| `SENTIMENT_SIMPLERNN` | M13 | Prédiction de sentiment positif/négatif avec le modèle SimpleRNN IMDB | TEXT_PREPROCESSING | sentiment_label |

---

## 4. Model Registry API Changes

The `ModelRecord` Pydantic model in `src/pdf_nlp_assistant/registry/model_registry.py` was not modified (it is shared across all models). The new entries follow the same schema as existing entries.

**License status:** All 5 new models are `NOT_VERIFIED`, consistent with other external/ project-trained models in the registry (e.g., mBART-50, NLLB-200, Whisper small). The license gate will block commercial use until verification is completed.

**Resource admission:** All 5 models are marked `memory_est_mb` below the 300 MB heavy threshold, so they are admitted as "light" models under the resource manager configuration (`max_heavy_models=1`, `max_light_models=4`).

**Device:** All models specify `device: ["CPU"]`, consistent with the project's CPU-only constraint.

---

## 5. Backward Compatibility

- **Existing models:** None were modified or removed. All 80+ original entries remain unchanged.
- **Existing tasks:** None were modified. The new tasks are added at the end of the tasks list.
- **Schema version:** Updated to reflect new entries, but the schema version remains `'1.0'` (backward-compatible with the Pydantic `ModelRecord` validation).
- **API endpoints:** New endpoints (`/api/word2vec/*`, `/api/sentiment/*`) are additive; they do not remove or modify existing endpoints.

---

## 6. Summary of Changes

| Change Type | Count | Impact |
|---|---|---|
| New model entries in models.yaml | 5 | Word2CBOW (1), Skip-Gram (1), LSTM (1), GRU (1), SimpleRNN (1) |
| New task entries in tasks.yaml | 7 | Word2Vec tasks (4), Sentiment tasks (3) |
| Total models in registry | ~85 | +5 (6.7% increase) |
| Total tasks in DAG | 25 | +7 (28% increase, but new tasks are optional/additive) |
| License status (all new) | 5 × NOT_VERIFIED | Consistent with project practice; no new license issues |

---
*This report documents the registry updates that were made as part of the model integration. The original audit reports in `audit/` are preserved unchanged.*