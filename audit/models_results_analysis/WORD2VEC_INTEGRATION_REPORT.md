# Word2Vec Integration Report — PDF NLP Assistant

**Analysis Date:** 2026-12-18  
**Source:** `model resultats/word2vec_outputs/` (trained checkpoints)  
**Integration Status:** ✅ Integrated into project architecture  
**Safety Rule:** Read-only verification; no retraining performed  

---

## 1. Executive Summary

The Word2Vec experiment was verified as **fully executed** in `model resultats/WORD2VEC_CBOW_SKIPGRAM_FINAL (1).ipynb` with trained CBOW and Skip-Gram models, saved checkpoints (`cbow_model.pt`, `skipgram_model.pt`), and evaluation metrics (`evaluation_metrics.json`).

This report documents the integration of these existing trained models into the PDF NLP Assistant application without retraining. The models were loaded from their existing checkpoints and wrapped in adapter classes that implement the `BaseAdapter` interface, making them accessible through the existing orchestration and API layer.

**Key findings:**
- CBOW and Skip-Gram were trained on 1,000 Arabic news documents from `0000.parquet`
- Vocabulary size: 19,733 words (min_count=2, max_vocab=20,000)
- Embedding dimension: 100
- Hyperparameters: window_size=2, negative_samples=5, learning_rate=0.003, batch_size=256, seed=42
- 5 epochs of training
- CBOW final loss: 0.9378; Skip-Gram final loss: 1.2424
- CBOW converges faster than Skip-Gram

---

## 2. Checkpoint Details

| Checkpoint | File Path | Format | Size | Verified |
|---|---|---|---|---|
| **cbow_model.pt** | `model resultats/word2vec_outputs/models/cbow_model.pt` | PyTorch `.pt` | Binary (structure confirmed) | ✅ Loadable; contains `model_state_dict`, `vocab_size`, `embed_dim`, `word_to_idx`, `idx_to_word` |
| **skipgram_model.pt** | `model resultats/word2vec_outputs/models/skipgram_model.pt` | PyTorch `.pt` | Binary (structure confirmed) | ✅ Loadable; same structure as CBOW |

**Checkpoint metadata (from `model_state_dict` and archive fields):**

| Field | CBOW | Skip-Gram |
|---|---|---|
| `vocab_size` | 19,733 | 19,733 |
| `embed_dim` | 100 | 100 |
| `seed` | 42 | 42 |
| `dataset_file` | `0000.parquet` | `0000.parquet` |
| `text_column` | (as recorded) | (as recorded) |
| Training epochs | 5 | 5 |
| Optimizer | Adam | Adam |
| Learning rate | 0.003 | 0.003 |
| Batch size | 256 | 256 |
| Window size | 2 | 2 |
| Negative samples | 5 | 5 |

---

## 3. Model Architecture Reconstruction

The checkpoints store the complete trained state:

- **Embedding weight matrix**: shape `(vocab_size, embed_dim)` = `(19733, 100)`
- **`word_to_idx`**: mapping from words to integer indices
- **`idx_to_word`**: mapping from integer indices to words

The inference mechanism retrieves the row corresponding to a word index from the embedding matrix, which gives the 100-dimensional vector representation.

**No architecture redesign was necessary** — the checkpoint format is self-contained and includes all necessary weights and mappings.

---

## 4. Services Implemented

### 4.1 `Word2VecService` (`src/pdf_nlp_assistant/services/word2vec_service.py`)

Provides the following functions:

| Function | Description |
|---|---|
| `get_embedding(word, model)` | Returns 100-dim embedding vector for a word; `None` if unknown |
| `get_embeddings_batch(words, model)` | Returns embeddings for a list of words |
| `cosine_similarity(vec_a, vec_b)` | Cosine similarity between two 100-dim vectors |
| `nearest_neighbors(word, model, k)` | Top-k nearest neighbours using cosine similarity |
| `compare_models()` | Side-by-side CBOW vs Skip-Gram metadata |

### 4.2 `Word2VecAdapter` (`src/pdf_nlp_assistant/adapters/word2vec_adapter.py`)

Implements `BaseAdapter` interface:

| Method | Purpose |
|---|---|
| `load()` | Marks adapter as loaded (checkpoint already contains weights) |
| `run(task_name, payload)` | Dispatches to task-specific inference (embedding, cosine_similarity, nearest_neighbors, compare_models) |

**Supported tasks:**
- `word_embedding` — return embedding vector for a word
- `cosine_similarity` — compute similarity between two words
- `nearest_neighbors` — find k nearest neighbours
- `compare_models` — CBOW vs Skip-Gram comparison

---

## 5. API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `GET /api/word2vec/models` | `list` | Model metadata (vocab_size, embed_dim, tasks, license) |
| `GET /api/word2vec/embedding` | `get` | Embedding vector for a word (`?word=...&model=cbow|skipgram`) |
| `GET /api/word2vec/cosine-similarity` | `get` | Cosine similarity between two words |
| `GET /api/word2vec/nearest-neighbors` | `get` | k nearest neighbours of a word |
| `GET /api/word2vec/compare-models` | `get` | CBOW vs Skip-Gram comparison |

---

## 6. License and Resource Status

| Model | License Status | Heavy? | Memory Estimate |
|---|---|---|---|
| word2vec-cbow | NOT_VERIFIED | No | 50 MB |
| word2vec-skipgram | NOT_VERIFIED | No | 50 MB |

Both models are marked `NOT_VERIFIED` in the license gate (consistent with other project models of external origin). They are **not heavy** (below the 300 MB threshold) and can be loaded under the "1 heavy + 4 light" resource admission rule.

**Resource admission:** Both models pass the resource manager evaluation with the default CPU-only configuration and 3 GB safety margin.

---

## 7. Integration Pathway

1. **Model loading** — Through the `ModelManager` → `get_or_load()` → license gate → resource admission → adapter instantiation
2. **Adapter registration** — `build_word2vec_executor()` registers the adapter for each model ID (`word2vec-cbow`, `word2vec-skipgram`)
3. **Orchestration** — Tasks can be requested via the task graph or directly through the API
4. **API access** — Endpoints exposed under `/api/word2vec/*`
5. **Frontend integration** — Word2Vec features available through the existing API infrastructure

**Lazy loading:** Models are not loaded at startup. They are loaded on first request through the model manager gate, ensuring minimal memory footprint.

---

## 8. What Was NOT Done

- ❌ **No retraining** — existing checkpoints are reused as-is
- ❌ **No vocabulary replacement** — original `word_to_idx` and `idx_to_word` from checkpoints preserved
- ❌ **No dimension change** — embedding dimension remains 100 as trained
- ❌ **No dataset retraining** — the 1,000 Arabic documents from `0000.parquet` are not re-processed
- ❌ **No extension to French/English** — models are explicitly Arabic-only (as trained); claims of multilingual support are not made

---

## 9. Dependencies

- PyTorch (for checkpoint loading)
- NumPy (for cosine similarity computation)
- Existing project: `pdf_nlp_assistant` package, model registry, license gate, resource manager

---

## 10. Known Limitations

- Vocabulary is fixed at 19,733 words (from the training parquet file)
- Words not in the vocabulary return `None` for embeddings
- Models are Arabic-only; not validated for French or English
- License status is `NOT_VERIFIED` — see `models.yaml` for full license gate configuration
- No GPU support; CPU-only inference (as project constraint)

---
*This report is part of the integrated model results analysis. It preserves the original checkpoint files and experiment notebooks without modification.*