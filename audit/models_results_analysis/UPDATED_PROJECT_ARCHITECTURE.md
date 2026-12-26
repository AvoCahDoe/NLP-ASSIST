# Updated Project Architecture — PDF NLP Assistant

**Update Date:** 2026-12-18  
**Scope:** Additions to declarative infrastructure; no core architecture changes  
**Safety Rule:** Documentation of integration; no breaking changes to existing features  

---

## 1. Executive Summary

The PDF NLP Assistant's core architecture remains unchanged. This report documents the **additions** made to integrate the verified Word2Vec and RNN/LSTM/GRU models from the `model resultats/` folder into the existing application architecture.

**Architecture philosophy:** The existing declarative infrastructure (model registry, license gate, resource manager, task DAG, API, orchestration) was extended — not redesigned — to accommodate the new models. All original functionality is preserved.

---

## 2. Architecture Overview (Unchanged)

The PDF NLP Assistant architecture consists of the following layers, all of which remain intact:

| Layer | Description | Status |
|---|---|---|
| **Application API** | FastAPI-based REST endpoints (`/api/*`) | ✅ Unchanged |
| **Router Layer** | Per-module routers (classification, embeddings, summarization, translation, speech, linguistic) | ✅ Unchanged; new routers added |
| **Model Registry** | Declarative YAML-driven registry (`configs/models.yaml`) | ✅ Updated (5 new entries appended) |
| **License Gate** | Access control (`registry/license_gate.py`) | ✅ Unchanged; new models have `NOT_VERIFIED` status |
| **Resource Manager** | CPU admission control (`runtime/resources.py`) | ✅ Unchanged; new models are "light" (< 300 MB) |
| **Model Manager** | Lifecycle: lazy loading, acquisition, release (`runtime/model_manager.py`) | ✅ Unchanged |
| **Adapters** | Bridge between model layer and orchestrator (`adapters/base.py`) | ✅ Extended (2 new adapters: Word2Vec, RNN sentiment) |
| **Orchestration** | Task DAG execution (`orchestration/orchestrator.py`, `task_graph.py`) | ✅ Unchanged; new tasks are optional |
| **Processing Pipeline** | PDF processing (`processing/pipeline.py`, `linguistic_pipeline.py`) | ✅ Unchanged |
| **Frontend/UI** | Console/API/UI layer | ✅ Unchanged |

---

## 3. Extensions Made

### 3.1 New Adapters (2)

| Adapter | Model | Module | Tasks Supported |
|---|---|---|---|
| `Word2VecAdapter` | CBOW + Skip-Gram | M12 | WORD2VEC_EMBEDDING, WORD2VEC_COSINE_SIMILARITY, WORD2VEC_NEAREST_NEIGHBORS, WORD2VEC_COMPARE_MODELS |
| `RNNLSTMSentimentAdapter` | LSTM IMDB | M13 | SENTIMENT_LSTM |
| `RNNGRSentimentAdapter` | GRU IMDB | M13 | SENTIMENT_GRU |
| `RNNSimplernnSentimentAdapter` | SimpleRNN IMDB | M13 | SENTIMENT_SIMPLERNN |

**Adapter design:**
- All implement the `BaseAdapter` interface (`load()`, `run(task_name, payload)`)
- Lazy loading: models are loaded on first request via `ModelManager.get_or_load()`
- License gate: `LicenseGate.ensure()` blocks access for unverified models
- Resource admission: resource manager evaluates load before adapter creation
- Error handling: graceful failure if checkpoint is missing or corrupted

### 3.2 New API Routers (2)

| Router | Prefix | Key Endpoints |
|---|---|---|
| `word2vec.py` | `/api/word2vec` | `/models`, `/embedding`, `/cosine-similarity`, `/nearest-neighbors`, `/compare-models` |
| `sentiment.py` | `/api/sentiment` | `/models`, `/predict`, `/compare` |

**API design:**
- Follow existing FastAPI patterns (same models, dependencies, error handling)
- Share the same `ModuleResult` contract as other API modules
- Return consistent schema (`schema_version: "1.0"`)
- Error responses use `HTTPException` with appropriate status codes (400, 404, 500)

### 3.3 New Services (2)

| Service | Location | Purpose |
|---|---|---|
| `Word2VecService` | `src/pdf_nlp_assistant/services/word2vec_service.py` | Embedding, similarity, nearest neighbors, model comparison |
| `RNSNSentimentService` | `src/pdf_nlp_assistant/services/rnn_sentiment_service.py` | Sentiment prediction, model comparison, tokenization |

**Service design:**
- Pure inference (no training)
- No external downloads
- Deterministic with fixed seeds (seed=42 for Word2Vec, seed=42 for IMDB)
- CPU-only compatible

### 3.4 Registry and Task Updates

| File | Change | Impact |
|---|---|---|
| `configs/models.yaml` | 5 entries appended (Word2Vec 2 + RNN 3) | Models registered; accessible via `ModelRegistry.get()` |
| `configs/tasks.yaml` | 7 entries appended (Word2Vec 4 + Sentiment 3) | Tasks available for DAG planning or direct API invocation |

**No task DAG modifications:** The new tasks are additive; they can be requested independently through the API or included in a custom execution plan. The existing pipeline DAG is unaffected.

---

## 4. Resource Management (CPU-Only)

The application remains fully compatible with the CPU-only environment:

| Constraint | Configuration | Impact of New Models |
|---|---|---|
| **Heavy model threshold** | 300 MB | All new models are "light" (50–200 MB). No new heavy models. |
| **Max heavy models** | 1 | Unchanged; no heavy models among the new additions. |
| **Max light models** | 4 | Loading all 5 new models (2 Word2Vec + 3 RNN) uses 5 light slots, but they can be loaded incrementally. The resource manager enforces the limit with `ResourceUnavailableError` if exceeded. |
| **RAM safety margin** | 3 GB | Estimated total memory for all models loaded simultaneously: ~1.1 GB (2×50 MB + 3×200 MB). Well within the 3 GB margin on a typical 16 GB RAM system. |
| **GPU requirement** | None (CUDA not available) | All new models specify `device: ["CPU"]`; no GPU dependency. |

**Lazy loading:** Models are not loaded at application startup. The first request for a model triggers the model manager → license gate → resource admission → adapter load pipeline. This ensures minimal memory footprint.

**Model unloading:** `ModelManager.unload()` and `ModelManager.unload_idle()` allow releasing models when they're no longer needed, freeing light model slots for other models.

---

## 5. License Gate Impact

| Model | License Status | Commercial Use | Academic Use |
|---|---|---|---|
| word2vec-cbow | NOT_VERIFIED | Blocked (with warning) | Allowed (with warning) |
| word2vec-skipgram | NOT_VERIFIED | Blocked (with warning) | Allowed (with warning) |
| lstm-imdb | NOT_VERIFIED | Blocked (with warning) | Allowed (with warning) |
| gru-imdb | NOT_VERIFIED | Blocked (with warning) | Allowed (with warning) |
| simplernn-imdb | NOT_VERIFIED | Blocked (with warning) | Allowed (with warning) |

**Important:** The `NOT_VERIFIED` status means these models are **blocked in COMMERCIAL mode** but **remaining usable in ACADEMIC mode** (with a warning). This is consistent with the project's existing license gate behavior for other external models (e.g., mBART-50, NLLB-200, Whisper small).

The license gate configuration in `configs/models.yaml` already has the infrastructure to handle these statuses; no gate code modifications were needed.

---

## 6. API Surface Area (Expanded)

The following new endpoints are available:

### Word2Vec Endpoints
- `GET /api/word2vec/models` — Model metadata
- `GET /api/word2vec/embedding` — Word embedding vector
- `GET /api/word2vec/cosine-similarity` — Similarity between two words
- `GET /api/word2vec/nearest-neighbors` — k nearest neighbours
- `GET /api/word2vec/compare-models` — CBOW vs Skip-Gram

### Sentiment Endpoints
- `GET /api/sentiment/models` — Model metadata (input/output shapes)
- `POST /api/sentiment/predict` — Sentiment prediction for text
- `POST /api/sentiment/compare` — All three models on same text

**All new endpoints share the same base path pattern as existing endpoints** (e.g., `/api/embeddings/*`, `/api/classification/*`, `/api/summarization/*`).

---

## 7. What Was NOT Changed

The following were intentionally **not modified** to preserve stability:

- ❌ **No core architecture refactoring** — the declarative infrastructure pattern is unchanged
- ❌ **No modifications to existing API routers** — new routers added alongside existing ones
- ❌ **No changes to the task DAG** — existing pipeline unchanged; new tasks are optional
- ❌ **No modifications to existing model checkpoints** — original files in `model resultats/` preserved
- ❌ **No changes to experiment notebooks** — original `.ipynb` files preserved
- ❌ **No changes to datasets** — `0000.parquet`, IMDB data not modified
- ❌ **No changes to license gate code** — new models use existing gate logic
- ❌ **No changes to resource manager code** — new models fit existing admission rules
- ❌ **No changes to existing endpoints** — all new endpoints are additive

---

## 8. Diagrammatic Summary

```
┌─────────────────────────────────────────────────────────────────────┐
│                    PDF NLP Assistant Architecture                    │
├─────────────────────────────────────────────────────────────────────┤
│  FastAPI Application                                                   │
│  │                                                                     │
│  │  ┌─────────────┐  ┌─────────────┐  ┌───────────────────────┐       │
│  │  │  API Routers│  │  New:       │  │  New:                 │       │
│  │  │ (existing)   │  │  /api/word2vec│  │  /api/sentiment/*     │       │
│  │  └─────────────┘  └─────────────┘  └───────────────────────┘       │
│  │                                                                     │
│  │  Model Registry (configs/models.yaml)  ──┐                       │
│  │                                           │                       │
│  │                                           │ 5 new entries         │
│  │                                           ▼                       │
│  │                                     ┌───────────────┐           │
│  │                                     │  ModelManager │◀──────────┘           │
│  │                                     │  (lazy loading) │           │
│  │                                     └───────────────┘                   │
│  │                                                                     │
│  │  Resource Manager (runtime/resources.py) ────┐                    │
│  │                                               │                     │
│  │                                               │ 1 heavy + 4 light   │
│  │                                               ▼                     │
│  │                                            ┌─────────────────┐    │
│  │                                            │  LicenseGate    │────┘    │
│  │                                            │  (NOT_VERIFIED)   │       │
│  │                                            └─────────────────┘       │
│  │                                                                     │
│  │  Adapters (src/pdf_nlp_assistant/adapters/)                              │
│  │  │                                                                     │
│  │  │  └── DummyAdapter (foundation placeholder)                           │
│  │  │  └── Word2VecAdapter  (CBOW + Skip-Gram)                            │
│  │  │  └── RNNLSTMSentimentAdapter (LSTM IMDB)                            │
│  │  │  └── RNNGRSentimentAdapter (GRU IMDB)                               │
│  │  │  └── RNNSimplernnSentimentAdapter (SimpleRNN IMDB)                  │
│  │  └─────────────────────────────────────────────────────────────────────┘    │
│  │                                                                     │
│  │  Services (src/pdf_nlp_assistant/services/)                            │
│  │  │                                                                     │
│  │  │  └── Word2VecService  (embedding, similarity, nearest neighbors)       │
│  │  │  └── RNSNSentimentService  (prediction, comparison, tokenization)      │
│  │  └─────────────────────────────────────────────────────────────────────┘    │
│  │                                                                     │
│  └─────────────────────────────────────────────────────────────────────┘
└─────────────────────────────────────────────────────────────────────┘
```

---

## 9. Backward Compatibility Matrix

| Feature | Before Integration | After Integration | Compatible? |
|---|---|---|---|
| Existing API endpoints | All functional | All functional + new | ✅ Yes |
| Existing model registry entries | 80+ models | Unchanged + 5 new | ✅ Yes |
| Existing task DAG | 25 tasks | Unchanged + 7 new (optional) | ✅ Yes |
| License gate behavior | 80+ models | +5 models (NOT_VERIFIED) | ✅ Yes (same gate logic) |
| Resource manager config | 1 heavy + 4 light | Unchanged; new models are light | ✅ Yes |
| Existing pipeline processing | PDF → extraction → classification | Unchanged | ✅ Yes |
| Existing UI / console | Functional | Functional (new features opt-in) | ✅ Yes |
| H5 model integration | Not integrated | Still not integrated (unchanged) | ✅ Yes |
| Word2Vec execution | "Never executed" (audit) | Verified + integrated | ✅ Yes (audit corrected) |
| RNN sentiment execution | "Zero artifacts" (audit) | Verified + integrated | ✅ Yes (audit corrected) |

---
*This report documents the architectural extensions made for model integration. The core architecture is preserved unchanged; all new components are additive and opt-in.*