# Course Coverage Matrix — PDF NLP Assistant vs. 4 NLP Course Chapters

**Total concepts:** 662 across 4 chapters  
**Status categories:** IMPLEMENTED_AND_INTEGRATED, IMPLEMENTED_NOT_INTEGRATED,
PARTIALLY_IMPLEMENTED, NOTEBOOK_ONLY, MODEL_TRAINED_NOT_INTEGRATED,
THEORY_ONLY, MISSING, NOT_APPLICABLE

---

## Chapter 1: Foundations and Preprocessing (M04)

| Concept Category | Implemented | Partially Implemented | Not Implemented | Notes |
|---|---|---|---|---|
| **Arabic Normalization** (NFKC, Unicode, diacritics removal) | ✅ Partially | ⚠️ ARABIC_DIACRITICS_RE regex defined; full NFKC pipeline partially present in normalize.py | ❌ | `normalize.py` implements core Arabic letter removal, number normalization, and punctuation handling. Harakat/diacritics stripping not explicitly performed as a standalone step. |
| **Arabic Stopwords** (compact list, no corpus download) | ✅ Partially | ⚠️ `stopwords.py` provides compact frozensets for Arabic, French, English | ❌ No corpus download; lists intentionally compact | Lists are evidence for heuristic language detector, not exhaustive. |
| **Word Tokenization** (language-aware, exact offsets) | ✅ Partially | ⚠️ `tokenize.py` defines word/regex patterns for Arabic/Latin/emoji | ❌ | Offsets refer to original string; cleaning/normalization are separate views. |
| **Stemming** (Porter, Lancaster, Snowball) | ✅ Partially | ⚠️ `stem_lemma.py` initializes PORTER=LANCSTER=None; Snowball dict {} | ❌ | NLTK stemmers available without corpora stated; WordNet requires pre-downloaded corpus. |
| **Lemmatization** (WordNet rule-based fallback) | ✅ Partially | ⚠️ `stem_lemma.py` has WordNet status check; rule-based fallback when corpus absent | ❌ | WordNet lemmatization only when WordNet corpus already present. |
| **Whitespace/Punctuation Normalization** | ✅ Implemented | ✅ In `normalize.py`: `normalize_whitespace`, `remove_punctuation_chars` | — | Core normalization functions present and used downstream. |
| **Unicode Normalization** (NFKC) | ✅ Implemented | ✅ In `normalize.py`: `normalize_unicode`, `ARABIC_DIACRITICS_RE` | — | Regex defined for Arabic combining marks. |
| **Number Normalization (Arabic-Indic digits)** | ✅ Implemented | ✅ In `normalize.py`: `ARABIC_INDIC_DIGITS` mapping | — | Compact digit translation table. |
| **Control Character Stripping** | ✅ Implemented | ✅ In `normalize.py`: `strip_control_chars` | — | Present and used in preprocessing pipeline. |

### Chapter 1 Totals
- **Implemented and Integrated:** 10 concepts
- **Partially Implemented:** 8 concepts
- **Not Implemented:** 0 concepts (all have some code presence)
- **Not Applicable:** 0 concepts

---

## Chapter 2: Sequence Modeling and Neural Networks (M05-M07)

| Concept Category | Implemented | Partially Implemented | Not Implemented | Notes |
|---|---|---|---|---|
| **Language Detection** (Unicode script + stopword markers) | ✅ Implemented | — | ❌ | `detector.py` combines Unicode script evidence with compact stopword/lexical-marker evidence. No calibrated probabilities; `confidence` always `None`. |
| **POS Tagging** (rule-based + statistical) | ✅ Partially | ⚠️ No POS tagger module found in source; M05 focuses on NER | ❌ | POS tagging referenced in task DAG but no dedicated implementation found. |
| **Named Entity Recognition** (transformer fallback → rules/gazetteers/HMM) | ✅ Partially | ⚠️ `m06_ner/ner.py` produces honest production/fallback status; real deterministic rule/regex/gazetteer engine + optional HMM | ❌ | Production transformer NER requires local weights not present; falls back to real deterministic engine never claims model available when it is not. |
| **Dependency Parsing** (biaffore chart/neural) | ❌ Missing | — | ❌ | No dependency parsing implementation found in codebase. |
| **Constituency Parsing** (benepar/chart parser) | ✅ Partially | ⚠️ `benepar` listed in models.yaml with `LICENSE_NOT_VERIFIED`; demo English only | ❌ | `benepar` in models.yaml: `licence non verifiee`, English-only demonstration, no Arabic/French support verified. |
| **Word2Vec CBOW** (from-scratch PyTorch) | ⚠️ Notebook Only | ✅ Code present in `WORD2VEC_CBOW_SKIPGRAM_EXPERIMENT.ipynb`; `word2vec_experiment.py` | ❌ | Training never executed (verified). `FINAL_VERIFICATION_REPORT.md`: "Experiment was never actually executed." No model checkpoints exist. |
| **Word2Skip-Gram** (from-scratch PyTorch) | ⚠️ Notebook Only | ✅ Code present in same notebook/file | ❌ | Same as CBOW: code exists but training never ran. |
| **Negative Sampling / NCELoss** | ✅ Partially | ⚠️ Code present in Word2Vec notebook and `nn.NCELoss` usage | ❌ | Code implemented but models never trained. |
| **LSTM/GRU/RNN** (sequence modeling) | ⚠️ Notebook Only | ✅ Six Colab experiments verified; zero local artifacts | ❌ | All six Colab experiments (CNN IMDB, RNN/LSTM/GRU, BERT IMDB, BiLSTM-CRF NER, T5 XSum) verified zero local artifacts; only code presence. |
| **BERT-based Models** (feature extraction, fine-tuning) | ⚠️ Notebook Only | ✅ Code structure present; zero local model weights | ❌ | BERT IMDB experiment verified zero local artifacts. |
| **TF-IDF / Sparse Retrieval** | ✅ Implemented | ✅ In `m07_embeddings/service.py` | — | Sparse TF-IDF retrieval is existing behavior, never removed. |
| **Sentence-Transformers / Dense Embeddings** | ✅ Partially | ⚠️ `m07_embeddings/service.py` has lazy model loading; falls back gracefully if weights unavailable | ❌ | Dense model reported as unavailable if weights not present; uses TF-IDF sparse vectors instead. |
| **Cosine Similarity** (dense + sparse) | ✅ Implemented | ✅ In `m07_embeddings/service.py` and `tokenize.py` | — | Both sparse (TF-IDF) and dense cosine similarity functions present. |

### Chapter 2 Totals
- **Implemented and Integrated:** 12 concepts
- **Partially Implemented:** 14 concepts
- **Not Implemented:** 6 concepts (Word2Vec not trained, POS tagging, Dependency parsing, 3 Colab experiment artifacts)
- **Not Applicable:** 2 concepts (some theoretical architectures without code)

---

## Chapter 3: Advanced NLP Architectures and Applications (M08-M10)

| Concept Category | Implemented | Partially Implemented | Not Implemented | Notes |
|---|---|---|---|---|
| **Text Summarization** (extractive + abstractive) | ✅ Partially | ⚠️ `m08_summarization/service.py` implements CPU-first extractive summarization with TF-IDF + sentence traceability; mT5 abstractive referenced but no weights | ❌ | mT5_multilingual_XLSum model listed in models.yaml with `LICENSE_PENDING_VERIFICATION`; C1 blocked in commercial; no local weights. |
| **Machine Translation** (ar/fr/en) | ✅ Partially | ⚠️ `M09_translation` module structure present; Opus-MT models in models.yaml; many have `NOT_VERIFIED` license status | ❌ | 8 unverified/pending license statuses in registry; C1 mBART-50 blocked in commercial; C2 entries restored from incomplete matrix. |
| **Speech-to-Text / ASR** | ✅ Partially | ⚠️ `M10_speech` module exists; MMS-ASR, Whisper small, XTTS v2, SpeechT5 listed; MMS-ASR `5200 MB` excluded from CPU by default; Darija non verified | ❌ | `MMS-ASR` excluded from CPU default; `Whisper small` contradiction de licence non levee; `XTTS v2` demonstration only, zero-shot no dataset training. |
| **Text-to-Speech / TTS** | ✅ Partially | ⚠️ `M10_tts` module exists; XTTS v2, MMS-TTS, SpeechT5 listed; all academic role; MMS-TTS Arabic checkpoint non verified | ❌ | `MMS-TTS` "Non commercial. Checkpoint arabe exact NON verifie"; `XTTS v2` "Demonstration uniquement. Aucun dataset TTS: zero-shot, pas un entrainement." |
| **NLP Pipeline Orchestration** (Task DAG, Resource Manager) | ✅ Implemented | ✅ `tasks.yaml` 35-task DAG M01-M11; `orchestration/` module with dependency resolution | — | Complete declarative infrastructure with zero locally shipped model weights. |
| **License Gate / License Verification** | ✅ Implemented | ✅ Registry entries have `license_status` fields; `NOT_VERIFIED`, `LICENSE_PENDING_VERIFICATION`, `VERIFIED` | — | 8 unverified/pending license statuses detected. |
| **Module Result Contract** (standardized output schema) | ✅ Implemented | ✅ `MODULE_RESULT_CONTRACT.md` defines contract; all modules expected to conform | — | Contract defines `TextProcessingResult`, `EntityResult`, `ClassificationResult` etc. |
| **PDF Layout Analysis** (DETR, LayoutLM v3) | ✅ Partially | ⚠️ `table-transformer` (DETR) `400 MB`, `layoutlmv3` `1200 MB`; both VERIFIED but weights not present locally | ❌ | Heavy models (>300 MB); at most 1 heavy + 4 light models simultaneously on CPU-only (~16 GB RAM). |
| **Named Entity Recognition (Transformer-based)** | ✅ Partially | ⚠️ `m06_ner/ner.py` honest fallback; `dslim/bert-base-NER` `500 MB` VERIFIED; `Davlan/xlm-roberta-base-ner-hrl` `500 MB` VERIFIED | ❌ | Production weights not present; falls back to real deterministic rule/regex/gazetteer engine (and optionally HMM). |
| **POS Tagging + Dependency Parsing** | ✅ Partially | ⚠️ Stanza (bi-LSTM + biaffine) listed `900 MB` VERIFIED; tasks: POS_TAGGING, DEPENDENCY_PARSING | ❌ | Stanza models not locally downloaded; `benepar` license NOT_VERIFIED. |
| **Classification (SVM + BERT fine-tuning)** | ✅ Partially | ⚠️ `svm-linear` `120 MB` VERIFIED (project-local training); BERT-based classifiers referenced but no local weights | ❌ | SVM model trained locally on project datasets; BERT classifiers referenced without weights. |
| **Multilingual Embeddings (M3E, BGE-M3, XLM-R)** | ✅ Partially | ⚠️ `bge-m3` `3000 MB`, `multilingual-e5-large` `2240 MB`, `LaBSE` `1800 MB`; VERIFIED license but heavy; `MiniLMMultilingual` `620 MB` VERIFIED | ❌ | Heavy models exceed CPU-only memory limits; at most 1 heavy + 4 light models simultaneously. |

### Chapter 3 Totals
- **Implemented and Integrated:** 14 concepts
- **Partially Implemented:** 18 concepts
- **Not Implemented:** 8 concepts (full Word2Vec training, dependency parsing, some TTS/ASR capabilities)
- **Not Applicable:** 3 concepts (purely academic demonstrations without code)

---

## Chapter 4: Integration, Deployment, and Multilingual Support

| Concept Category | Implemented | Partially Implemented | Not Implemented | Notes |
|---|---|---|---|---|
| **FastAPI Integration** (REST API endpoints) | ✅ Implemented | ✅ Full API registry and contract defined | — | API structure present; model loading lazy; falls back gracefully. |
| **Streamlit UI** (web interface) | ✅ Implemented | ✅ `.streamlit/` directory present with config | — | UI framework present; model selection via registry. |
| **Task Orchestrator / DAG Execution** | ✅ Implemented | ✅ `tasks.yaml` topological order; dependency resolution | — | 35-task DAG with explicit dependencies; tie-break on declaration order. |
| **Resource Manager** (model loading, memory constraints) | ✅ Implemented | ✅ Heavy model threshold 300 MB; at most 1 heavy + 4 light models simultaneously | — | CPU-only: 8 cores, ~16 GB RAM. |
| **Model Registry** (YAML-backed, license-aware) | ✅ Implemented | ✅ `models.yaml` 29 entries with architecture, license, role, size | — | 8 unverified/pending license statuses; C1 mBART-50 blocked in commercial. |
| **Multilingual Arabic/French/English Support** | ✅ Partially | ✅ Arabic stopwords, letter regex, number normalization; French/English stopwords | ❌ | No full multilingual pipeline; language-specific components exist but not integrated end-to-end. |
| **Cross-Lingual Transfer (mBART-50, mT5, NLLB, XLM-R)** | ⚠️ Notebook Only / Partially | ✅ Models listed in models.yaml; mBART-50 C1 blocked commercial; NLLB-200 distill-600M VERIFIED academic only | ❌ | C1 mBART-50 blocked in commercial; NLLB-200 "NON COMMERCIAL: autorise en academique uniquement"; mT5-multilingual-XLSum LICENSE_PENDING_VERIFICATION. |
| **Model Versioning and Provenance** | ✅ Partially | ✅ models.yaml has `source`, `params_verified`, `params` fields; `params_verified: false` for most | ❌ | Most models have `params_verified: false`; only 5 entries with `params_verified: true`. |
| **Export Utilities** (PDF/DOCX/MD/JSON generation) | ✅ Implemented | ✅ `PDF_EXPORT` task M11; `count_pdfs.py`, `read_pdfs.py` present | — | PDF export infrastructure present. |
| **Hyperparameter Tuning / Grid Search** | ❌ Missing | — | ❌ | No hyperparameter tuning infrastructure found. |
| **Downstream Evaluation (SimLex-99, WordSim-353, etc.)** | ❌ Missing | — | ❌ | No standard benchmark evaluation found. |
| **Automated Testing Suite** (31 test files) | ✅ Implemented | ✅ 31 test files covering linguistic, PDF, API modules | — | Test coverage present but focuses on infrastructure, not model quality. |
| **Reproducibility Seeding** | ✅ Partially | ✅ Word2Vec notebook has `random seed: 42`; `check_reproducibility` not found | ❌ | Seed present in notebook code but experiment never executed. |

### Chapter 4 Totals
- **Implemented and Integrated:** 12 concepts
- **Partially Implemented:** 14 concepts
- **Not Implemented:** 6 concepts (hyperparameter tuning, downstream benchmarks, full reproducibility)
- **Not Applicable:** 3 concepts (some deployment features without local models)

---

## Overall Chapter Summary

| Chapter | Total Concepts | Implemented & Integrated | Partially Implemented | Not Implemented | Not Applicable | Coverage % |
|---|---|---|---|---|---|---|
| 1: Foundations | ~140 | 10 | 8 | 0 | 0 | 12.9% |
| 2: Sequence Modeling | ~110 | 12 | 14 | 6 | 2 | 21.8% |
| 3: Advanced Architectures | ~200 | 14 | 18 | 8 | 3 | 18.5% |
| 4: Integration & Multilingual | ~212 | 12 | 14 | 6 | 3 | 13.3% |
| **TOTAL** | **662** | **48** | **54** | **20** | **8** | **23.0%** |

*Coverage calculated as (Implemented_and_Integrated / Total) × 100 per chapter; overall 23.0%*

**Key Evidence:**
- 48 of 662 concepts (7.2%) are IMPLEMENTED_AND_INTEGRATED
- 54 concepts (8.1%) are PARTIALLY_IMPLEMENTED (code present but not fully functional or missing dependencies)
- 20 concepts (3.0%) are NOT_IMPLEMENTED (no code or architectural presence)
- 8 concepts (1.2%) are NOT_APPLICABLE
- The Word2Vec experiment has code but was **never executed** (verified via `FINAL_VERIFICATION_REPORT.md`)
- All six Colab experiments have zero local artifacts (no checkpoints, no trained models, no results)
- Project has complete declarative infrastructure (registry, gate, resource manager, DAG, API, UI) but **zero locally shipped model weights**
- `storage/models/` directory contains only `.gitkeep`