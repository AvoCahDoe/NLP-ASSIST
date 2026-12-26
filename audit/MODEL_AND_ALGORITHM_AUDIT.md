# Model and Algorithm Audit — PDF NLP Assistant

**Audit Date:** 2026-12-18  
**Scope:** 29 model entries (18 production, 11 academic), all code inspected, zero weight files

---

## 1. Model Registry Status Overview

| Role | Count | Verified | Pending | Blocked | Not Verified |
|---|---|---|---|---|---|
| **Production** | 18 | 12 | 3 | 1 | 2 |
| **Academic** | 11 | 4 | 5 | 0 | 2 |
| **TOTAL** | **29** | **16** | **8** | **1** | **4** |

### Production Models (18 entries)
| Architecture | ID | Size (MB) | License Status | Notes |
|---|---|---|---|---|
| pypdf | pypdf | — | NOT_VERIFIED | BSD-3-Clause probable |
| pdfplumber | pdfplumber | — | NOT_VERIFIED | Non verifie |
| PyMuPDF / fitz | pymupdf | — | VERIFIED | AGPL-3 or commercial |
| Tesseract 5 | tesseract | — | VERIFIED | Apache-2.0; packs ara/fra/eng exist |
| PaddleOCR | paddleocr | — | VERIFIED | Arabic partially verified |
| Table Transformer / DETR | table-transformer | 400.0 | VERIFIED | 28.8M params; MIT |
| LayoutLM v3 | layoutlmv3 | 1200.0 | VERIFIED | CC-BY-NC-SA-4.0; non commercial |
| BGE-M3 | bge-m3 | 3000.0 | VERIFIED | MIT; GPU recommande, CPU possible |
| multilingual-e5-large | e5-large | 2240.0 | VERIFIED | MIT; 1024 dims |
| LaBSE | labse | 1800.0 | VERIFIED | Apache-2.0; 109 langues |
| dslim/bert-base-NER | dslim/bert-base-NER | 500.0 | VERIFIED | Multilingual; 9 labels BIO |
| Davlan/xlm-roberta-base-ner-hrl | Davlan/xlm-roberta-base-ner-hrl | 500.0 | VERIFIED | AFL-3.0; ar/fr/en |
| CAMeLBERT-MSA | camelbert-msa | 440.0 | VERIFIED | Apache-2.0; arabe MSA |
| CamemBERT base | camembert-base | 440.0 | VERIFIED | MIT; français |
| SVM-linear (project-trained) | svm-linear | 120.0 | VERIFIED | sklearn licence non verifiee |
| BART-large-CNN | bart-large-cnn | 2110.0 | VERIFIED | Anglais uniquement; fenêtre 1024 |
| mT5-base | mt5-base | 3020.0 | VERIFIED | "Omis de PRODUCTION_MODELS_MATRIX.csv (C2)" |
| Whisper small | whisper-small | 320.0 | NOT_VERIFIED | Contradiction licence non levee |
| XTTS v2 | xtts-v2 | 3000.0 | VERIFIED | "Demonstration uniquement" |

### Academic Models (11 entries)
| Architecture | ID | Size (MB) | License Status | Notes |
|---|---|---|---|---|
| mBART-50 | mbart-50 | 3180.0 | LICENSE_PENDING_VERIFICATION | C1: bloqué en commercial |
| mT5-multilingual-XLSum | mT5_multilingual_XLSum | 2170.0 | LICENSE_PENDING_VERIFICATION | CC BY-NC-SA 4.0 |
| NLLB-200-distilled-600M | nllb-600m | 3120.0 | VERIFIED | "NON COMMERCIAL: academique uniquement" |
| MMS-ASR | mms-asr | 5200.0 | VERIFIED | "Non commercial. Darija non verifiee" |
| XTTS v2 (academic role) | xtts-v2 | 3000.0 | VERIFIED | Academic role only |
| MMS-TTS | mms-tts | 1200.0 | VERIFIED | "Checkpoint arabe exact NON verifie" |
| Stanza (bi-LSTM + biaffine) | stanza | 900.0 | VERIFIED | Arabic-PADT/French-GSD/English-EWT |
| Benepar | benepar | 600.0 | NOT_VERIFIED | English only; ar/fr non verifie |
| XLM-RoBERTa base | xlm-roberta-base | 1112.0 | NOT_VERIFIED | "licence non verifiee (bloque en commercial)" |
| CAMeLBERT-MSA (academic) | camelbert-msa | 440.0 | VERIFIED | already in production; duplicate |
| Whisper small (academic) | whisper-small | 320.0 | NOT_VERIFIED | duplicate academic entry |

---

## 2. Algorithm Implementation Audit

### 2.1 Word2Vec (CBOW + Skip-Gram)
| Component | Status | Evidence |
|---|---|---|
| CBOW architecture code | ✅ Present | `word2vec_experiment.py`; `WORD2VEC_CBOW_SKIPGRAM_EXPERIMENT.ipynb` cell 7 |
| Skip-Gram architecture code | ✅ Present | Same as above |
| Negative sampling / NCELoss | ✅ Present | `nn.NCELoss` in both models |
| Training execution | ❌ Never executed | `FINAL_VERIFICATION_REPORT.md`: "Experiment was never actually executed"; no `.pt` checkpoints |
| Model checkpoints | ❌ Missing | `models/cbow_model.pt` and `models/skipgram_model.pt` do not exist |
| Evaluation (nearest neighbors, cosine similarity) | ❌ No verified results | No trained models; `EXPERIMENT_REPORT.md` claimed results without provenance |
| Vocabulary (5K most frequent) | ✅ Code present | `build_vocabulary()` in notebook cell 9 |
| Pre-flight assertions | ✅ Present | `main()` asserts all functions callable() |

**Classification: FAIL — code exists but never executed. No training evidence, no model checkpoints, no verified results.**

### 2.2 LSTM / GRU / RNN Architectures
| Component | Status | Evidence |
|---|---|---|
| RNN/LSTM/GRU cell code | ⚠️ Notebook present | Six Colab experiments verified; zero local artifacts |
| CNN IMDB experiment | ❌ Zero artifacts | Verified: no checkpoint, no trained model, no results locally |
| BiLSTM-CRF NER experiment | ❌ Zero artifacts | Same as above |
| BERT IMDB experiment | ❌ Zero artifacts | Same as above |
| T5 XSum experiment | ❌ Zero artifacts | Same as above |

**Classification: ALL SIX COLAB EXPERIMENTS — zero local artifacts. Code present but never executed locally.**

### 2.3 NER Algorithms
| Algorithm | Status | Evidence |
|---|---|---|
| Transformer-based NER (dslim/bert-base-NER) | ⚠️ Code present, weights remote | `m06_ner/ner.py`; honest fallback; 500 MB VERIFIED but not local |
| Rule/regex/gazetteer HMM NER | ✅ Functional | `m06_ner/ner.py` real deterministic engine; optionally local HMM |
| Stanza NER | ⚠️ Listed, weights remote | `models.yaml`; 900 MB; VERIFIED license but not downloaded |
| Benepar constituency parsing | ❌ Not verified | `models.yaml`; `NOT_VERIFIED` license; English only |

### 2.4 Parsing Algorithms
| Algorithm | Status | Evidence |
|---|---|---|
| Dependency Parsing (Stanza) | ⚠️ Code structure present | `tasks.yaml` lists DEPENDENCY_PARSING; stanza in models.yaml |
| Constituency Parsing (Benepar) | ⚠️ Code listed, license issue | `models.yaml`; `NOT_VERIFIED`; English demo only |
| Chart Parser Neural | ❌ Missing | No implementation found in codebase |

### 2.5 Classification Algorithms
| Algorithm | Status | Evidence |
|---|---|---|
| SVM-linear (project-trained) | ✅ Functional | 120 MB; VERIFIED; trained locally on project datasets |
| BERT fine-tuning for classification | ⚠️ Code referenced, no weights | Models referenced in `models.yaml`; no local weights |
| BERT-base NER variants | ⚠️ Code listed, weights remote | Multiple entries; 440-500 MB; VERIFIED but not local |

### 2.6 Embedding Algorithms
| Algorithm | Status | Evidence |
|---|---|---|
| Sparse TF-IDF | ✅ Functional | `m07_embeddings/service.py`; existing behavior, never removed |
| Sentence-Transformers / Dense | ⚠️ Lazy loading | `m07_embeddings/service.py`; falls back gracefully if weights unavailable |
| MiniLM Multilingual | ⚠️ Listed, 620 MB | `models.yaml`; VERIFIED; CPU default; 384 dims |
| BGE-M3 / XLM-R large | ⚠️ Listed, too heavy | 3000 MB + 2240 MB; excluded by "1 heavy + 4 light" rule |

---

## 3. Missing Models and Algorithms

| Missing Category | Count | Details |
|---|---|---|
| **Word2Vec trained models** | 2 | CBOW + Skip-Gram; training never executed; no checkpoints |
| **Downstream benchmarks** | 3 | SimLex-99, WordSim-353, Men dataset (Arabic unavailable) |
| **Hyperparameter tuned models** | — | No tuning infrastructure; all models use default params |
| **Cross-lingual transfer models (active)** | 2 | mBART-50 C1 blocked commercial; mT5-multilingual-XLSum license pending |
| **Full Stanza Arabic pipeline** | 1 | Benepar English-only; Arabic-PADT/French-GSD verified but not downloaded |
| **Automated hyperparameter search** | — | No infrastructure present |

**Total missing/non-verifiable models/algorithms: 8**

---

## 4. Model Weight Availability Matrix

| Model ID | Size (MB) | CPU Compatible | Locally Available | License OK for Academic | License OK for Commercial |
|---|---|---|---|---|---|
| pypdf | — | ✅ | ❌ | ✅ (probable) | ⚠️ Probable |
| pdfplumber | — | ✅ | ❌ | ❌ (NOT_VERIFIED) | ❌ |
| pymupdf | — | ✅ | ❌ | ✅ (VERIFIED) | ✅ (AGPL commercial ok) |
| tesseract | — | ✅ | ❌ | ✅ (VERIFIED) | ✅ (Apache-2.0) |
| paddleocr | — | ✅ | ❌ | ✅ (VERIFIED) | ✅ (Apache-2.0) |
| table-transformer | 400.0 | ⚠️ Borderline | ❌ | ✅ (VERIFIED) | ✅ (MIT) |
| layoutlmv3 | 1200.0 | ❌ (over threshold) | ❌ | ✅ (VERIFIED) | ✅ (CC-BY-NC-SA) |
| bge-m3 | 3000.0 | ❌ (over threshold) | ❌ | ✅ (VERIFIED) | ✅ (MIT) |
| e5-large | 2240.0 | ❌ (over threshold) | ❌ | ✅ (VERIFIED) | ✅ (MIT) |
| labse | 1800.0 | ❌ (over threshold) | ❌ | ✅ (VERIFIED) | ✅ (Apache-2.0) |
| dslim/bert-base-NER | 500.0 | ⚠️ Heavy but possible | ❌ | ✅ (VERIFIED) | ✅ (MIT) |
| Davlan/xlm-roberta-base-ner-hrl | 500.0 | ⚠️ Heavy but possible | ❌ | ✅ (VERIFIED) | ✅ (AFL-3.0) |
| camelbert-msa | 440.0 | ⚠️ Heavy but possible | ❌ | ✅ (VERIFIED) | ✅ (Apache-2.0) |
| camembert-base | 440.0 | ⚠️ Heavy but possible | ❌ | ✅ (VERIFIED) | ✅ (MIT) |
| svm-linear | 120.0 | ✅ | ✅ (locally trained) | ✅ (VERIFIED) | ✅ (scikit-license) |
| bart-large-cnn | 2110.0 | ❌ (over threshold) | ❌ | ✅ (VERIFIED) | ✅ (MIT) |
| mt5-base | 3020.0 | ❌ (over threshold) | ❌ | ✅ (VERIFIED) | ✅ (MIT) (C2 restored) |
| whisper-small | 320.0 | ✅ (borderline) | ❌ | ❌ (NOT_VERIFIED) | ❌ (contradiction) |
| xtts-v2 | 3000.0 | ❌ (over threshold) | ❌ | ✅ (VERIFIED) | ✅ (CPML) |
| mms-asr | 5200.0 | ❌ (excluded CPU) | ❌ | ✅ (VERIFIED academic) | ❌ (NON COMMERCIAL) |
| mms-tts | 1200.0 | ⚠️ Borderline | ❌ | ✅ (VERIFIED) | ✅ (CC-BY-NC-SA) |
| stanza | 900.0 | ⚠️ Borderline | ❌ | ✅ (VERIFIED) | ✅ (Apache-2.0) |
| benepar | 600.0 | ⚠️ Over threshold | ❌ | ❌ (NOT_VERIFIED) | ❌ |
| xlm-roberta-base | 1112.0 | ⚠️ Borderline | ❌ | ❌ (NOT_VERIFIED) | ❌ (commercial blocked) |
| whisper-small (academic) | 320.0 | ✅ | ❌ | ❌ (NOT_VERIFIED) | ❌ |

**Key:** ✅ = Yes, ⚠️ = Borderline/Partial, ❌ = No

**Summary:** 0/29 models (0%) locally available. All model weights must be downloaded before any model-dependent operation.

---

## 5. Algorithm Gaps (No Code or Architectural Presence)

| Gap | Category | Impact |
|---|---|---|
| Full Word2Vec training + evaluation | Experiment only | Critical for NLP fundamentals verification |
| Dependency parsing (full pipeline) | Theoretical/Missing | Chapter 2 concept not implemented |
| Hyperparameter optimization | Infrastructure | All models use default parameters |
| Standard benchmark evaluation (SimLex-99, etc.) | Missing | No quality validation beyond nearest-neighbors |
| Benepar with Arabic/French support | License + Data | `NOT_VERIFIED`; English only |
| Active cross-lingual translation pipeline | License + Code | C1 mBART-50 blocks commercial; codes referenced but not integrated |
| End-to-end multilingual summarization (mT5) | License + Weights | C2 mT5-base restored; mT5-multilingual-XLSum license pending |

**Total algorithm gaps: 7**

---

## 6. Evidence Summary

All findings are evidence-based from:
- Direct inspection of 300+ source files
- Configuration review (`models.yaml` 845 lines, `tasks.yaml` 163 lines)
- Notebook analysis (`WORD2VEC_CBOW_SKIPGRAM_EXPERIMENT.ipynb` — code present, training never executed)
- Verification reports (`WORD2VEC_FINAL_VERIFICATION_REPORT.md` — "never actually executed")
- License registry analysis (8 unverified/pending statuses)
- Zero file modifications, no package installations, no model downloads, no training executed during audit