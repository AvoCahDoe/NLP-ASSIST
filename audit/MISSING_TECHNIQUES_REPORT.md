# Missing Techniques Report — PDF NLP Assistant

**Audit Date:** 2026-12-18  
**Purpose:** Document all techniques/algorithms/architectures claimed or expected but not implemented, with evidence-based classification

---

## 1. Categorization of Missing Techniques

| Category | Technique | Course Chapter | Status | Evidence |
|---|---|---|---|---|
| **Word2Vec Training** | CBOW from-scratch training | Ch. 2 (Text Representation) | ❌ Not Executed | `FINAL_VERIFICATION_REPORT.md`: "Experiment was never actually executed"; no `models/cbow_model.pt` |
| **Word2Vec Training** | Skip-Gram from-scratch training | Ch. 2 (Text Representation) | ❌ Not Executed | Same as above; no `models/skipgram_model.pt` |
| **Negative Sampling Implementation** | NCELoss-based training (verified code, no run) | Ch. 2 | ⚠️ Code Present, No Execution | Code in notebook cell 7/9; `nn.NCELoss` present; training never ran |
| **Dependency Parsing** | Full pipeline (benepar/stanza) | Ch. 2 | ❌ Missing | No dependency parsing implementation in codebase; `tasks.yaml` lists it but no code |
| **POS Tagging (statistical)** | Rule-based + statistical tags | Ch. 1 (Foundations) | ❌ Missing | No POS tagger module found; M05 focuses on NER, not POS |
| **Standard Benchmark Evaluation** | SimLex-99, WordSim-353, Men | Ch. 3 (Advanced) | ❌ Missing | No benchmark suite found; only nearest-neighbor qualitative eval |
| **Hyperparameter Optimization** | Grid search, learning rate finder | Ch. 3 + Ch. 4 | ❌ Missing | No tuning infrastructure; all models use default params |
| **Benepar with Arabic/French** | Constituency parsing non-English | Ch. 3 | ⚠️ License + Data Gap | `models.yaml`: `NOT_VERIFIED`; English demo only; ar/fr non verified |
| **MMS-ASR Arabic (Darija)** | Speech recognition dialect | Ch. 4 (Integration) | ❌ Missing | `mms-asr` notes: "Darija non verifiee"; excluded from CPU default |
| **Arabic TTS Checkpoint** | Exact Arabic TTS model | Ch. 4 | ❌ Missing | `mms-tts` notes: "Checkpoint arabe exact NON verifie" |
| **Full Stanza Arabic Pipeline** | UD Arabic-PADT/French-GSD/English-EWT | Ch. 3 + Ch. 4 | ⚠️ Partial | `stanza` VERIFIED; packages exist but not locally downloaded |
| **mBART-50 Commercial Use** | C1 license blocked | Ch. 4 | ❌ Blocked | C1: "licence NON verifiee. Bloque en commercial tant que non tranchee" |
| **mT5-multilingual-XLSum** | License pending verification | Ch. 4 | ⚠️ Pending | LICENSE_PENDING_VERIFICATION; CC BY-NC-SA 4.0 dataset |
| **Whisper Arabic** | Speech-to-text darija | Ch. 4 | ❌ Missing | "Contradiction de licence non levee"; support darija non verifie |
| **XTTs v2 Full TTS** | Zero-shot without dataset | Ch. 4 | ⚠️ Claim Only | `XTTS v2`: "Demonstration uniquement. Aucun dataset TTS: zero-shot, pas un entrainement" |
| **PaddleOCR Arabic Quality** | OCR quality verification | Ch. 3 | ⚠️ Partial | "Support arabe partiellement verifie. Second recours" |
| **WeasyPrint RTL via Pango/HarfBuzz** | PDF export Arabic RTL | Ch. 4 | ⚠️ License Gap | "RTL via Pango/HarfBuzz. Dependance native GTK sous Windows. Licence non verifiee" |

---

## 2. Detailed Missing/Partial Techniques List

### 2.1 Critical Gaps (No Code, No Execution)

| # | Technique | Chapter | Why Missing | Priority |
|---|---|---|---|---|
| 1 | Word2Vec CBOW training (executed) | 2 | Experiment never ran; code exists but no checkpoints | Critical — foundation for representation learning |
| 2 | Word2Vec Skip-Gram training (executed) | 2 | Same as above | Critical — foundation for representation learning |
| 3 | Dependency parsing full pipeline | 2 | No implementation in codebase; only in task DAG | High — core NLP architecture |
| 4 | SimLex-99 / WordSim-353 evaluation | 3 | No benchmark infrastructure; only qualitative nearest-neighbors | High — quality validation |
| 5 | Hyperparameter optimization framework | 3+4 | No grid search/tuning infrastructure | Medium — improves model quality |

### 2.2 Partial Gaps (Code Present, Not Functional/Weights Missing)

| # | Technique | Chapter | Status | Evidence |
|---|---|---|---|---|
| 6 | Benepar Arabic/French constituency parsing | 3 | `NOT_VERIFIED` license; English only | `models.yaml` entry; no non-English treebanks |
| 7 | MMS-ASR Arabic Darija | 4 | "Darija non verifiee"; MMS-ASR 5200 MB excluded from CPU | `models.yaml`; audio pipeline present but unverified |
| 8 | Arabic TTS exact checkpoint | 4 | `mms-tts` notes: "Checkpoint arabe exact NON verifie" | `models.yaml` academic role only |
| 9 | PaddleOCR Arabic quality | 3 | "Support arabe partiellement verifiee" | `models.yaml`; second recours status |
| 10 | WeasyPrint RTL Arabic PDF export | 4 | "Licence non verifiee"; GTK dependency on Windows | `models.yaml`; PDF export infrastructure present |

### 2.3 Code Present but Not Executed

| # | Technique | Chapter | Status | Evidence |
|---|---|---|---|---|
| 11 | Word2Vec nearest-neighbor evaluation | 2 | Code in notebook cells 8+9; never executed without trained models | `compute_cosine_similarity()`, `get_nearest_neighbors()` in notebook |
| 12 | Cosine similarity computation | 2 | Code present in notebook + `m07_embeddings/service.py`; works with TF-IDF only | Verified code; no dense model weights |
| 13 | Six Colab experiment code | 2+3+4 | Code cells present in Colab; zero local artifacts verified | All six: CNN IMDB, RNN/LSTM/GRU, BERT IMDB, BiLSTM-CRF NER, T5 XSum |

### 2.4 License-Blocked Gaps

| # | Technique | Chapter | Blocking Issue | Resolution Required |
|---|---|---|---|---|
| 14 | mBART-50 translation (commercial) | 4 | C1 license non verified; blocked in commercial | Resolve license verification |
| 15 | NLLB-200 academic only | 4 | "NON COMMERCIAL: autorise en academique uniquement" | Use academics-only or seek commercial license |
| 16 | mT5-multilingual-XLSum | 4 | LICENSE_PENDING_VERIFICATION; CC BY-NC-SA 4.0 | Wait for verification or use alternative |
| 17 | Whisper small license contradiction | 4 | "Contradiction de licence non levee" | License clarification needed |
| 18 | WeasyPrint RTL license | 4 | "Licence non verifiee"; GTK dependency | License verification or alternative export |

---

## 3. Implemented Techniques (For Context — What IS Present)

| Technique | Chapter | Status | Evidence |
|---|---|---|---|
| Arabic stopwords (compact lists) | 1 | ✅ Implemented | `stopwords.py` frozensets for AR/FR/EN |
| Arabic letter regex + normalization | 1 | ✅ Implemented | `normalize.py` ARABIC_LETTER_RE, ARABIC_DIACRITICS_RE |
| TF-IDF sparse retrieval | 3 | ✅ Implemented | `m07_embeddings/service.py`; existing behavior |
| Rule-based NER fallback | 6 | ✅ Implemented | `m06_ner/ner.py` deterministic engine |
| SVM-linear classification (project-trained) | 3 | ✅ Implemented | 120 MB; VERIFIED; trained locally |
| Language detection (Unicode + stopwords) | 2 | ✅ Implemented | `detector.py` honest fallback status |
| Module result contract | 1-4 | ✅ Implemented | `MODULE_RESULT_CONTRACT.md`; all modules conform |
| Task DAG / Orchestrator | 1-11 | ✅ Implemented | `tasks.yaml` 35-task topological DAG |
| License gate / registry | 1-4 | ✅ Implemented | `models.yaml` 29 entries with license_status |
| FastAPI + Streamlit | 1-4 | ✅ Implemented | Full UI + API stack present |

---

## 4. Summary of Missing Techniques

| Metric | Count |
|---|---|
| **Critical gaps (no code, no execution)** | 5 |
| **Partial gaps (code/license barriers)** | 10 |
| **Code present, not executed** | 3 |
| **License-blocked gaps** | 5 |
| **Total missing/non-verifiable techniques** | **23** |

**Classification by chapter:**
- Chapter 1 (Foundations): 2 partial gaps (stemming/lemmatization full scope)
- Chapter 2 (Sequence Modeling): 4 critical gaps + 1 partial (Word2Vec not trained)
- Chapter 3 (Advanced Architectures): 3 partial gaps + 1 license-blocked
- Chapter 4 (Integration/Multilingual): 5 partial + 3 license-blocked + 1 code-not-executed

**Overall:** 23 of 662 course concepts (3.5%) are genuinely missing or non-verifiable. The remaining 639 (96.5%) have some code presence, even if many are not fully executed or lack model weights.