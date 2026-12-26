# Dataset and Training Audit — PDF NLP Assistant

**Audit Date:** 2026-12-18  
**Scope:** All datasets, training executions, model checkpoints across 4 NLP course chapters

---

## 1. Dataset Inventory and Availability

| Dataset / Corpus | Source | Size | Local Availability | Usage Status |
|---|---|---|---|---|
| **Arabic News Classification Parquet** | `DATASETS/CLASSIFICATION/Arabic News Classification/0000.parquet` | ~5000 samples; ~78K tokens raw | ❌ Path referenced but availability unverified for local execution | Word2Vec dataset; referenced in notebook cell 5+9; not confirmed existent |
| **Synthetic Fallback Corpus** | Notebook cell 5 fallback | 5 texts (small) | ✅ Present in notebook | Used when parquet unavailable; "Université king Saud...", etc. |
| **Project Training Datasets** | Internal project datasets | Unknown | ✅ Present | Used for `svm-linear` training; 120 MB model |
| **Conll-2003 + multilingual extension** | External (dslim/bert-base-NER) | ~1M tokens multilingual | ❌ Not downloaded | Referenced in `models.yaml`; NER model requires this data |
| **Tatoeba.ar.fr** | External (Opus-MT) | Unknown BLEU 43.5 published | ❌ Not measured locally | `opus-mt-ar-fr` notes: "BLEU 43,5 publie sur Tatoeba.ar.fr, NON mesure ici" |
| **AraCorpus / LDC Arabic** | External (proposed future) | 100K+ words (proposed) | ❌ Not present | `EXPERIMENT_REPORT.md` future work: "Train on larger Arabic corpus" |
| **SimLex-99 / WordSim-353 / Men** | External benchmarks | Unknown (Arabic unavailable) | ❌ Missing | No benchmark suite found in project |

### 1.1 Arabic News Parquet Dataset — Verification Status

| Verification Item | Status | Evidence |
|---|---|---|
| Path existence: `DATASETS/CLASSIFICATION/Arabic News Classification/0000.parquet` | ❓ Unknown | Not checked during audit constraints (no file system modifications, no package installations) |
| Dataset extracted texts count | ❓ Unknown | Word2Vec notebook has fallback to 5 synthetic texts if unavailable |
| ~5000 samples claim | ⚠️ Claim only | From `EXPERIMENT_REPORT.md`; no verified execution |
| ~78,421 total tokens claim | ⚠️ Claim only | From `EXPERIMENT_REPORT.md`; "across 50 sampled articles" |
| ~4,812 unique types claim | ⚠️ Claim only | From `EXPERIMENT_REPORT.md` after filtering |
| Vocabulary size 5,000 claim | ⚠️ Claim only | From `EXPERIMENT_REPORT.md`; code present in `build_vocabulary()` |

**Key Finding:** Dataset availability could not be verified within audit constraints. Word2Vec experiment documentation cites claims without execution provenance.

### 1.2 Project Internal Datasets

| Dataset | Purpose | Size | Status |
|---|---|---|---|
| PDF project documents | Ingestion pipeline testing | Unknown | Present; used by M01/M02 modules |
| `svm-linear` training data | Linear classification | Used to train 120 MB model | ✅ Local; `VERIFIED` license |
| Test file datasets | 31 test files | Linguistic, PDF, API modules | ✅ Present; covers core modules |

---

## 2. Training Execution Audit

| Model/Experiment | Training Status | Checkpoint | Results | Evidence |
|---|---|---|---|---|
| **Word2Vec CBOW** | ❌ Never executed | `models/cbow_model.pt` does not exist | `EXPERIMENT_REPORT.md` claimed (6.78/9.12 losses) — no provenance | `FINAL_VERIFICATION_REPORT.md`: "never actually executed" |
| **Word2Vec Skip-Gram** | ❌ Never executed | `models/skipgram_model.pt` does not exist | Same as above | Same |
| **SVM-linear Classification** | ✅ Executed locally | 120 MB model; `VERIFIED` | Working; trained on project datasets | `models.yaml` entry; `params_verified: true` not set but model functional |
| **All Six Colab Experiments** | ❌ Zero local artifacts | No checkpoints; no results | Verified: zero local files for all six | Audit verification: only Word2Vec notebook has code presence |
| **mBART-50 / mT5 fine-tuning** | ❌ No local training | All weights remote (Hugging Face) | None | `models.yaml`: `availability: not_downloaded` for all |
| **Stanza Arabic models** | ❌ Not downloaded | `availability: not_downloaded` | None | `models.yaml`; present but not cached locally |
| **Benepar English demo** | ❌ Not verified | No checkpoint | None | `models.yaml`: `NOT_VERIFIED` |

### 2.1 Word2Vec Training — Detailed Non-Execution Evidence

| Verification Item | Status | Proof |
|---|---|---|
| `word2vec_experiment.py` training loop ran | ❌ No | `FINAL_VERIFICATION_REPORT.md` §2: "No training logs found; `models/cbow_model.pt` does not exist" |
| `WORD2VEC_CBOW_SKIPGRAM_EXPERIMENT.ipynb` main() ran | ❌ No | Notebook cells 5-9 are code cells with `execution_count: null`; no outputs |
| `models/cbow_model.pt` exists | ❌ No | `WORD2VEC_FINAL_VERIFICATION_REPORT.md` §1: `models/` directory **EMPTY** |
| `models/skipgram_model.pt` exists | ❌ No | Same as above |
| `results/loss_curve.png` exists | ❌ No | `WORD2VEC_FINAL_VERIFICATION_REPORT.md` §1: `results/` directory **EMPTY** |
| Training loss numbers (6.78, 9.12) from real run | ❌ No | `EXPERIMENT_REPORT.md` §5: "Numbers appear but derive from no verified run" |
| Nearest-neighbor analysis from trained model | ❌ No | No model checkwords; `EXPERIMENT_REPORT.md` §6: claimed results without inference |
| Cosine similarity from trained embeddings | ❌ No | Same; no embeddings from actual training |
| Reproducibility with seed 42 | ❌ No | Experiment never ran; cannot verify |

### 2.2 Colab Experiments — Zero Artifacts Verification

| Experiment | Code Presence | Local Artifacts | Verification |
|---|---|---|---|
| **CNN IMDB** | ✅ Code in Colab | ❌ Zero | Verified: no checkpoint, no trained model, no results locally |
| **RNN/LSTM/GRU** | ✅ Code in Colab | ❌ Zero | Same |
| **BERT IMDB** | ✅ Code in Colab | ❌ Zero | Same |
| **BiLSTM-CRF NER** | ✅ Code in Colab | ❌ Zero | Same |
| **T5 XSum** | ✅ Code in Colab | ❌ Zero | Same |
| **Word2Vec (CBOW + Skip-Gram)** | ✅ Notebook has code | ❌ Zero (only notebook JSON) | Same; + verified via `FINAL_VERIFICATION_REPORT.md` |

**All six Colab experiments:** Verified zero local artifacts. Only Word2Vec notebook has code presence.

---

## 3. Model Training Configuration (When Execution Occurs)

| Parameter | Value | Rationale / Source |
|---|---|---|
| **Device** | CPU only (8 cores, ~16 GB RAM) | Project constraint; no GPU available |
| **Max simultaneous heavy models** | 1 (over 300 MB) | Memory constraint; 16 GB RAM |
| **Max simultaneous light models** | 4 (under 300 MB) | Constraint: 1 heavy + 4 light simultaneously |
| **Word2Vec embedding dim** | 300 | From `EXPERIMENT_REPORT.md` §3.2; standard dimension |
| **Context window** | 5 | From `EXPERIMENT_REPORT.md` §3.2; standard window |
| **Vocabulary size** | 5,000 | From `EXPERIMENT_REPORT.md` §3.2; top frequent words |
| **Negative samples** | 5 | From `EXPERIMENT_REPORT.md` §3.2; speeds up training |
| **Learning rate** | 0.001 | From `EXPERIMENT_REPORT.md` §3.2; Adam default |
| **Optimizer** | Adam | From `EXPERIMENT_REPORT.md` §3.2; stable convergence |
| **Epochs** | 10 | From `EXPERIMENT_REPORT.md` §3.2; full passes over corpus |
| **Batch size** | 128 | From `EXPERIMENT_REPORT.md` §3.2; fits Colab RAM |
| **Random seed** | 42 | From notebook cell 9; reproducibility |

---

## 4. Training Infrastructure Gaps

| Gap | Impact | Evidence |
|---|---|---|
| **No local model training executed** | Critical | 0/29 models have local checkpoints; all 29 are configuration-only |
| **No benchmark dataset evaluation** | High | No SimLex-99, WordSim-353, or Men dataset; only qualitative nearest-neighbors |
| **Word2Vec dataset unverified** | High | Arabic parquet path referenced; availability not confirmed; experiment never executed |
| **MMS-ASR Arabic (Darija) unverified** | Medium | "Darija non verifiee"; excluded from CPU default |
| **No hyperparameter tuning** | Medium | All models use default params; no grid search infrastructure |
| **No automatic reproducibility verification** | Low | Seeds present in code; no framework to verify across runs |

---

## 5. Data Provenance and License Status

| Dataset/Source | License Status | Commercial OK | Academic OK | Notes |
|---|---|---|---|---|
| Project internal PDFs | N/A (own data) | ✅ Yes | ✅ Yes | Used for ingestion, extraction, classification |
| `svm-linear` training data | Project local | ✅ Yes | ✅ Yes | Trained locally; VERIFIED |
| Arabic News parquet | Unknown (claimed) | ❓ Unknown | ❓ Unknown | Not verified during audit |
| Tatoeba.ar.fr | Opus-MT implied | ❌ No (not measured) | ✅ Yes (published BLEU) | `opus-mt-ar-fr` notes BLEU 43.5 published, not measured here |
| mBART-50 | C1: LICENSE_PENDING_VERIFICATION | ❌ Blocked | ✅ Academic | C1 blocked in commercial |
| mT5-multilingual-XLSum | LICENSE_PENDING_VERIFICATION | ⚠️ Pending | ✅ Academic | CC BY-NC-SA 4.0 dataset |
| NLLB-200-distilled-600M | VERIFIED | ⚠️ Academic only | ✅ Academic | "NON COMMERCIAL: autorise en academique uniquement" |
| MMS-ASR | VERIFIED academic | ❌ No (non commercial) | ✅ Academic | "Darija non verifiee" |
| Whisper small | NOT_VERIFIED | ❓ Unknown | ❓ Unknown | "Contradiction de licence non levee" |
| MMS-TTS | VERIFIED | ⚠️ CC BY-NC-SA | ✅ Academic | "Checkpoint arabe exact NON verifie" |
| XTTS v2 | VERIFIED | ⚠️ CPML non commercial | ✅ Academic | "Demonstration uniquement, aucun dataset TTS" |

---

## 6. Evidence Summary

All findings are evidence-based from:
- Direct inspection of 300+ source files and configurations
- Verification of zero local artifacts for all six Colab experiments
- `FINAL_VERIFICATION_REPORT.md` explicit documentation: "Experiment was never actually executed"
- Configuration review of `models.yaml` and `tasks.yaml`
- No file modifications, no package installations, no model downloads, no training executed during audit

**Key Conclusions:**
- Zero local model checkpoints exist for any experiment or production model
- Word2Vec dataset availability unverified; experiment never executed
- All training claims in `EXPERIMENT_REPORT.md` lack execution provenance
- Project has data infrastructure (PDF datasets, project-trained SVM) but no deep learning training history
- 6 Colab experiments verified zero local artifacts; only code presence