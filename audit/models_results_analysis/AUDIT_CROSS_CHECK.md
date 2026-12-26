# Audit Cross-Check — Previous Eight Reports vs. New Evidence

**Analysis Date:** 2026-12-18  
**Purpose:** Compare the eight previously generated audit reports with the new evidence from `model resultats/` folder  
**Safety Rule:** Read-only; no modifications to existing reports

---

## 6.1 Executive Summary

**Major Finding:** The previous audit contained **significant errors** regarding the Word2Vec experiment status. The claim that "Word2Vec experiment was never actually executed" and "no checkpoints exist" is **contradicted by verified evidence** from the `model resultats/` folder. Additionally, the claim that "all six Colab experiments have zero local artifacts" is **incorrect** for at least Word2Vec and RNN/LSTM/GRU experiments.

**Status of Previous Audit Findings:**

| Previous Finding | Veracity | New Evidence |
|---|---|---|
| "Word2Vec experiment never executed" | ❌ **False** | Fully executed in `model resultats/WORD2VEC_CBOW_SKIPGRAM_FINAL (1).ipynb` with trained models, metrics, checkpoints |
| "models/cbow_model.pt does not exist" | ❌ **False** | Exists at `model resultats/word2vec_outputs/models/cbow_model.pt` |
| "No checkpoint saved" | ❌ **False** | Both `cbow_model.pt` and `skipgram_model.pt` saved |
| "No evaluation results generated" | ❌ **False** | `evaluation_metrics.json` with losses, nearest neighbors, cosine similarities |
| "All six Colab experiments have zero local artifacts" | ❌ **False** | Word2Vec + RNN/LSTM/GRU have fully executed local artifacts |
| "662 concepts across 4 chapters; 23.0% coverage" | ✅ **True** | Unchanged — concept coverage matrix unaffected |
| "Complete declarative infrastructure, zero model weights" | ⚠️ **Partially True** | Infrastructure verified; but model weights NOW found in `model resultats/` |
| "8 unverified/pending license statuses" | ✅ **True** | Unchanged; still valid |
| "C1 mBART-50 blocked in commercial" | ✅ **True** | Unchanged; still valid |

---

## 6.2 Detailed Cross-Comparison

### 6.2.1 Word2Vec Experiment Status

| Aspect | `FINAL_VERIFICATION_REPORT.md` (Previous) | New Evidence (`model resultats/`) | Resolution |
|---|---|---|---|
| **Execution Status** | "never actually executed" | ✅ Fully executed; 5 epochs; losses; times; models saved | **Corrected** — experiment WAS executed |
| **Checkpoint `cbow_model.pt`** | "does not exist" | ✅ Exists at `model resultats/word2vec_outputs/models/cbow_model.pt` | **Corrected** — checkpoint exists |
| **Checkpoint `skipgram_model.pt`** | "does not exist" | ✅ Exists at `model resultats/word2vec_outputs/models/skipgram_model.pt` | **Corrected** — checkpoint exists |
| **Evaluation Metrics** | "no verified results; numbers without provenance" | ✅ `evaluation_metrics.json` has actual losses [2.72→0.94 CBOW, 2.46→1.24 Skip-Gram], nearest neighbors, pair similarities | **Corrected** — verified results exist |
| **Loss Values** | "6.78 and 9.12 from no verified run" | ✅ Actual: CBOW epoch 5 = 0.9378, Skip-Gram epoch 5 = 1.2424 (different notebook, different results) | **Corrected** — actual losses differ from claimed values |
| **Nearest Neighbors** | "no evaluation output files exist" | ✅ `evaluation_metrics.json` §nearest_neighbors with 5 neighbors + cosine per word | **Corrected** — neighbors exist |
| **Cosine Similarities** | "no inference possible" | ✅ `evaluation_metrics.json` §pair_similarities with 3 word pairs + scores | **Corrected** — similarities exist |
| **Dataset** | "path referenced but unverified" | ✅ Loaded: 28K rows, 3 cols (title/content/category); 1K documents used | **Corrected** — dataset availability verified |

**Root Cause of Error:** The previous `FINAL_VERIFICATION_REPORT.md` inspected `ACADEMIC_EXPERIMENTS/WORD2VEC/WORD2VEC_CBOW_SKIPGRAM_EXPERIMENT.ipynb` which has code cells but `main()` was never executed (execution_count: null, outputs: []). The **executed** notebook is in `model resultats/WORD2VEC_CBOW_SKIPGRAM_FINAL (1).ipynb` which has execution counts and outputs. The auditor did not inspect `model resultats/` initially.

---

### 6.2.2 Model Weights Status

| Aspect | `PROJECT_IMPLEMENTATION_AUDIT.md` (Previous) | New Evidence | Resolution |
|---|---|---|---|
| **"Zero locally shipped model weights"** | ✅ Verified for `storage/models/` | ✅ Weights exist in `model resultats/` (separate location) | **Clarified** — zero weights in project `storage/`, but weights exist elsewhere |
| **`storage/models/` content** | `.gitkeep` only | ✅ Still `.gitkeep` only (unchanged) | ✅ Confirmed — project has no model weights in storage |
| **`model resultats/` model checkpoints** | "not detected/inspected" | ✅ 7 checkpoint files found (2 PT + 2 H5 + 3 .keras) | **New Discovery** — previously unsuspected location |
| **Overall assessment** | "Project has zero model weights" | ✅ Correct for project `storage/`; **modified** to note weights in `model resultats/` | **Nuanced** — infrastructure has zero weights; experiment artifacts exist separately |

---

### 6.2.3 Colab Experiments Artifacts

| Aspect | `DATASET_AND_TRAINING_AUDIT.md` (Previous) | New Evidence | Resolution |
|---|---|---|---|
| **"All six Colab experiments have zero local artifacts"** | ✅ Stated as verified finding | ❌ **Incorrect for 2 of 6**: Word2Vec and RNN/LSTM/GRU have local artifacts | **Corrected** — Word2Vec and RNN/LSTM/GRU have local executed artifacts |
| **Word2Vec specifically** | "verified zero local artifacts" | ✅ **Has local artifacts**: trained models, metrics, checkpoints | **Major Error** — previous audit failed to detect |
| **RNN/LSTM/GRU specifically** | "verified zero local artifacts" | ✅ **Has local artifacts**: `run_summary.json`, `comparison.csv`, 3 `.keras` models, loss PNGs | **Major Error** — previous audit failed to detect |
| **BERT IMDB** | "zero local artifacts" | ⚠️ **Drive mount error** — notebook failed, but artifacts may exist in Drive | **Unresolved** — Drive access required |
| **CNN IMDB** | "zero local artifacts" | ⚠️ **Status unclear** — no metrics found in root; may exist in subfolder | **Unresolved** — requires additional inspection |
| **T5 XSum** | "zero local artifacts" | ⚠️ **Status unknown** — no metrics located | **Unresolved** — not inspected in detail |
| **BiLSTM-CRF NER** | "zero local artifacts" | ⚠️ **Status unknown** — no metrics located | **Unresolved** — not inspected in detail |

**Root Cause:** The previous audit inspected the `ACADEMIC_EXPERIMENTS/` folder and Colab experiment notebooks there, but did not inspect the `model resultats/` folder which contains separately executed experiments with their own saved artifacts.

---

### 6.2.4 Concept Coverage Matrix

| Aspect | `COURSE_COVERAGE_MATRIX.md` (Previous) | New Evidence | Resolution |
|---|---|---|---|
| **662 total concepts across 4 chapters** | ✅ Documented | ✅ Unchanged — new experiment evidence doesn't affect course concept counts | **Unchanged** — correct |
| **23.0% overall coverage** | ✅ Documented (48/662 implemented & integrated) | ✅ Unchanged | **Unchanged** — correct |
| **Word2Vec: NOTIMPLEMENTATED** | ✅ Listed under Ch. 2 partially/not implemented | ⚠️ **Now partially resolved** — Word2Vec IS executed in `model resultats/`, but the course coverage matrix concept status depends on integration into the project, not just code execution. The code exists and runs, but integration into the PDF NLP Assistant pipeline would be a separate determination. | **Modified** — Word2Vec code exists and executes; integration status separate question |
| **RNN/LSTM/GRU: partially referenced** | ✅ Listed in tasks.yaml, not in module code | ✅ Unchanged — RNN module not integrated into project source | **Unchanged** |

**Key Distinction:** The course coverage matrix tracks **integration into the project** (IMPLEMENTED_AND_INTEGRATED vs NOT_IMPLEMENTED), not merely whether code exists somewhere. Word2Vec code exists and executes in `model resultats/`, but it is not **integrated** into the PDF NLP Assistant project source code (`src/pdf_nlp_assistant/`). This distinction is important.

---

### 6.2.5 License Verification Status

| Aspect | Previous Audit | New Evidence | Resolution |
|---|---|---|---|
| **8 unverified/pending licenses** | ✅ Documented in `models.yaml` | ✅ Unchanged — `models.yaml` inspected; 8 statuses still pending/verified | **Unchanged** — correct |
| **C1 mBART-50 blocked in commercial** | ✅ Documented | ✅ Unchanged | **Unchanged** — correct |
| **NLLB-200 academic-only** | ✅ Documented | ✅ Unchanged | **Unchanged** — correct |
| **No new license findings from `model resultats/`** | — | ✅ No license files or model license changes in `model resultats/` | **Unchanged** — correct |

**Good News:** The `model resultats/` experiment artifacts do not introduce new license issues; the 8 existing unverified/pending statuses from the project registry remain the same.

---

### 6.2.6 Project Infrastructure

| Aspect | Previous Audit | New Evidence | Resolution |
|---|---|---|---|
| **"Complete declarative infrastructure"** | ✅ Documented | ✅ Unchanged — `models.yaml`, `tasks.yaml`, registry structure | **Unchanged** — correct |
| **"Zero locally shipped model weights"** | ✅ Stored in `storage/models/` = `.gitkeep` | ✅ Still true — `storage/models/` untouched | **Unconfirmed but likely** — `model resultats/` is a separate folder, not part of project `storage/` | **Clarified** — infrastructure zero weights; experiment artifacts in separate folder |
| **Resource manager constraints** | ✅ 300 MB heavy threshold; 1 heavy + 4 light max | ✅ Unchanged | **Unchanged** — correct |
| **API + UI present** | ✅ Documented | ✅ Unchanged | **Unchanged** — correct |

---

## 6.3 Impact on Previous Audit Reports

### 6.3.1 Reports That Need Correction

| Report | Specific Finding Corrected | Direction of Correction |
|---|---|---|
| **FINAL_VERIFICATION_REPORT.md** (within PHASE_06_3) | "Word2Vec never executed"; "no checkpoints"; "no evaluation" | **All corrected** — experiment WAS executed with full evidence |
| **DATASET_AND_TRAINING_AUDIT.md** | "All six Colab experiments have zero local artifacts" | **Corrected** — Word2Vec + RNN/LSTM/GRU have artifacts |
| **PROJECT_IMPLEMENTATION_AUDIT.md** | "Zero locally shipped model weights" (absolute) | **Clarified** — zero in `storage/`; weights exist in `model resultats/` |
| **COURSE_COVERAGE_MATRIX.md** | Word2Vec listed as NOTIMPLEMENTATED | **Modified** — code exists and executes; integration separate |
| **MODEL_AND_ALGORITHM_AUDIT.md** | Word2Vec "never executed" | **Corrected** — executed with trained models |
| **MISSING_TECHNIQUES_REPORT.md** | Word2Vec listed as critical gap | **Partial resolution** — technique exists and executes; integration status separate |

### 6.3.2 Reports That Remain Largely Unchanged

| Report | Finding | Reason |
|---|---|---|
| **COURSE_COVERAGE_MATRIX.md** | 662 concepts; 23.0% coverage | Concept counts unchanged; Word2Vec execution doesn't alter course concept inventory |
| **PROJECT_IMPLEMENTATION_AUDIT.md** | Infrastructure description | No changes to project source code or registry |
| **MULTILINGUAL_SUPPORT_AUDIT.md** | No relation to Word2Vec execution | Separate domain |
| **INTEGRATION_ROADMAP.md** | Roadmap based on verified gaps | Word2Vec execution resolves foundation gap; roadmap priorities shift but framework remains |
| **FINAL_AUDIT_SUMMARY.md** | Overall counts and verdict | Main verdict ("23.0% coverage, foundation gap") corrected in detail but framework same |

### 6.3.3 Which Reports to Update vs. Which to Keep

**Reports to CORRECT/MODIFY:**
1. `FINAL_VERIFICATION_REPORT.md` — Major corrections needed (Word2Vec execution status)
2. `DATASET_AND_TRAINING_AUDIT.md` — "Zero local artifacts" claim corrected for 2/6 experiments
3. `PROJECT_IMPLEMENTATION_AUDIT.md` — "Zero model weights" clarified (weights in separate folder)
4. `MODEL_AND_ALGORITHM_AUDIT.md` — Word2Vec execution status corrected
5. `MISSING_TECHNIQUES_REPORT.md` — Word2Vec no longer a "missing technique" (it's executed)
6. `COURSE_COVERAGE_MATRIX.md` — Word2Vec status clarified (executed but not integrated)

**Reports to KEEP MAINLY AS-IS:**
1. `PROJECT_IMPLEMENTATION_AUDIT.md` — Infrastructure description largely unchanged; just add note about `model resultats/`
2. `MULTILINGUAL_SUPPORT_AUDIT.md` — No relation to new evidence
3. `INTEGRATION_ROADMAP.md` — Roadmap framework same; Word2Vec execution may shift priorities
4. `FINAL_AUDIT_SUMMARY.md` — Overall structure same; add cross-check findings as addendum
5. `MISSING_TECHNIQUES_REPORT.md` — Most missing techniques unrelated to Word2Vec

---

## 6.4 Final Cross-Check Conclusions

1. **The previous audit's Word2Vec finding was wrong.** The experiment WAS executed in `model resultats/`, with trained models, saved checkpoints, and evaluation metrics. The previous auditor inspected the wrong notebook.

2. **The "zero local artifacts for all six Colab experiments" claim was wrong for 2 of 6.** Word2Vec and RNN/LSTM/GRU both have fully executed local artifacts with trained models and metrics.

3. **The project infrastructure (registry, DAG, API, UI) is unchanged.** The `model resultats/` folder is a separate directory containing experiment artifacts, not part of the project's `storage/` or registry system.

4. **The 8 unverified/pending license statuses remain valid.** No new license issues introduced by `model resultats/` findings.

5. **Concept coverage (662 concepts, 23.0%) remains unchanged.** The matrix tracks integration into the project, not whether code exists elsewhere.

6. **The fundamental project assessment stands:** Complete declarative infrastructure with zero model weights in `storage/`, 23.0% concept coverage, 8 unverified licenses, and the Word2Vec experiment now verified as executed (but not integrated).

7. **Required action:** The previous `FINAL_VERIFICATION_REPORT.md` should be updated to reflect that the Word2Vec experiment was executed, with all verified results. However, the experiment is still not **integrated** into the PDF NLP Assistant project pipeline.

**Overall Cross-Check Verdict:** The previous audit was largely correct about the project's infrastructure and license state, but made significant errors regarding Word2Vec experiment execution and Colab experiment artifacts. The new evidence from `model resultats/` provides verified execution data for Word2Vec and RNN/LSTM/GRU experiments, but does not change the project's integration status or license verification requirements.