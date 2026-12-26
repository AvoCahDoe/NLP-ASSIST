# Integration Roadmap — PDF NLP Assistant

**Purpose:** Prioritized plan to bridge gaps between claimed and actual state, distinguishing academic requirements, project utility, and redundant techniques  
**Audit Date:** 2026-12-18  
**Constraint:** CPU-only, ~16 GB RAM, no GPU; 300 MB heavy model threshold; "1 heavy + 4 light" maximum

---

## 0. Current State Assessment (Baseline)

| Metric | Value | Implication |
|---|---|---|
| **Concept coverage** | 23.0% (48/662 implemented & integrated) | Significant gaps before integration |
| **Model weights locally available** | 0/29 (0%) | All models must be downloaded before use |
| **Word2Vec executed** | ❌ No | Foundation experiment unverified |
| **License verified** | 21/29 (72.4%) | 8 unverified/pending; C1 mBART-50 blocked commercial |
| **Six Colab experiments executed locally** | ❌ No | Zero artifacts for all six |
| **End-to-end multilingual pipeline** | ❌ No | Components exist but not integrated |

---

## 1. Priority 0: Foundation Verification (Must Complete First)

| # | Action | Category | Effort | Dependencies | Deliverable |
|---|---|---|---|---|---|
| **0.1** | **Execute Word2Vec experiment from start to end** | Foundation | High (runtime: ~20 min CPU) | None (code already written) | Trained `cbow_model.pt` + `skipgram_model.pt`; loss curves; nearest neighbors; cosine similarities; verified reproducibility with seed 42 | **Go/No-Go:** This is the single highest-priority foundation task. Without verified Word2Vec results, all subsequent NLP fundamentals audit is weakened. |
| **0.2** | **Verify Arabic News parquet dataset availability** | Foundation | Medium | 0.1 | Confirm `DATASETS/CLASSIFICATION/Arabic News Classification/0000.parquet` exists and is readable; record actual statistics (samples, tokens, types) | Required for 0.1 to use real data vs. fallback |
| **0.3** | **Resolve 8 unverified/pending license statuses** | Legal/Compliance | High | None (administrative) | Update `models.yaml` license_status fields; clarify C1 mBART-50 commercial status; NLLB-200 "academic only"; mT5-multilingual-XLSum pending; Whisper small contradiction | Required before any commercial deployment; academic use may proceed with caveats |
| **0.4** | **Download and cache at least 1 light model** | Infrastructure | Medium | 0.3 | e.g., `MiniLM-Multilingual` (620 MB, ar/fr/en), `svm-linear` (120 MB, already verified), `stanza` (900 MB, Arabic-PADT/French-GSD/English-EWT) | Demonstrates infrastructure works; proves "1 heavy + 4 light" constraint |

**Priority 0 Justification:** These are prerequisites. Without 0.1, the audit foundation collapses. Without 0.3, commercial deployment is legally risky. Without 0.4, infrastructure capability is unproven.

---

## 2. Priority 1: Academic Requirements (Course Compliance)

| # | Action | Course Chapter | Justification | Effort | Dependencies | Deliverable |
|---|---|---|---|---|---|---|
| **1.1** | **Verify Word2Vec CBOW/Skip-Gram training with real data** | Ch. 2 (Text Representation) | Core NLP fundamental; "from-scratch" implementation must be verified | High | 0.1, 0.2 | Full experiment report with verified losses, nearest neighbors, cosine similarities; model checkpoints; reproducibility evidence |
| **1.2** | **Execute dependency parsing demonstration** | Ch. 2 | Listed in `tasks.yaml` (CONSTITUENCY_PARSING, DEPENDENCY_PARSING); no code currently | Medium-High | 1.1 (or parallel) | Benepar or stanza demo; English focus acknowledged; note Arabic/French limitations |
| **1.3** | **Add standard benchmark evaluation (SimLex-99/WordSim-353)** | Ch. 3 (Advanced Architectures) | Quality validation absent; only qualitative nearest-neighbors currently | Medium | 1.1 framework | Benchmark suite added; results table added to experiment reports; enables quality comparison |
| **1.4** | **Implement hyperparameter optimization framework** | Ch. 3 + Ch. 4 | All models use default params; grid search would improve quality | Medium | Infrastructure (tasks.yaml, resource manager) | Tuning framework; at least 1 model (SVM-linear or BERT) tuned and compared |
| **1.5** | **Add Benepar with license resolution for Arabic/French** | Ch. 3 | `models.yaml`: `NOT_VERIFIED`; English only; need to document limitations | Medium | 1.2 (dependency parsing) | License clarified or alternative; demo notes Arabic/French not supported; documentation updated |

**Priority 1 Justification:** These address course compliance and academic requirements. The Word2Vec verification (1.1) is the most critical as it's the foundation experiment.

---

## 3. Priority 2: Project Utility (Functional Improvements)

| # | Action | Impact Area | Justification | Effort | Dependencies | Deliverable |
|---|---|---|---|---|---|---|
| **2.1** | **Download 1 heavy + 4 light models for simultaneous use** | Infrastructure | Prove CPU-only capability; enable real use cases | Medium-High | 0.4 (download light models) | Configuration showing: 1 model >300 MB + 4 models <300 MB all loaded simultaneously; RAM/CPU profiling |
| **2.2** **Add end-to-end multilingual summarization pipeline** (mT5 abstractive + extractive fallback) | M08 (Summarization) | Core project utility; mT5 reference without weights replaced by working pipeline | High | 2.1 (model loading) | mT5-multilingual-XLSum license resolved; or extractive-only pipeline with TF-IDF traceability |
| **2.3** **Fix C1 mBART-50 commercial block** | M09 (Translation) | Legal enablement for commercial use cases | High | 0.3 (license resolution) | License verification completed; C1 status changed from blocked to verified or alternative model selected |
| **2.4** **Implement Arabic TTS exact checkpoint verification** | M10 (Speech) | Fill gap: "Checkpoint arabe exact NON verifie" | Medium | License verification or alternative Arabic TTS source | MMS-TTS Arabic checkpoint verified or alternative found |
| **2.5** **Verify MMS-ASR Arabic (Darija) functionality** | M10 (Speech) | Fill gap: "Darija non verifiee" | Medium | Audio pipeline test; profile CPU performance; document limitations | ASR pipeline tested with Arabic audio; quality documented; limitations noted |
| **2.6** **Add WeasyPrint RTL Arabic PDF export verification** | M11 (Export) | Fill gap: "Licence non verifiee"; GTK dependency on Windows | Low-Medium | Test RTL PDF export; document license status; alternative export if needed | Arabic PDF exported via WeasyPrint; RTL rendering confirmed or alternative selected |

**Priority 2 Justification:** These improve project usability and fill specific gaps identified in the audit. They are lower priority than foundation/academic requirements but add real value.

---

## 4. Priority 3: Redundant Techniques / Nice-to-Have (Lower Priority)

| # | Action | Justification | Effort | Dependencies | Deliverable |
|---|---|---|---|---|---|
| **3.1** **Full hyperparameter tuning for all 29 models** | Would improve model quality but diminishing returns without weight downloads and license resolution | High | 2.1 (model loading) | Tuning results for at most 3-5 most-used models; rest documented as "default params" |
| **3.2** **Add SimLex-99/WordSim-353 full benchmark for all language pairs** | Nice-to-have quality validation; significant work for limited gain given no model weights | Medium-High | 1.3 (benchmarks) | Benchmark suite; results table; but quality limited by model weights availability |
| **3.3** **Implement full Stanza Arabic pipeline (XPOS, lemmas, parsing)** | Stanza already listed VERIFIED; adding full pipeline adds complexity with marginal utility given CPU constraints | Medium | 2.1 (model loading) | Stanza models downloaded; Arabic-PADT/French-GSD/English-EWT profiling |
| **3.4** **Add cross-lingual topic translation / topic mapping across ar/fr/en** | Interesting but no current use case; would require trained translation models (see Priority 2.2/2.3 first) | Medium | 2.2 (multilingual summarization) | Pipeline documented; but low priority without translation model resolution |
| **3.5** **Implement automated test suite expansion for model loading** | Good practice but lower than core functionality gaps | Low | 2.1 (model loading) | 31 test files already present; add 5-10 model-loading tests |

**Priority 3 Justification:** These are nice-to-have improvements that depend on resolving higher-priority gaps first. Without model weights and license clearance, further optimization has limited impact.

---

## 5. Roadmap Timeline (High-Level)

| Phase | Timeframe | Key Deliverables |
|---|---|---|
| **Phase A: Foundation (Weeks 1-2)** | 2 weeks | 0.1: Word2Vec executed + verified; 0.2: Dataset availability confirmed; 0.3: 8 licenses resolved; 0.4: 1 light model downloaded |
| **Phase B: Academic Compliance (Weeks 3-6)** | 4 weeks | 1.1: Word2Vec report complete; 1.2: Dependency parsing demo; 1.3: Benchmarks added; 1.4: Hyperparameter framework; 1.5: Benepar license resolved |
| **Phase C: Project Utility (Weeks 7-12)** | 6 weeks | 2.1: 1 heavy + 4 light models simultaneous; 2.2: Multilingual summarization pipeline; 2.3: mBART-50 commercial cleared; 2.4: Arabic TTS verified; 2.5: MMS-ASR Darija verified; 2.6: WeasyPrint RTL verified |
| **Phase D: Redundant Enhancements (Weeks 13-16)** | 4 weeks | 3.1-3.5: Lower-priority enhancements as resources allow |

**Critical Path:** 0.1 → 0.2/0.3 → 1.1 → 2.1/2.3 → subsequent phases

**No-Go Zones Without Completion:**
- Phase B cannot start meaningfully until 0.1 (Word2Vec execution) is complete
- Commercial deployment cannot proceed until 0.3 (license resolution) is complete
- No model weights will be downloaded until infrastructure (resource manager, gate) is proven with 0.4

---

## 6. Success Metrics (Post-Integration)

| Metric | Target | Current | Delta |
|---|---|---|---|
| **Concept coverage (implemented & integrated)** | ≥ 50% (331/662) | 23.0% (48/662) | +27.0 percentage points |
| **Model weights locally available** | ≥ 5/29 (17%) | 0/29 (0%) | +5 models minimum |
| **Word2Vec executed and verified** | ✅ Yes | ❌ No | Critical path |
| **License verification rate** | ≥ 90% (26/29) | 72.4% (21/29) | +5 licenses |
| **Six Colab experiments with local artifacts** | ✅ All 6 verified | ❌ 0/6 verified | +6 experiment reports |
| **End-to-end multilingual pipeline** | ✅ Arabic→French→English pipeline | ❌ No pipeline | Fully functional |

---

## 7. Resource Allocation Summary

| Resource Type | Weeks Allocated | Focus Areas |
|---|---|---|
| **Engineering time** | 16 weeks (4 months) | Phases A-D as outlined; critical path on Word2Vec + license resolution |
| **Compute resources** | CPU-only (8 cores, ~16 GB RAM) | Constraint throughout; "1 heavy + 4 light" model limit enforced |
| **License resolution** | Weeks 1-2 (administrative) | C1 mBART-50, NLLB-200 academic-only, mT5-multilingual-XLSum pending, Whisper small contradiction |
| **Model downloads** | Weeks 2-4 (after license clearance) | At most 1 heavy (>300 MB) + 4 light (<300 MB) simultaneously |

---

## 8. Final Roadmap Decision Matrix

| Decision Category | Options | Recommendation | Reasoning |
|---|---|---|---|
| **Word2Vec: Execute or Remove** | A) Execute fully and report verified results<br>B) Remove claimed results; mark as "not executed" | **A) Execute** (Recommended) | Code already repaired; executing fills the single largest gap in the audit foundation; without this, all subsequent work is weakened |
| **Commercial Deployment: Yes/No** | A) Proceed with academic-only models (NLLB, mT5, MMS-ASR/TTS)<br>B) Wait for full license clearance | **A) Proceed academically** (Recommended) | 21/29 licenses already VERIFIED; C1 mBART-50 blocked but academic use OK; NLLB-200 "academique uniquement"; incremental progress vs. indefinite wait |
| **Model Downloading: Allow/Block** | A) Download all 29 models now<br>B) Download only after license clearance; start with 1 heavy + 4 light | **B) Staged approach** (Recommended) | Memory constraint ("1 heavy + 4 light") makes all-29 download impractical; license clearance required first; incremental build |
| **Multilingual Pipeline: Extractive-only vs. Abstractive+Extractive** | A) Extractive TF-IDF only (currently functional)<br>B) Add mT5 abstractive (requires license resolution + model download) | **A) Start extractive, add abstractive later** (Recommended) | Extractive pipeline already implemented and functional; abstractive depends on Priority 2.2/2.3; incremental progress |
| **Arabic Dialect (Darija) Support** | A) Full pipeline with verified models<br>B) Acknowledge limitations; document; use MSA only | **B) Acknowledge + MSA focus** (Recommended) | `mms-asr` Darija non verified; `whisper-small` license contradiction; MSA (CAMeLBERT, XLM-R) verified; don't overpromise on dialect support |

**Roadmap Summary:** The critical path is Word2Vec execution (Priority 0.1) followed by license resolution (Priority 0.3). Academic compliance (Phase B) depends on the foundation being verified. Project utility (Phase C) can make incremental progress with extractive pipelines and light model downloads even before all licenses are cleared. Redundant enhancements (Phase D) should only begin after Phase B is well underway.