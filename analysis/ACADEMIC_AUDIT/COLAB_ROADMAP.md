# PDF NLP Assistant — Google Colab Training Roadmap

## Overview
Concrete Colab training schedule for closing the identified gaps in the academic audit of phases 07.1–07.4. All training respects the 16 GB RAM CPU-only constraint; no GPU-dependent Colab notebooks.

---

## Roadmap Structure

| Phase | Focus | Notebook Title | Estimated Duration | Deliverable |
|---|---|---|---|---|
| **P1** | License verification | `01_license_verification.ipynb` | 2-3 hours | Updated models.yaml; compliance report |
| **P2** | Representation family | `02_word2vec_finetuning.ipynb` | 4-5 hours | Word2Vec/CBOW/Skip-Gram embeddings; similarity evaluation |
| **P2** | Sequence labeling | `03_bilstm_crf_ud.ipynb` | 5-6 hours | Bi-LSTM-CRF model; POS/NER evaluation vs. HMM |
| **P3** | Discourse analysis | `04_discourse_analysis.ipynb` | 4-5 hours | Coreference/RST evaluation on hierarchical summaries |
| **P3** | Document pragmatics | `05_admin_doc_classification.ipynb` | 5-6 hours | Administrative PDF field extraction; document type classification |
| **P4** | Minor enhancements | `06_emoji_normalization.ipynb` | 2-3 hours | Emoji-aware preprocessing pipeline |
| **P4** | Abbreviation expansion | `07_abbreviation_gazetteer.ipynb` | 2-3 hours | Expanded abbreviation normalization for ar/fr |
| **P5** | Embedding variants | `08_glove_fasttext_training.ipynb` | 3-4 hours each | GloVe and FastText on project corpora; comparison with MiniLM |

**Total (P1-P3 only)**: ~20-25 hours
**Total (P1-P5)**: ~28-34 hours

---

## P1: License Verification (Immediate — No Colab Training Required)

### Notebook: `01_license_verification.ipynb`
**Objective**: Verify and document licensing for mT5_multilingual_XLSum and MMS-TTS checkpoints.

**Steps**:
1. Fetch model card for `csebuetnlp/mT5_multilingual_XLSum` (Hugging Face)
2. Read license terms: dataset (XL-Sum) is CC BY-NC-SA 4.0; checkpoint licensing separate
3. Fetch model card for `facebook/mms-tts-ara`, `facebook/mms-tts-fra`, `facebook/mms-tts-eng`
4. Record license: CC-BY-NC-4.0 for all three; non-commercial restriction confirmed
5. Update `configs/models.yaml` license_status fields:
   - `mT5_multilingual_XLSum`: `LICENSE_PENDING_VERIFICATION` → either `VERIFIED` or remain with explicit notes
   - `mms-tts-ara/fr/eng`: `LICENSE_PENDING_VERIFICATION` → `VERIFIED` with CC-BY-NC-4.0 note
6. Generate compliance report in `ANALYSIS/ACADEMIC_AUDIT/license_verification_report.md`

**Output**: 
- `ANALYSIS/ACADEMIC_AUDIT/license_verification_report.md`
- Updated models.yaml entries
- No code changes required; purely documentation

**Colab alternative**: This can be done entirely in a local Python environment using `requests` to fetch model cards; no Colab required.

---

## P2: Word2Vec Family Finetuning

### Notebook: `02_word2vec_finetuning.ipynb`
**Objective**: Implement Word2Vec (CBOW, Skip-Gram), train on project corpora, evaluate on semantic similarity.

**Dependencies in Colab**:
```python
!pip install gensim==4.3.0
!pip install numpy
```

**Steps**:
1. Concatenate available local corpora: Arabic News, Multilingual, MIRACL, WikiMatrix, MultiUN (2 shards)
2. Train Word2Vec models:
   - CBOW: `models.Word2Vec(sentences, window=5, min_count=5, workers=3, sg=0)`
   - Skip-Gram: `models.Word2Vec(sentences, window=5, min_count=5, workers=3, sg=1)`
   - Negative Sampling (already in Skip-Gram with negative sampling)
   - Hierarchical Softmax: `models.Word2Vec(sentences, window=5, min_count=5, workers=3, sg=1, hs=1)`
3. For GloVe: use `!pip install glove-py`; train on WIKI 6B subset or fine-tune on project corpora
4. For FastText: `!pip install fasttext`; train supervised or unsupervised on project text
5. Evaluate on:
   - SimLex-99 (or multilingual variant) for ar/fr/en
   - WordSim-353 for ar/fr/en
   
6. Compare with existing MiniLM 384-dim embeddings (Phase 07.1 cosine similarity scores)

**Expected output**:
- `data/word2vec/` directory with three model files (cbow, skip-gram, hs)
- `results/word2vec_similarity.csv`: query word → MiniLM score vs. Word2Vec score vs. human judgment
- `notebook_report.md`: analysis of differences between embedding families

**Time allocation**: 4-5 hours (Colab runtime)

---

## P2: Bi-LSTM-CRF for Sequence Labeling

### Notebook: `03_bilstm_crf_ud.ipynb`
**Objective**: Train Bi-LSTM-CRF on UD POS/NER splits and compare with the existing HMM baseline.

**Dependencies in Colab**:
```python
!pip install torch==2.3.0
!pip install torchtext==0.15.0
!pip install tqdm
```

**Steps**:
1. Load UD treebank splits (Arabic-PADT, French-GSD, English-EWT) from local `DATASETS/pos_tagging/` and `DATASETS/parsing/`
2. For POS tagging:
   - Prepare sequences of (word, upos) pairs from train split
   - Train Bi-LSTM-CRF: `torchcrf.CRF(num_tags)` on top of Bi-LSTM output
   - Evaluate on dev split; compute accuracy, macro-F1
   - Compare with HMM baseline results from Phase 07.1 (UD stats: ar 33.18% NOUN, en 16.90% NOUN, fr 18.82% NOUN)
3. For NER:
   - Load annotated datasets: AdminSet (52,981 tokens), FrenchNER (1,427,194 tokens but heterogeneous licenses)
   - Prepare BIO-tagged sequences
   - Train Bi-LSTM-CRF for NER
   - Evaluate on held-out test split
   - Compare with HMM NER pipeline (10 entity types: PERSON, ORGANIZATION, LOCATION, DATE, TIME, MONEY, PERCENT, PRODUCT, EVENT, MISC)

**Expected output**:
- `models/bilstm_crf_pos/` and `models/bilstm_crf_ner/` directories
- `results/bilstm_crf_evaluation.csv`: language, model, accuracy, F1, vs. HMM baseline
- `notebook_report.md`: qualitative analysis of differences (HMM faster, CRF potentially more accurate but heavier)

**Time allocation**: 5-6 hours (Colab runtime)

**Key comparison metrics**:
| Language | HMM Accuracy | Bi-LSTM-CRF Expected | Delta |
|---|---|---|---|
| Arabic (ar) | Trained on UD Arabic-PADT | Likely similar or slightly better | +1-3% F1 possible |
| French (fr) | Trained on UD French-GSD | Likely similar | +1-2% F1 possible |
| English (en) | Trained on UD English-EWT | Likely similar or better | +2-4% F1 possible (more data) |

---

## P3: Discourse Analysis (Hierarchical Summarization Evaluation)

### Notebook: `04_discourse_analysis.ipynb`
**Objective**: Evaluate the hierarchical summarization strategy (Phase 07.3) at the discourse level — coreference relationships and RST-style structure.

**Dependencies in Colab**:
```python
!pip install transformers==4.41.0
!pip install datasets
!pip install sacrebleu
```

**Steps**:
1. Use the hierarchical summarization pipeline from Phase 07.3 (mT5_multilingual_XLSum)
2. Generate 2-level summaries for test PDF documents:
   - Level 1: Summarize each chunk (900 input tokens max)
   - Level 2: Summarize the chunk summaries
3. For a subset of documents, extract gold-standard coreference chains (manually or with off-the-shelf tool)
4. Compute coreference preservation rate: % of coreferent entity groups preserved in final summary
5. Compare summary quality with and without discourse constraints:
   - ROUGE-1/2/L scores
   - Entity preservation rate
   - Readability assessment (human review, small sample)

**Expected output**:
- `results/discourse_evaluation.csv`: doc_id, language, rouge_1/2/l, coref_preservation, n_levels
- `notebook_report.md`: discourse impact analysis; whether 2-level summarization helps or hurts coherence

**Time allocation**: 4-5 hours (Colab runtime)

---

## P3: Administrative Document Classification

### Notebook: `05_admin_doc_classification.ipynb`
**Objective**: Build a simple text classification pipeline for administrative PDF documents (invoices, contracts, forms) across ar/fr/en.

**Dependencies in Colab**:
```python
!pip sklearn==1.4.0
!pip transformers==4.41.0
!pip datasets
```

**Steps**:
1. Collect/administrative PDF samples (invoices, contracts, forms) in ar/fr/en if available; otherwise use machine-translated samples
2. Extract text via existing PDF pipeline (already in project)
3. Create labeled dataset: document_type → {invoice, contract, form, application, report, other}
4. Train a lightweight classifier:
   - Option A: scikit-learn TF-IDF + LogisticRegression (fast, CPU-friendly)
   - Option B: Fine-tune MiniLM for text classification (384-dim → softmax)
5. Evaluate via 5-fold cross-validation; report macro-F1 per language

**Expected output**:
- `results/admin_classification.csv`: language, model, macro-F1, per-class F1
- `notebook_report.md`: classification report; per-language performance; sample misclassifications

**Time allocation**: 5-6 hours (Colab runtime)

**Note**: This addresses gap #2 in MASTER issues_and_gaps.md ("Pas de classification de type administratif").

---

## P4: Emoji-Aware Preprocessing Enhancement

### Notebook: `06_emoji_normalization.ipynb`
**Objective**: Enhance the existing emoji detection and normalization in M04 tokenize.py.

**Dependencies in Colab**:
```python
!pip emoji==2.2.0
!pip unicode_utils
```

**Steps**:
1. Extend `EMOJI_TOKEN_RE` in `m04_preprocessing/tokenize.py` with additional emoji regex patterns
2. Build emoji-to-text normalization map:
   - `:)`, `:D`, `:(` → `smiling_face`, `beaming_face`, `crying_face`
   - Heart emojis → `heart`
   - Hand gestures → `hand_signal`
3. Evaluate on PDF text extracted from web pages or documents known to contain emojis
4. Measure impact on downstream tasks (classification, sentiment if available)

**Expected output**:
- Enhanced `tokenize.py` with expanded emoji regex and normalization functions
- `results/emoji_evaluation.csv`: text_id, emojis_detected, normalized_form, downstream_impact
- `notebook_report.md`: emoji normalization quality report

**Time allocation**: 2-3 hours (Colab runtime)

---

## P4: Abbreviation Gazetteer Expansion

### Notebook: `07_abbreviation_gazetteer.ipynb`
**Objective**: Expand the existing abbreviation normalization in M04 normalize.py with administrative PDF abbreviation lists.

**Dependencies in Colab**:
```python
!pip regex==2024.8.28  # more powerful than re for Unicode
```

**Steps**:
1. Extract abbreviation patterns from AdminSet-NER and any available government document corpora
2. Build abbreviation gazetteer with:
   - Arabic: "م." (for "مister/sheikh"), "د." (for "دكتور"), "etc." (from French loanword)
   - French: "M.", "Mme", "Mlle", "etc.", "exemple"
   - English: "Mr.", "Mrs.", "Dr.", "etc.", "e.g.", "i.e."
3. Integrate with existing `normalize_abbreviations()` and `expand_abbreviations()` functions
4. Test on PDF text with known abbreviation patterns

**Expected output**:
- Enhanced `normalize.py` with expanded abbreviation dict
- `results/abbreviation_evaluation.csv`: text_id, abbreviations_found, expanded_form, correctness_rate
- `notebook_report.md`: gazetteer quality report

**Time allocation**: 2-3 hours (Colab runtime)

---

## P5: GloVe & FastText Training (Optional, Course Coverage Only)

### Notebook: `08_glove_fasttext_training.ipynb`
**Objective**: Train GloVe and FastText embeddings on project corpora for course concept coverage; compare with existing MiniLM.

**Dependencies in Colab**:
```python
!pip glove-py==3.5.0
!pip fasttext==0.9.2
```

**Steps**:
1. **GloVe**: 
   - Download Wikipedia 6B subset (or train on concatenated local corpora)
   - Use `!pip install glove-py`; train or load pre-trained vectors
   - Extract ar/fr/en dimension subsets (50d, 100d, 200d, 300d)
2. **FastText**:
   - `!pip install fasttext`
   - Train unsupervised on project corpora: `fasttext.bin = fasttext.train_unsupervised(corpus, dim=300, ws=5, epoch=5)`
   - Train supervised if labeled data available
3. **Comparison with MiniLM**:
   - For a set of 100 benchmark words (ar/fr/en), compute cosine similarity between MiniLM 384-dim embeddings and GloVe/FastText 300-dim embeddings (projected or direct)
   - Report correlation coefficients between the two families
   - Identify words where one family significantly outperforms the other

**Expected output**:
- `data/glove/`: GloVe vector files (ar/fr/en subsets)
- `data/fasttext/`: FastText model files
- `results/embedding_comparison.csv`: word, miniLM_384d, glove_300d, fasttext_300d, correlation_note
- `notebook_report.md`: embedding family analysis; when each family is preferable

**Time allocation**: 3-4 hours per embedding type (GloVe + FastText)

**Note**: These are purely for course concept coverage; the project's production embeddings remain MiniLM-based.

---

## Colab Runtime Configuration (All Notebooks)

| Setting | Value | Reason |
|---|---|---|
| **Runtime type** | Python 3 | Compatible with project .venv Python |
| **GPU** | None (CPU only) | 16 GB RAM constraint; all pretrained checkpoints run CPU-only |
| **Torch version** | 2.3.0 | Used in Bi-LSTM-CRF notebook; compatible with all other notebooks |
| **Memory limit** | 16 GB | Enforced by project constraints; Colab auto-terminates if exceeded |
| **Timeout** | 12 hours max per notebook | Prevents Colab from killing long-running jobs; all notebooks designed <6 hrs |
| **Package freezing** | `requirements.txt` per notebook | Ensures reproducibility; packages listed in each notebook header |

---

## Notebook Directory Structure (Post-Roadmap)

```
ANALYSIS/ACADEMIC_AUDIT/
├── COVERAGE_AUDIT.md          ← Main coverage audit (created)
├── GAP_ANALYSIS.md            ← Gap analysis (created)
├── IMPLEMENTATION_MATRIX.json ← Structured classification (created)
├── COLAB_ROADMAP.md           ← This roadmap (created)
├── 01_license_verification.ipynb
├── 02_word2vec_finetuning.ipynb
├── 03_bilstm_crf_ud.ipynb
├── 04_discourse_analysis.ipynb
├── 05_admin_doc_classification.ipynb
├── 06_emoji_normalization.ipynb
├── 07_abbreviation_gazetteer.ipynb
├── 08_glove_fasttext_training.ipynb
├── license_verification_report.md   ← P1 output
├── word2vec_evaluation_report.md    ← P2 output
├── bilstm_crf_evaluation_report.md ← P2 output
├── discourse_evaluation_report.md  ← P3 output
├── admin_classification_report.md  ← P3 output
├── emoji_evaluation_report.md      ← P4 output
├── abbreviation_evaluation_report.md ← P4 output
└── embedding_comparison_report.md  ← P5 output
```

---

## Execution Strategy

### Week 1 (Days 1-5)
- **Day 1**: P1 license verification — immediate; no Colab needed; produce compliance report
- **Day 2-3**: P2 Word2Vec finetuning Colab notebook; train + evaluate on semantic similarity
- **Day 4-5**: P2 Bi-LSTM-CRF Colab notebook; train + evaluate on UD POS/NER; compare with HMM

### Week 2 (Days 6-10)
- **Day 6-7**: P3 Discourse analysis Colab notebook; evaluate hierarchical summarization at discourse level
- **Day 8-9**: P3 Admin document classification Colab notebook; build + evaluate document type classifier
- **Day 10**: Begin P4 emoji normalization — lightweight; can complete if time permits

### Week 3 (Days 11-15)
- **Day 11-12**: P4 Abbreviation gazetteer expansion — lightweight; complete if Week 2 ahead of schedule
- **Day 13-15**: P5 GloVe/FastText training (optional); if P1-P4 all completed on schedule; purely for course coverage

### Week 4 (Days 16-20)
- Consolidation: compile all evaluation reports into `ANALYSIS/ACADEMIC_AUDIT/` final deliverables
- Update `configs/models.yaml` with any license status changes
- Run regression test suite (`test_phase7.py`) to ensure no existing tests broken
- Prepare final audit summary for user

---

## Success Criteria

| Criterion | Threshold | Measurement |
|---|---|---|
| **License verification complete** | 100% (2/2 models) | `models.yaml` updated; report in `ANALYSIS/ACADEMIC_AUDIT/` |
| **Word2Vec implementations** | 3/4 subtypes (CBOW, Skip-Gram, HS) | Three model files in `data/word2vec/`; similarity evaluation complete |
| **Bi-LSTM-CRF vs. HMM** | Report generated | `bilstm_crf_evaluation_report.md` with F1 comparison table |
| **Discourse evaluation** | Report delivered | `discourse_evaluation_report.md` with ROUGE + coref preservation |
| **Admin classification** | Report delivered | `admin_classification_report.md` with macro-F1 per language |
| **No test regressions** | 0 failures | `test_phase7.py` suite passes unchanged |
| **CPU-only compliance** | All models run on CPU | Verify no GPU-dependent inference in any notebook |

**If all criteria met**: Academic audit complete; four deliverable files in `ANALYSIS/ACADEMIC_AUDIT/` finalized; no new development phases needed.

**If some criteria not met**: Document gaps in final audit report; existing architecture preserved; Colab training continues in subsequent cycle.

---

## Colab Session Management

- Each notebook runs as an independent Colab session; no state persistence between notebooks
- All heavy model downloads happen on first run; subsequent runs use cached HF Hub files
- Runtime should be restarted between notebooks to clear GPU/torch memory (even though CPU-only, helpful for torch process cleanup)
- Use `torch.cuda.empty_cache()` even on CPU runs to clear any residual CUDA memory references
- Save outputs to `/content/` or project `ANALYSIS/ACADEMIC_AUDIT/` before session ends
- Use `# @title` and `# @markdown` cell tags for interactive elements if presenting results

---

**Roadmap generated**: 2026-12-15
**Project**: PDF NLP Assistant — Academic Coverage Audit
**Phases audited**: 07.1–07.4 (all complete)
**Total estimated Colab time**: 20-34 hours (P1-P5, depending on scope)
**CPU-only constraint**: Fully respected across all notebooks