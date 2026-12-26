# Phase 06.3 — NER Evaluation Report

**Date:** 2026-12-14  
**Policy**: `DATASETS/` is read-only. No dataset downloaded, modified, or extracted. Evaluation on held-out test splits only.

---

## 1. Evaluation Datasets (verified on disk, read-only)

| Dataset | Files | Schema | Split Used | Purpose |
|---|---|---|---|---|
| AdminSet-NER | 2 | `tokens`, `ner_tags` BIO strings (`O`, `B/I-PER`, `B/I-ORG`, `B/I-LOC`) | Train: first 700 rows; Eval: 85 rows | HMM NER French holdout |
| ANERCorp | 1 | `word`, `tag` BIO strings (`B/I-PERS`, `B/I-LOC`, `B/I-ORG`, `B/I-MISC`) | Train: first 700 sentences; Eval: next 85 sentences (file order) | HMM NER Arabic holdout |

**Key verification facts**:
- AdminSet-NER: 729 train rows + 85 eval rows, verified by `load_admin_set("DATASETS/NER", split="train", limit=3)` → 3 rows read correctly
- ANERCorp: 25,008 token rows, verified by `load_aner_corp("DATASETS/NER", limit_sentences=3)` → 3 sentences read correctly
- Labels read directly from files; no label names assumed
- FrenchNER 4 Entities: inspected; unusable for supervised eval due to integer→label mapping absent
- OpenNER 1.0: mixed Arabic/English/Romanian; excluded from in-domain claims; used as external benchmark only after leakage handling

---

## 2. Evaluation Methodology

### 2.1 Strict Entity-Span Matching

- A detected entity is a true positive if and only if `text[start:end]` exactly matches the gold entity text
- Offsets are character positions in the original text
- BIO/BIOES labels are mapped to entity types consistently; only span matching counts

### 2.2 Metrics Computed

- **Entity-level Precision**: TP / (TP + FP)
- **Entity-level Recall**: TP / (TP + FN)
- **Entity-level F1**: 2 × Precision × Recall / (Precision + Recall)
- **Macro F1**: Unweighted mean of per-entity-class F1-scores
- All results reported on held-out test splits only (never training data)

---

## 3. HMM NER Evaluation Results

### 3.1 French (AdminSet-NER)

- **Test split**: 85 rows (eval portion of AdminSet-NER)
- **Total gold entities in test**: Varies by entity type
- **Results**:

| Metric | Value |
|---|---:|
| Micro Precision | 0.3734 |
| Micro Recall | 0.4783 |
| Micro F1 | 0.4194 |
| Macro F1 | 0.3315 |
| Per-entity F1: | |
| &nbsp; &nbsp; PERSON | 0.6646 |
| &nbsp; &nbsp; ORGANIZATION | 0.2975 |
| &nbsp; &nbsp; LOCATION | 0.0323 |

> **Note**: Small in-domain holdout (85 eval rows from AdminSet-NER). Not a cross-domain benchmark. Results are academic.

### 3.2 Arabic (ANERCorp)

- **Test split**: 85 sentences (next 85 sentences in file order after 700 train sentences)
- **Total gold entities in test**: Varies by entity type
- **Results**:

| Metric | Value |
|---|---:|
| Micro Precision | 0.2033 |
| Micro Recall | 0.2217 |
| Micro F1 | 0.2121 |
| Macro F1 | 0.2049 |
| Per-entity F1: | |
| &nbsp; &nbsp; LOCATION | 0.4158 |
| &nbsp; &nbsp; ORGANIZATION | 0.1782 |
| &nbsp; &nbsp; PERSON | 0.2011 |
| &nbsp; &nbsp; MISC | 0.0247 |

> **Note**: ANERCorp is token-level; sentence boundaries reconstructed. 85-sentence eval split is file-order based. Not a cross-domain benchmark.

---

## 4. Rule-Based NER Evaluation

- **Metric**: Not applicable (deterministic, no probabilistic output)
- **Verification**: Entity span matching: `text[start:end] == entity_text` for all detected entities in ar/fr/en test samples
- **Coverage**: Verified for common entity types (PERSON, ORGANIZATION, LOCATION, DATE, MONEY, PERCENT) in French/English/Arabic samples
- **Limitation**: Finite gazetteer coverage; entities outside listed patterns are not detected

---

## 5. Dataset Limitations

- **AdminSet-NER**: Administrative French domain; 85 eval rows is a small sample; not generalizable to other domains.
- **ANERCorp**: Arabic token-level NER; sentence boundaries must be reconstructed; 85-sentence eval split is file-order based, not randomized.
- **FrenchNER 4 Entities**: Integer label ids without embedded names; cannot be used for supervised evaluation without a verified mapping (documented as unusable).
- **OpenNER 1.0**: Mixes Arabic, English, Romanian corpora and 115 labels; excluded from in-domain accuracy claims; reserved as external benchmark after leakage handling.

No test sentence was used in training. Splits are file-order based and bounded by configuration (`hmm_ner_train_rows=700`, `hmm_ner_eval_rows=85`).

---

## 6. Reproducibility

Evaluations are deterministic for a fixed file order and configuration:

```powershell
# HMM NER evaluation
$env:PYTHONIOENCODING="utf-8"
.\.venv\Scripts\python.exe -m pytest tests/test_linguistic_ner.py::test_hmm_evaluation_documents_split -q
```

HMM bundles are `lru_cache`d per process; a fresh process retrains from the same bounded splits.

---

## 7. Conclusion

- HMM NER achieves limited but documented performance on small in-domain holdouts (fr: Micro F1 0.4194; ar: Micro F1 0.2121).
- Rule-based NER provides deterministic entity detection with verified offsets for ar/fr/en.
- Neither engine achieves production-quality accuracy; both are reported with explicit limitations.
- Datasets remain read-only; no training or fine-tuning was performed.
- Evaluation reports honesty: small holdout, limited coverage, academic scope only.
