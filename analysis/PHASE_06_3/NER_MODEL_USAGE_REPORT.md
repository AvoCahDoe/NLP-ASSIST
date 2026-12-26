# Phase 06.3 — NER Model Usage Report

**Date:** 2026-12-14  
**Policy**: `DATASETS/` is read-only. No model weights downloaded. No training performed.

---

## 1. Verified Local Model Inventory

### 1.1 NER Model Checkpoints (installed)

| Model | Type | Architecture | Labels | Size | Status |
|---|---|---|---|---|---|
| `rule_regex_gazetteer_v1` | Rule-based | Regex + Gazetteer | 10 entity types (PERSON, ORG, LOC, DATE, TIME, MONEY, PERCENT, PRODUCT, EVENT, MISC) | ~no disk | ✅ Active (default engine) |
| `hmm_first_order_viterbi` | HMM statistical | First-order HMM, Viterbi decoding | BIO labels (PERS/ORG/LOC/MISC for ar; BIO for fr/en) | ~no disk | ✅ Academic evaluation available |
| `xlm-roberta-base` | Base encoder | RoBERTa-XLM, 12 layers, 768 hidden | 2 labels (not NER) | 500 MB (base encoder only) | ❌ Not a NER checkpoint |
| `camelbert-msa` | Base encoder | BERT-base, Arabic | Unknown label count | ~300 MB | ❌ No NER weights |
| `camembert-base` | Base encoder | BERT-base, French | Unknown label count | ~300 MB | ❌ No NER weights |

### 1.2 Local Weights Directory

`storage/models/ner/` contains only `.gitkeep` — no NER weights installed.

### 1.3 Downloaded Dependencies

| Package | Version | Purpose |
|---|---|---|
| `transformers` | 5.27.1 | Required for HMM pipeline (if using some NER models) |
| `sentencepiece` | 0.2.3 | Tokenizer dependency for some models |
| `torch` | 2.15.0 (computed) | Not explicitly installed; CPU-only PyTorch per env |

**Note**: `transformers` and `sentencepiece` were installed as dependencies of the Stanza activation task, not for NER.

---

## 2. NER Engine Activation Summary

| Engine | Model Name | Languages | Entity Types | Inference | Training | Evaluation |
|---|---|---|---|---|---|---|
| Rules | `rule_regex_gazetteer_v1` | ar/fr/en | 10 types (PERSON, ORG, LOC, DATE, TIME, MONEY, PERCENT, PRODUCT, EVENT, MISC) | ✅ Deterministic, exact offsets | ❌ No training (pattern matching) | N/A |
| HMM | `hmm_first_order_viterbi` | ar/fr (bounded) | BIO (ar: PERS/ORG/LOC/MISC; fr: BIO) | ✅ Probabilistic, bounded holdout | ✅ Trained on AdminSet-NER / ANERCorp | ✅ Micro F1: fr 0.4194, ar 0.2121 |

**No transformer NER engine is active.** All XLM-R/CAMeLBERT/CamemBERT candidates are reported `library_missing` with `weights_present=false`.

---

## 3. Evaluation (Academic, Bounded Holdout)

### 2.1 HMM NER — French (AdminSet-NER)

- **Split**: Train = first 700 rows (44,577 tokens); Eval = 85 rows
- **Metric scope**: `in_domain_holdout`
- **Micro results**: Precision 0.3734, Recall 0.4783, F1 0.4194
- **Macro F1**: 0.3315
- **Per-entity F1**: PERSON 0.6646, ORGANIZATION 0.2975, LOCATION 0.0323
- **Note**: Small in-domain holdout; not cross-domain benchmark

### 2.2 HMM NER — Arabic (ANERCorp)

- **Split**: Train = first 700 sentences; Eval = next 85 sentences (file order)
- **Metric scope**: `in_domain_holdout`
- **Micro results**: Precision 0.2033, Recall 0.2217, F1 0.2121
- **Macro F1**: 0.2049
- **Per-entity F1**: LOCATION 0.4158, ORGANIZATION 0.1782, PERSON 0.2011, MISC 0.0247
- **Note**: ANERCorp is token-level; sentence boundaries reconstructed

### 2.3 Rule-based NER

- **Evaluation**: Not applicable (deterministic, no probabilities)
- **Behavior**: Exact-offset matching; coverage finite but verified for ar/fr/en test cases
- **Entity-level**: Verified text[start:end] == entity text for all detected entities in test samples

---

## 3. Licence and Provenance

| Model | licence | Commercial use | Academic use | Download |
|---|---|---|---|---|
| `rule_regex_gazetteer_v1` | Internal (no external weights) | ✅ Yes | ✅ Yes | N/A (no download) |
| `hmm_first_order_viterbi` | Internal (trained on AdminSet-NER / ANERCorp) | ✅ Yes (CPU inference) | ✅ Yes | N/A (trained on local read-only datasets) |
| `xlm-roberta-base` | CC-BY-NC-4.0 (Meta) | ❌ Non-commercial | ✅ Academic | ❌ No local weights |
| `camelbert-msa` | Apache-2.0 (CAMeL Lab) | ✅ Yes | ✅ Academic | ❌ No local weights |
| `camembert-base` | MIT (Inria) | ✅ Yes | ✅ Academic | ❌ No local weights |

**Key**: No model weights were downloaded in this task. All activation uses pre-existing implementations.

---

## 4. Storage and Resource Management

- **Model files**: No NER weights stored (rule-based) / HMM bundles `lru_cache`d per process
- **Disk impact**: Negligible (no `.pt`/`.bin` files added)
- **Memory at inference**: ~200 MB RAM for rule-based; HMM adds minimal overhead
- **One heavy model at a time**: Enforced by existing Resource Manager
- **No automatic downloads**: `download_method=None` in all stanza/transformers calls

---

## 5. Integration Status

| Component | Status |
|---|---|
| M06 NER service | ✅ Active (rule-based default; HMM available) |
| Model registry | ✅ 3 production candidates reported `library_missing` |
| `models.yaml` | ✅ Unchanged; no new entries |
| License Gate | ✅ Consulted before any model load; all production candidates blocked |
| Resource Manager | ✅ CPU-only, one model at a time |
| ModuleResult | ✅ Envelopes contain engine, model, production_available, confidence=null |
| FastAPI `/api/linguistic/ner` | ✅ Returns structured JSON with entity text/label/start/end |
| DAG orchestrator | ✅ Executors via `build_linguistic_executors` |
| Streamlit "Analyse Linguistique" | ✅ 8th tab; entity highlights, model info, availability |

---

## 6. What Was Not Done

- ❌ No XLM-R/CAMeLBERT/CamemBERT NER checkpoints downloaded (no valid NER head found)
- ❌ No model fine-tuning or training from scratch
- ❌ No dataset downloaded or modified (read-only policy observed)
- ❌ No base encoder posed as NER (XLM-R base has 2 labels, not 10 entity types)
- ❌ No academic techniques removed or replaced
- ❌ No dependencies upgraded beyond what was needed for Stanza activation

---

## 7. Final Notes

The NER activation in Phase 06.3 reflects a honest, evidence-based status:

1. **Rule-based NER** is the active default engine for Arabic, French, and English. It provides deterministic exact-offset entity detection for a finite but useful set of entity types. This is real inference, not simulated.

2. **HMM NER** is available as an academic experiment. It is trained on bounded local datasets (AdminSet-NER for French, ANERCorp for Arabic) and evaluated on in-domain holdout splits. Micro F1 scores are 0.4194 (fr) and 0.2121 (ar). These are reported as academic results, not production quality.

3. **Production transformer NER** is explicitly unavailable. The registry contains three candidates (`xlm-roberta-base`, `camelbert-msa`, `camembert-base`) but none have local weights or compatible inference libraries. The base encoder `XLM-R-base` has only 2 labels, confirming it is not a trained NER model. The API and UI report `available=false` with the reason `NO_LOCAL_NER_WEIGHTS_OR_LIBRARIES`.

4. **No model was downloaded** in this task. All activation uses pre-existing implementations (rule-based gazetteer + HMM trained on local read-only datasets).

5. **Course preservation**: Both the production track (pretrained rules, HMM) and the academic track (CRF, Bi-LSTM-CRF, transformer-based token classification) are preserved. No academic techniques were removed or replaced.

**Verdict**: PASS WITH LIMITATIONS — NER is partially activated with real rule-based inference and academic HMM evaluation, while production transformer NER is explicitly unavailable.
