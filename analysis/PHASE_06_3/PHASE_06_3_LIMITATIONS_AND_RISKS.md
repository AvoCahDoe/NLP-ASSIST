# Phase 06.3 — Limitations and risks

**Date:** 2026-12-13  
**Purpose:** state honestly what works, what does not, and what must not be claimed.

---

## 1. Hard limitations

### 1.1 No production NER model ran

- `xlm-roberta-base`, `camelbert-msa` and `camembert-base` have no local weights and no compatible inference library.
- Status is `library_missing` / `NO_LOCAL_NER_WEIGHTS_OR_LIBRARIES`.
- The default engine is deterministic rules + regex + gazetteers. It is real, but coverage is finite and it is not a learned NER model.
- No transformer NER metric exists. Nothing in the API or reports claims one.

### 1.2 No Stanza POS or dependency parsing ran

- `stanza` is not installed and no UD models exist under `storage/models/ud`.
- POS runs as a real HMM trained on bounded UD data; dependency parsing runs as a deterministic heuristic.
- XPOS and FEATS are `null`; `xpos_available=false`, `feats_available=false`.

### 1.3 No constituency parser ran

- `benepar` and its weights are absent.
- Constituency parsing is `SKIPPED` for all languages.
- It is explicitly unsupported for Arabic and French even if Benepar is installed later; Benepar is English-only.

### 1.4 HMM results are academic and small-holdout

- NER micro F1: 0.4194 (fr), 0.2121 (ar).
- POS accuracy: 0.8399 (ar), 0.8521 (fr), 0.8238 (en).
- Splits are bounded first-N samples, not full treebanks. They must not be compared directly to published full-corpus results.
- The HMM is first-order with a small label set; it does not model long-range context.

### 1.5 Lemmatisation is partly a fallback

- NLTK WordNet corpus is absent locally, so English lemmatisation reports `rule_based_fallback` for most words.
- The fallback is a closed irregular table; it is not general morphology.
- spaCy lemmatisation is not used because no trained pipeline exists.

### 1.6 Language detection is heuristic

- No calibrated confidence is available; `confidence=null` and `confidence_available=false`.
- Short text (<20 chars) is flagged unreliable.
- Darija is not distinguished from MSA: a warning is emitted instead of a separate label.
- Mixed text uses the dominant language for POS and dependency; NER remains multilingual.

### 1.7 Dependency trees are structurally valid but not linguistically accurate

- The heuristic guarantees a single root, no cycle, full reachability and heads in range.
- It does **not** provide labelled attachment accuracy. `UAS=null`, `LAS=null`.
- It must not be presented as a trained parser.

### 1.8 Academic demos are not production

- spaCy `Matcher`/`PhraseMatcher` demos are separated from production output.
- `DependencyMatcher`, CRF, Bi-LSTM-CRF and Transformer NER are unavailable; no training or fine-tuning was performed.
- No mocks are used as performance evidence anywhere.

---

## 2. Data limitations

- FrenchNER 4 Entities stores integer label ids without embedded names. It is **not** used for supervised evaluation; guessing a mapping would be a data-integrity risk.
- OpenNER 1.0 mixes Arabic, English and Romanian corpora and 115 labels. It is excluded from in-domain claims and reserved as an external benchmark after leakage handling.
- ANERCorp is token-level with no sentence boundaries; the reader reconstructs bounded sentences and documents this.
- AdminSet is small (729 / 85 rows) and administrative-domain specific.
- UD archives are duplicated under two folders; the code counts each logical treebank once.
- No constituency treebank exists locally.
- Splits are file-order based and bounded, so results depend on the stored file order.

---

## 3. Behavioural risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Users read HMM F1 as production quality | Overstated expectations | Reports and API state `in_domain_holdout`, `model_trained=true`, and small-sample scope; production status is separate |
| Users assume confidence exists | Wrong downstream thresholds | All `confidence` fields are `null`; `confidence_available=false` |
| Offset drift if another layer re-normalises text | Misaligned entities/tokens | Offsets always refer to the original string; tests assert `text[start:end] == token["text"]` |
| Gazetteer bias | Missed entities outside lists | Label is `rule_regex_gazetteer_v1`, not a learned model; HMM is available as an academic alternative |
| Long or pathological text | CPU/memory pressure | 50k chars / 12k tokens / 2k sentences limits before inference; HTTP 413 |
| Synchronous CPU routes block workers | Latency under load | Bounded inputs, lazy loading, no heavy model; documented limitation |
| Stanza/Benepar installation pulls large dependencies | Disk/RAM cost | Not installed in this phase; provisioning requires explicit approval and local weights |
| Licence changes for commercial mode | Models blocked | Existing licence gate is consulted before any load; no bypass in Phase 06.3 |
| Duplicate UD archives | Double counting | Loader uses one archive per language and documents the duplicate |
| Windows encoding issues | Mojibake / BOM | All I/O uses UTF-8; BOM-free sources enforced by `test_all_python_sources_compile` |
| French elision differs from UD | Token boundary mismatch | Documented; offsets of the original remain exact |
| Darija misread as MSA | Wrong dialect assumptions | Explicit `DARIJA_NOT_DISTINGUISHED_FROM_MSA` warning |
| Missing WordNet | Weak lemmas | `lemma_source` labels the fallback; no silent claim of WordNet use |

---

## 4. What is explicitly out of scope

- Phase 06.4 and beyond: summarization, translation, embeddings, semantic search, classification, speech-to-text, text-to-speech.
- Entity linking, coreference resolution, relation extraction.
- Model training or fine-tuning of transformers, CRF, Bi-LSTM-CRF or Stanza.
- Dataset download, mutation, redistribution or conversion.
- GPU acceleration.
- Production deployment hardening (authentication, multi-tenant isolation, rate limiting beyond the existing API design).

---

## 5. Conditions for upgrading a limitation to “production”

1. Provision the model weights locally and install the matching inference library.
2. Re-run `/api/linguistic/capabilities` and confirm `available=true`.
3. Run a real evaluation on a documented split and record it.
4. Keep the licence gate in front of every load.
5. Update the course matrix and reports with real evidence.

Until all five conditions are met, the honest status remains **PASS WITH LIMITATIONS**, not PASS.
