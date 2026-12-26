# Phase 06.3 — Model usage report

**Date:** 2026-12-13  
**Policy:** no automatic download, no GPU, lazy loading, one heavy model at a time, explicit unavailability. A model name is never reported unless that model actually ran.

---

## 1. Registry state (unchanged)

The Phase 06.1 registry remains authoritative and untouched:

| Metric | Value |
|---|---:|
| Total models | 29 |
| Production | 18 |
| Academic | 11 |
| Verified licence | 21 |
| Unverified licence | 8 |

No Phase 06.3 entry was added or removed. Tests still assert 29 / 18 / 11.

---

## 2. NER production candidates (registry-driven)

`m06_ner/ner.py` looks up NER candidates through the registry and the licence gate. No model id is hardcoded in business logic.

| Model | Role | Languages | Licence decision | Library | Local weights | Reported status |
|---|---|---|---|---|---|---|
| `xlm-roberta-base` | PRODUCTION | ar/fr/en | allowed in ACADEMIC | absent (`transformers`) | absent | `library_missing` |
| `camelbert-msa` | PRODUCTION | ar | allowed in ACADEMIC | absent | absent | `library_missing` |
| `camembert-base` | PRODUCTION | fr | allowed in ACADEMIC | absent | absent | `library_missing` |

Aggregate: `available=false`, `reason=NO_LOCAL_NER_WEIGHTS_OR_LIBRARIES`, `ready_model=null`.  
No fake prediction is produced; the deterministic rule/gazetteer engine is used and labelled as such.

---

## 3. POS and dependency candidates

| Model | Task | Role | Local package | Local weights | Reported status |
|---|---|---|---|---|---|
| `stanza` | POS, dependency | PRODUCTION | absent | absent | `STANZA_NOT_INSTALLED` / `NO_LOCAL_STANZA_UD_MODELS` |
| `benepar` | constituency | ACADEMIC | absent | absent | `BENEPAR_NOT_INSTALLED_OR_NO_WEIGHTS` |

The Stanza adapter would require:

1. the `stanza` package;
2. local UD models under `storage/models/ud`;
3. `download_method=None` so no network fetch occurs.

The Benepar adapter would require the package plus English weights under `storage/models/constituency`. Even then it is documented as **English-only**, never supported for Arabic or French.

---

## 4. Engines that actually ran

| Engine | Where | Trained? | Real inference? | Evidence |
|---|---|---|---|---|
| Deterministic rules / regex / gazetteer | M04, M05, M06, M07, M08 | No | Yes, deterministic | Offset and behaviour tests |
| NLTK stemmers (Snowball, Porter, Lancaster) | M04 | No (algorithmic) | Yes | Stemming tests |
| Rule-based lemmatisation fallback | M04 | No | Yes | Labelled `lemma_source` |
| spaCy blank tokeniser + Matcher/PhraseMatcher | M06 academic demos | No | Yes, on blank pipeline | `include_academic=true` test |
| First-order HMM NER | M06 academic | Yes, bounded local data | Yes | F1 table below |
| First-order HMM POS | M07 | Yes, bounded UD data | Yes | Accuracy table below |
| Heuristic UD-style dependency parser | M08 academic | No | Yes, deterministic | Structural validation tests |

Measured results (bounded in-domain holdouts):

| Engine | Language | Metric | Result |
|---|---|---|---:|
| HMM NER | fr | Micro F1 | 0.4194 |
| HMM NER | ar | Micro F1 | 0.2121 |
| HMM POS | ar | Accuracy / Macro F1 | 0.8399 / 0.6976 |
| HMM POS | fr | Accuracy / Macro F1 | 0.8521 / 0.7614 |
| HMM POS | en | Accuracy / Macro F1 | 0.8238 / 0.6761 |

These are academic/local results. They are not presented as production accuracy, and UAS/LAS remains `null` because no trained dependency parser ran.

---

## 5. Installed environment (measured)

| Package | Version / presence |
|---|---|
| Python | 3.12.10 |
| `nltk` | 3.10.4 |
| `spacy` | 3.8.21 |
| `stanza` | absent |
| `torch` | absent |
| `transformers` | absent |
| `benepar` | absent |
| `sklearn-crfsuite` | absent |
| `seqeval` | absent |
| `datasets` | absent |
| `langdetect` | absent |
| NLTK WordNet corpus | absent |

`spacy` is used only with `spacy.blank("en")` / `spacy.blank("fr")`; no trained spaCy pipeline is installed or claimed.

---

## 6. Resource policy enforcement

- **CPU only.** `ResourceManager` reports `gpu_available=false`; no code path requests a GPU.
- **Lazy loading.** M04–M08 objects are built on first API/UI use, not at import.
- **One heavy model at a time.** Enforced by the existing resource manager. Phase 06.3 loads no heavy model.
- **Bounded inputs.** Default limits: 50,000 chars, 12,000 tokens, 2,000 sentences. `TextTooLongError` is raised before inference.
- **Bounded training.** HMM training uses at most 800 UD sentences or 700 NER rows per language.
- **No network.** `download_method=None` and no HTTP client is used for model acquisition.

---

## 7. How to provision production models later

This phase deliberately does not download anything. A future approved provisioning step would:

1. Place transformer weights under `storage/models/ner/<registry-id>/` and install a compatible inference library.
2. Place Stanza UD models under `storage/models/ud/` and install `stanza`.
3. Place Benepar English weights under `storage/models/constituency/`.
4. Re-run `/api/linguistic/capabilities` and confirm `available=true` before claiming production inference.
5. Keep the licence gate in front of every load.

Until then, the API and UI report unavailability explicitly. No report or response claims CAMeLBERT, CamemBERT, XLM-R, Stanza or Benepar inference.

---

## 8. Confidence policy

- `confidence` is `null` for rules, HMM and heuristic engines.
- `confidence_available=false` is reported at entity, token and analysis levels.
- M05 exposes heuristic `scores` as evidence, not calibrated probabilities.
- No softmax or posterior is fabricated for engines that do not provide one.
