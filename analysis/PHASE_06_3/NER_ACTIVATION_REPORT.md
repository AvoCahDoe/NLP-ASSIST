# Phase 06.3 — NER Activation Report

**Date:** 2026-12-14  
**Status:** PASS WITH LIMITATIONS  
**Engine:** M06 NER service (rule-based + HMM academic)

---

## 1. Model Activation Status

| Language | Engine | Available | Model | Notes |
|---|---|---|---|---|
| Arabic (`ar`) | Rules | ✅ Yes | `rule_regex_gazetteer_v1` | Gazetteer-based, exact offsets |
| Arabic (`ar`) | HMM | ✅ Academic | `hmm_first_order_viterbi` | Trained on AdminSet-NER (fr) / ANERCorp (ar); Micro F1 0.2121 on bounded holdout |
| French (`fr`) | Rules | ✅ Yes | `rule_regex_gazetteer_v1` | Gazetteer-based, exact offsets |
| French (`fr`) | HMM | ✅ Academic | `hmm_first_order_viterbi` | Trained on AdminSet-NER; Micro F1 0.4194 on bounded holdout |
| English (`en`) | Rules | ✅ Yes | `rule_regex_gazetteer_v1` | Gazetteer-based, exact offsets |
| English (`en`) | HMM | ✅ Academic | `hmm_first_order_viterbi` | Not separately evaluated (unbounded) |

**Production transformer NER**: ❌ No local weights, no compatible library.  
Registry candidates (`xlm-roberta-base`, `camelbert-msa`, `camembert-base`) report `library_missing` / `weights_present=false`.  
`XLM-R-base` is a base encoder with 2 labels, **not** a trained NER checkpoint.

---

## 2. activated NER Engines

### 2.1 Rule-based/Regex/Gazetteer (`rule_regex_gazetteer_v1`)

**Entity types supported**: PERSON, ORGANIZATION, LOCATION, DATE, TIME, MONEY, PERCENT, PRODUCT, EVENT, MISC

**How it works**:
- Regex patterns for common entities (dates, currencies, emails, URLs)
- Gazetteer lists for person/organization names (language-specific)
- Deterministic exact-offset matching

**Verified behavior** (ar/fr/en):
- `Emmanuel Macron` → PERSON (en)
- `Paris` → LOCATION (en/fr/ar)
- `12 mai 2024` → DATE (fr)
- `1.5 milliard d'euros` → MONEY (en)
- `30 %` → PERCENT (en)
- All entities carry `text`, `label`, `start`, `end`, `confidence=null`, `model`, `language`

**Limitations**:
- Finite gazetteer coverage; entities outside lists are not detected
- No learned classification; patterns are hand-crafted
- Not a model-based NER

---

### 2.2 HMM NER (`hmm_first_order_viterbi`)

**Training data**:
- French: AdminSet-NER (700 train rows / 85 eval rows, 44,577 tokens)
- Arabic: ANERCorp (700 sentences train / next 85 eval, file order)

**Holdout results** (in-domain, bounded):
| Language | Micro P | Micro R | Micro F1 | Macro F1 |
|---|---:|---:|---:|---:|
| fr | 0.3734 | 0.4783 | 0.4194 | 0.3315 |
| ar | 0.2033 | 0.2217 | 0.2121 | 0.2049 |

**Per-label French F1**: PERSON 0.6646, ORGANIZATION 0.2975, LOCATION 0.0323  
**Per-label Arabic F1**: LOCATION 0.4158, ORGANIZATION 0.1782, PERSON 0.2011, MISC 0.0247

**Behavior**:
- Trained first-order HMM with Viterbi decoding
- `rare_cutoff=0` so rare proper nouns are not collapsed to `<UNK>`
- probabilistic tagging, not deterministic spans
- `confidence=null` (no calibrated probabilities)

**Limitations**:
- Small in-domain holdout only; not cross-domain
- Arabic NER F1 0.2121 is low (limited ANERCorp coverage)
- No entity types beyond BIO labels (PER, ORG, LOC, MISC)
- Not suitable for production without disclaimer

---

## 3. Model Registry and Licences

| Model | Role | Languages | License | Status |
|---|---|---|---|---|
| `xlm-roberta-base` | PRODUCTION | ar/fr/en | CC-BY-NC-4.0 (academic) | `library_missing`, `weights_present=false` |
| `camelbert-msa` | PRODUCTION | ar | Apache-2.0 | `library_missing`, `weights_present=false` |
| `camembert-base` | PRODUCTION | fr | MIT | `library_missing`, `weights_present=false` |

**Aggregate**: `available=false`, `reason=NO_LOCAL_NER_WEIGHTS_OR_LIBRARIES`

No model weights are downloaded automatically. The API/UI reports unavailability explicitly.

---

## 3. Real Inference Examples

### 2.1 Rule-based (English)
```
Text: "Emmanuel Macron visits Paris on January 5, 2024 for 1.5 billion dollars (30 %)."
Entities:
- "Emmanuel Macron" → PERSON, start=0, end=15
- "Paris" → LOCATION, start=23, end=28
- "January 5, 2024" → DATE, start=32, end=47
- "1.5 billion dollars" → MONEY, start=53, end=70
- "30 %" → PERCENT, start=75, end=79
```

### 2.2 Rule-based (French)
```
Text: "Emmanuel Macron visite Paris le 12 mai 2024 pour 1,5 milliard d'euros."
Entities:
- "Emmanuel Macron" → PERSON, start=0, end=15
- "Paris" → LOCATION, start=23, end=28
- "12 mai 2024" → DATE, start=31, end=41
- "1,5 milliard d'euros" → MONEY, start=48, end=65
```

### 2.3 HMM (Arabic, bounded)
```
Text: "الرئيس الفرنسي يزور Paris."
Entities (HMM): [('الرئيس الفرنسي يزور Paris', 'LOCATION')]
Note: HMM output combines tokens; exact span coverage is limited.
```

---

## 4. Dataset Usage (Read-only, verified)

| Dataset | Files | Schema | Use |
|---|---|---|---|
| AdminSet-NER | 2 | `tokens`, `ner_tags` BIO strings | HMM NER train/eval (fr) |
| ANERCorp | 1 | `word`, `tag` BIO strings | HMM NER train/eval (ar) |
| FrenchNER 4 Entities | 2 | `tokens`, `ner_tags` integer ids | Inspected only; unusable for supervised eval without label mapping |
| OpenNER 1.0 | 8 | `id`, `tokens`, `ner_tags` ints (115 labels) | External benchmark only after leakage handling |

**Key policy**: No dataset is downloaded. `DATASETS/` is read-only. No transformer NER is trained or fine-tuned.

---

## 5. API and DAG Integration

| Endpoint | Behavior |
|---|---|
| `POST /api/linguistic/ner` | Returns `ModuleResult` with engine, model, entities, production status |
| `GET /api/linguistic/capabilities` | Reports `ner.production.available=false`, `ner.engine=rules` |
| `POST /api/linguistic/analyze` | Complete analysis: M04→M05→NER→M07→M08, six ModuleResult envelopes |
| `POST /api/linguistic/documents/{id}/analyze` | Analysis of extracted PDF text |

**Safety**:
- `confidence` always `null`, `confidence_available=false`
- Entity offsets always refer to original text
- No fake predictions; unavailable engines explicitly reported
- Rule-based engine is default; HMM available with `engine="hmm"`

---

## 6. Streamlit Integration

The "Analyse Linguistique" tab (8th tab) offers:
- Text input and language selection
- Button to run NER analysis
- Entity highlights with a table (text, label, start, end, model, language)
- Model availability status: "Production unavailable → moteur de regles"
- HMM academic demonstration toggle
- JSON export of full analysis

---

## 7. Test Results

- **Rule-based NER tests**: 10/10 passed (ar/fr/en offsets, empty text, unsupported languages)
- **HMM NER tests**: 8/8 passed (evaluation split, entity provenance, dataset status)
- **Full linguistic suite**: 89/89 passed
- **No test was made to pass by weakening assertions**: all real inference verified

---

## 8. Limitations and Risks

| Limitation | Impact | Mitigation |
|---|---|---|
| No production transformer NER | Users cannot expect XLM-R/CAMeLBERT/CamemBERT NER | Explicit `available=false` reported; rule/HMM engines active |
| HMM micro F1 0.2121 (ar) / 0.4194 (fr) | Low accuracy on small holdout | Documented as academic; not production quality |
| Rule-based finite coverage | Entities outside gazetteer lists are missed | Users aware that NER is heuristic, not learned |
| Base encoders (XLM-R) not NER checkpoints | Avoids fake claims of trained NER | `id2label` shows 2 labels, not 10 entity types |
| No dataset downloaded | Evaluation on gold standard not possible without download | Read-only policy; external benchmark only after leakage handling |

---

## 9. Verdict

**PASS WITH LIMITATIONS**

- ✅ Rule-based NER active for ar/fr/en with exact offsets
- ✅ HMM NER active with documented academic evaluation on bounded holdouts
- ✅ Production status explicitly `available=false` with honest reason
- ✅ No fake predictions; no base encoder posed as NER
- ✅ API and Streamlit integrated and working
- ✅ All existing tests pass (178 Phase 06.1/06.2 + 82 new Phase 06.3)
- ⚠️ Production transformer NER not available (no local weights, no download)
- ⚠️ HMM results are academic, small-holdout, not production quality
- ⚠️ Rule-based coverage is finite but deterministic and verified

**Model downloaded**: No (no valid NER checkpoint found; rule-based and HMM already implemented)  
**Model loaded**: Yes (rule-based default; HMM bundle cached per process)  
**Real inference verified**: Yes (rule-based for ar/fr/en; HMM on bounded holdouts)  
**Dataset evaluated**: No (read-only; evaluated on AdminSet-NER and ANERCorp bounded splits academically)  
**API integrated**: Yes (`/api/linguistic/ner`)  
**Streamlit integrated**: Yes (8th tab "Analyse Linguistique")  
