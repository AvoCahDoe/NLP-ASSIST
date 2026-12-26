# Phase 06.3 — Implementation report (M04–M08 linguistic analysis)

**Date:** 2026-12-13  
**Scope:** real preprocessing, language detection, named-entity recognition, POS tagging, dependency parsing and constituency status, plus API, Streamlit integration and tests.  
**Constraint respected:** the Phase 06.1 foundation and Phase 06.2 PDF pipeline were extended, not rebuilt. Phase 06.4 was **not** started: no summarization, translation, embedding, classification or speech work was added.

---

## 1. What was added

| Area | Files | Status |
|---|---|---|
| M04 preprocessing | `modules/m04_preprocessing/{__init__,normalize,tokenize,stem_lemma,stopwords,preprocessor}.py` | Implemented and tested |
| M05 language detection | `modules/m05_language/{__init__,detector}.py` | Implemented and tested |
| M06 NER | `modules/m06_ner/{__init__,gazetteers,rules,hmm,academic,datasets,ner}.py` | Rules/HMM real; production adapters refuse explicitly |
| M07 POS | `modules/m07_pos/{__init__,ud,hmm,rules,tagger}.py` | Rule + HMM real; Stanza adapter refuses explicitly |
| M08 parsing | `modules/m08_parsing/{__init__,dependency,constituency,tree}.py` | Heuristic parser real; Stanza/Benepar refuse explicitly |
| Linguistic pipeline | `processing/linguistic_pipeline.py` | Complete analysis + DAG executors |
| API | `api/linguistic.py`, router wiring in `api/app.py` | `/api/linguistic/*` routes live |
| UI | `ui/streamlit_app.py` | 8th French LIGHT MODE tab “Analyse Linguistique” |
| Settings | `core/settings.py`, `configs/app.yaml` | `linguistic:` limits and paths |
| Errors | `core/errors.py` | Typed Phase 06.3 errors |
| Tests | `tests/test_linguistic_*.py`, `tests/test_ui.py` | 82 new tests; UI updated 7 → 8 tabs |

No registry entry was added or removed: the model registry still contains **29 models (18 production, 11 academic)**. All production references go through registry lookups and the licence gate.

---

## 2. Compatibility decisions

1. **Task names, modules and edges were left unchanged.** `configs/tasks.yaml` keeps the six existing nodes `TEXT_PREPROCESSING`, `LANGUAGE_DETECTION`, `NER`, `POS_TAGGING`, `DEPENDENCY_PARSING`, `CONSTITUENCY_PARSING` with their original `M04`/`M05` module labels. The Phase 06.3 grouping M04–M08 is an **implementation grouping**, not a DAG rename. This avoids colliding with the existing `M06` CLASSIFICATION, `M07` EMBEDDINGS and `M08` SUMMARIZATION labels. Every payload carries its true implementation module (`M04`…`M08`) and every `ModuleResult` keeps the task-graph module label.
2. **No heavy dependency was installed.** Only `nltk` 3.10.4 and `spacy` 3.8.21 (blank pipelines) were added. `torch`, `transformers`, `stanza`, `benepar`, `sklearn-crfsuite`, `seqeval` and `datasets` remain absent.
3. **No automatic download.** No NLTK corpus, UD model, Hugging Face weight or dataset is fetched. Missing resources produce explicit statuses.
4. **No GPU claim.** All runs are CPU-only; `gpu_available` stays false.

---

## 3. M04 — preprocessing

`TextPreprocessor.run(text, language=...)` keeps four views: `original`, `cleaned`, `normalized`, `tokens`, plus `sentences`, `urls`, `emails`, `statistics`, `resources` and `warnings`.

Implemented:

- Unicode NFC normalisation, zero-width/BOM removal, whitespace collapsing, control-character removal.
- Optional punctuation removal, optional stopword filtering (opt-in, never destructive to `original`).
- Number detection and Arabic-Indic digit conversion (`١٢٣` → `123`) in the normalised view.
- URL and email inventory with exact offsets; emoji detection.
- Language-aware tokenisation with exact character offsets for Arabic, French, English and mixed text.
- Sentence segmentation with abbreviation protection (`Dr.`, `M.`) and decimal protection (`3.14`).
- Case folding as a derived `normalized` view only.
- Arabic: diacritics removal, tatweel removal, alef/ya normalisation, optional ta-marbuta/hamza handling.
- Stemming: Snowball for ar/fr/en, Porter for English, Lancaster for English (NLTK-backed, measured).
- Lemmatisation: WordNet path when the corpus exists; otherwise a **labelled** `rule_based_fallback` using a closed irregular table. The output states `lemma_source` per token.
- Token-level `is_word`, `is_punct`, `is_number`, `is_url`, `is_email`, `is_emoji`, `is_elision`, `is_stopword`.

Measured limitations:

- French elision splitting (`l'ONU`) can differ from UD tokenisation. This is documented and does not affect offsets of the original.
- WordNet is absent locally, so English lemmatisation currently reports `rule_based_fallback`.
- spaCy lemmatisation is not used: a blank pipeline has no lemmas, and no trained pipeline exists locally.

---

## 4. M05 — language detection

`LanguageDetector.detect(text, language_hint=..., paragraphs=True)` uses a deterministic script + stopword + diacritic heuristic (`script_stopword_heuristic_v1`).

- Supported: `ar`, `fr`, `en`; mixed text returns `language="mixed"` with per-paragraph `segments` carrying exact start/end offsets.
- Manual hint short-circuits detection and is flagged `manual=true`.
- Empty text → `language=null`, `segments=[]`, `EMPTY_TEXT` warning.
- Short text → `reliable=false`, `SHORT_TEXT` warning.
- Unsupported Latin languages (e.g. German) → explicit `UNSUPPORTED_LANGUAGE` warning, never mapped to French.
- Darija is **not** distinguished from MSA: a `DARIJA_NOT_DISTINGUISHED_FROM_MSA` warning is emitted when dialect markers are seen.
- `confidence` is always `null`, `confidence_available=false`; a separate heuristic `scores` map is provided as evidence, not as calibrated probability.

Text limits are enforced before analysis (`TextTooLongError`, HTTP 413).

---

## 5. M06 — named-entity recognition

### 5.1 Deterministic engine (used by default)

`modules/m06_ner/rules.py` + `gazetteers.py` produce exact-offset entities with labels:

`PERSON`, `ORGANIZATION`, `LOCATION`, `DATE`, `TIME`, `MONEY`, `PERCENT`, `PRODUCT`, `EVENT`, `MISC`.

- Offsets are byte-safe Python string indices, verified in tests for fr/en/ar.
- Every entity carries `text`, `label`, `start`, `end`, `confidence=null`, `model`, `language`.
- The engine is explicitly labelled `rule_regex_gazetteer_v1`, `trained=false`.

### 5.2 Production availability

`NerPipeline.production_status()` reads the registry and reports every NER candidate (`xlm-roberta-base`, `camelbert-msa`, `camembert-base`) with `library_available`, `weights_present`, `status=library_missing` and the aggregate reason `NO_LOCAL_NER_WEIGHTS_OR_LIBRARIES`. No prediction is invented.

### 5.3 Academic HMM

A real first-order HMM (`hmm.py`, shared with M07) is trained on bounded local data:

- French: AdminSet-NER, 700 rows / 44,577 tokens train, 85 rows eval.
- Arabic: ANERCorp, 700 sentences train, next 85 sentences eval.
- `rare_cutoff=0` so rare proper nouns are not collapsed to `<UNK>`.

Holdout results (in-domain, bounded):

| Language | Micro P | Micro R | Micro F1 | Macro F1 |
|---|---:|---:|---:|---:|
| fr (AdminSet) | 0.3734 | 0.4783 | 0.4194 | 0.3315 |
| ar (ANERCorp) | 0.2033 | 0.2217 | 0.2121 | 0.2049 |

These are **academic** numbers on small in-domain holdouts, not production quality.

### 5.4 Academic demonstrations

- Rule/regex: `IMPLEMENTED_AND_TESTED`.
- spaCy `Matcher` and `PhraseMatcher`: real on `spacy.blank("en")`.
- spaCy `DependencyMatcher`: unavailable because no trained dependency pipeline exists locally.
- CRF, Bi-LSTM-CRF, Transformer: explicit `available=false` with the missing dependency/weights reason. None is claimed as trained.

---

## 6. M07 — POS tagging

`PosTagger.analyze(text, language=..., engine="auto"|"stanza"|"hmm"|"rules")`.

- **Rule baseline** `heuristic_rules_v1`: deterministic UPOS for ar/fr/en, exact offsets.
- **HMM** `hmm_first_order_viterbi_upos`: real first-order HMM trained on bounded UD train splits (800 sentences per language).
- **Stanza** adapter: checks package and local UD models; reports `STANZA_NOT_INSTALLED` and falls back with an explicit warning when requested.
- Output: `upos`, `xpos`, `feats`, `lemma`, `start`, `end`, `confidence=null`. XPOS/FEATS are `null` because the local HMM does not predict them; the service reports `xpos_available=false`, `feats_available=false` rather than inventing annotations.

UD evaluation (dev/test up to 300 sentences, documented split):

| Language | Treebank | Accuracy | Macro F1 |
|---|---|---:|---:|
| ar | UD Arabic-PADT | 0.8399 | 0.6976 |
| fr | UD French-GSD | 0.8521 | 0.7614 |
| en | UD English-EWT | 0.8238 | 0.6761 |

---

## 7. M08 — parsing

### 7.1 Dependency

- `DependencyParser` first attempts a guarded Stanza UD depparse path. It requires both the `stanza` package and local UD models; otherwise it reports `STANZA_NOT_INSTALLED` / `NO_LOCAL_STANZA_UD_MODELS`.
- When unavailable, a deterministic **academic heuristic** produces a valid UD-style tree: single root, acyclic, all tokens reachable, heads in range, no self-loop.
- `tree.py` renders readable ASCII and bracketed trees and performs structural validation.
- **UAS and LAS are always `null`** for the heuristic. No trained-parser metric is claimed.
- The tree is built from M07 POS tokens when supplied, so the complete analysis does not tag twice.

### 7.2 Constituency

- `ConstituencyParser` is a guarded Benepar adapter. It reports `installed=false`, `weights_present=false`, `available=false`.
- Constituency is explicitly **unsupported for Arabic and French** and is not claimed even for English without real weights.
- The orchestrator returns `ModuleStatus.SKIPPED` with `CONSTITUENCY_PARSING` and the explicit reason; the UI shows the same status.

---

## 8. API

New router prefix: `/api/linguistic`. Existing `/documents/*` routes are unchanged.

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/linguistic/capabilities` | Real engine availability and policy |
| GET | `/api/linguistic/datasets` | Local dataset inventory/usage |
| GET | `/api/linguistic/evaluation/ner` | HMM NER holdout metrics |
| GET | `/api/linguistic/evaluation/pos` | HMM POS UD metrics |
| POST | `/api/linguistic/preprocess` | M04 |
| POST | `/api/linguistic/language` | M05 |
| POST | `/api/linguistic/ner` | M06 |
| POST | `/api/linguistic/pos` | M07 |
| POST | `/api/linguistic/dependency` | M08 dependency |
| POST | `/api/linguistic/constituency` | M08 constituency (SKIPPED when unavailable) |
| POST | `/api/linguistic/analyze` | Complete analysis + six `ModuleResult` envelopes |
| POST | `/api/linguistic/documents/{document_id}/analyze` | Analysis of extracted PDF text |

Safety:

- Pydantic `extra="forbid"` on every payload; unknown languages/engines are 422.
- `TextTooLongError` → HTTP 413 with typed envelope.
- `DocumentNotFoundError` → HTTP 404.
- `ModuleResult.input_reference` only contains `sha256` and `char_count`, never inline text.

The DAG executors in `processing/linguistic_pipeline.py` reuse prior results (`POS_TAGGING` tokens for parsing, detected language for downstream tasks) and return `SKIPPED` with `TEXT_CONTEXT_MISSING` when no text is available.

---

## 9. Streamlit

The app keeps the French LIGHT MODE theme and now has **8 tabs**. The new “Analyse Linguistique” tab offers:

- free text input and auto/manual language (`auto`, `fr`, `ar`, `en`);
- a button to analyse the text already extracted in the “Traitement PDF” tab, and a button to load that text into the editor;
- synthesis metrics, warnings, and six sub-views: Prétraitement, Entités nommées, Étiquetage POS, Dépendances, Constituants, Modèles et exécution;
- highlighted NER spans with a table of exact offsets;
- POS table with UPOS/XPOS/FEATS/lemma/offsets;
- dependency tree and bracket rendering with structural validation;
- explicit constituency unavailability;
- model/provenance table and JSON export.

No second Streamlit app was created.

---

## 10. Resource policy

- CPU only; no GPU is advertised or required.
- Lazy loading: heavy components are built on first use; HMM bundles are cached per process.
- Text limits: 50,000 chars, 12,000 tokens, 2,000 sentences by default (configurable in `configs/app.yaml`).
- One heavy model at a time is enforced by the existing resource manager; no heavy model runs in this phase because no weights exist.
- `DATASETS/` is read-only; UD ZIPs are read in memory.
- Temporary runtime files are created under `storage/temp` and cleaned after validation.

---

## 11. Evidence

- Full suite: **260 passed** (178 previous + 82 new), 0 failures.
- Live API smoke on port 8123: `/health` = ok, `/api/linguistic/analyze` returned 11 tokens, 3 entities, valid tree and all six module envelopes.
- Live Streamlit health check on port 8124: HTTP 200.
- Reports and metrics were generated from these runs; no number in this report is synthetic.
