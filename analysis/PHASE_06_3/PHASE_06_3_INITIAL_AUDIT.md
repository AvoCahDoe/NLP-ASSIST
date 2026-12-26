# Phase 06.3 — Initial audit (M04–M08 linguistic analysis)

**Date:** 2026-12-12  
**Scope:** mandatory codebase audit performed before any Phase 06.3 implementation.  
**Method:** direct inspection of the repository, YAML configuration, Python sources, tests, local datasets and installed environment. Previous phase reports were used only as a cross-check.

---

## 1. Executive summary

The Phase 06.1 foundation and Phase 06.2 PDF pipeline are intact and passing (**178 tests, 1 warning**). They provide everything Phase 06.3 must reuse: configuration, registry, licence gate, `ModuleResult`, DAG/orchestrator, resource manager, FastAPI app, Streamlit shell, logging and document storage.

The linguistic stack itself is **not installed**: `nltk`, `spacy`, `stanza`, `torch`, `transformers`, `datasets`, `scikit-learn`, `seqeval`, `sklearn-crfsuite`, `benepar` and `langdetect` are all absent. No model weights exist under `storage/models`. Therefore:

- production transformer NER, Stanza POS/dependency parsing and Benepar constituency parsing **cannot be executed on this machine**;
- Phase 06.3 must implement real deterministic/statistical linguistic components that do not need downloads, plus guarded adapters that refuse production models explicitly;
- no result may be labelled CAMeLBERT, CamemBERT, XLM-R, Stanza or Benepar unless that engine actually ran.

Local language resources are available and usable read-only:

- UD Arabic-PADT, French-GSD, English-EWT (CoNLL-U inside ZIP archives);
- ANERCorp, OpenNER 1.0 (Arabic/English/Romanian), AdminSet-NER, FrenchNER 4 Entities (Parquet);
- no constituency treebank;
- no local NER train/dev/test split files beyond what the datasets provide.

---

## 2. Existing components reusable as-is

| Component | Location | Reuse decision |
|---|---|---|
| Pydantic settings + `PDFNLP_*` overrides | `core/settings.py`, `configs/app.yaml` | Extend with a `linguistic:` section; do not replace |
| Typed error hierarchy | `core/errors.py` | Extend with linguistic errors |
| `ModuleResult` / `ModuleStatus` | `contracts/module_result.py` | Mandatory envelope for every M04–M08 result |
| Model registry (29 entries) | `configs/models.yaml`, `registry/model_registry.py` | Reuse; no new registry |
| Licence gate | `registry/license_gate.py` | Reuse before any model load |
| Model manager + resource manager | `runtime/model_manager.py`, `runtime/resources.py` | Reuse lazy loading and admission control |
| Task DAG + orchestrator | `configs/tasks.yaml`, `orchestration/` | Reuse; add executors for existing linguistic task names |
| FastAPI app factory | `api/app.py` | Add one router; preserve all existing routes |
| Streamlit application | `ui/streamlit_app.py` | Add one tab; preserve French LIGHT MODE |
| Document storage / extraction | `storage/files.py`, `processing/pipeline.py` | Reuse extracted PDF text as input to M04 |
| Logging | `core/logging_config.py` | Reuse |
| Test suite | `tests/` | Must remain green (178 tests) |

### Important invariants already enforced

- `ModuleResult.input_reference` rejects inline keys (`text`, `content`, `raw_text`, …). Linguistic results must keep input references (document id, hash, char range) and put real output in `data`.
- Every model access goes through the licence gate first.
- Heavy models are limited to one simultaneous load; no GPU is reported.
- Placeholder executors must never be presented as real inference.

---

## 3. Existing tasks that already reserve the linguistic DAG slots

`configs/tasks.yaml` already declares 26 tasks. The Phase 06.3 slots are:

| Task | Current module label | Current dependencies | Planned Phase 06.3 module |
|---|---|---|---|
| `TEXT_PREPROCESSING` | M04 | `PDF_EXTRACTION` | **M04** preprocessing |
| `LANGUAGE_DETECTION` | M04 | `TEXT_PREPROCESSING` | **M05** language detection |
| `NER` | M05 | `TEXT_PREPROCESSING`, `LANGUAGE_DETECTION` | **M06** NER |
| `POS_TAGGING` | M05 | `TEXT_PREPROCESSING`, `LANGUAGE_DETECTION` | **M07** POS |
| `DEPENDENCY_PARSING` | M05 | `POS_TAGGING` | **M08** parsing |
| `CONSTITUENCY_PARSING` | M05 | `DEPENDENCY_PARSING` | **M08** parsing |

**Compatibility decision.** The architecture document originally grouped preprocessing as M04 and all linguistic analysis as M05. Phase 06.3 explicitly subdivides that block into M04–M08. The task **names and edges stay unchanged**; only the `module` labels are refined. This is a justified, non-breaking mapping, not a new architecture. Reports and UI will use M04–M08.

---

## 4. Components that need extension

| Area | Needed change |
|---|---|
| `configs/app.yaml` + `core/settings.py` | Add `linguistic:` limits (max chars, max tokens, max sentences, HMM sample sizes, model paths, confidence policy) |
| `core/errors.py` | Add `LanguageUnsupportedError`, `TextTooShortError`, `TextTooLongError`, `ModelWeightsMissingError`, `LinguisticResourceMissingError`, `LinguisticTaskError` |
| `configs/tasks.yaml` | Re-label the six existing linguistic tasks to M04–M08; no DAG edge change |
| `api/app.py` | Register `/api/linguistic` router; add readiness diagnostics; keep `/documents` untouched |
| `ui/streamlit_app.py` | Add 8th tab « Analyse Linguistique »; update tab count test |
| `processing/` | Add `linguistic_pipeline.py` + orchestrator executors |
| `tests/test_ui.py` | 7 → 8 tabs and new section assertion |
| `tests/test_config_files.py` | Module-label assertions (still 26 tasks) |
| `README.md` / `docs/` | Only minimal updates if required |

---

## 5. Missing components (to be created)

```
src/pdf_nlp_assistant/modules/
  m04_preprocessing/     # cleaning, normalization, tokenization, stemming, lemmatization
  m05_language/          # script/lexical language identification, paragraph segments
  m06_ner/               # rule/regex/gazetteer NER, HMM academic NER, optional transformer adapter, spaCy matchers
  m07_pos/               # rule baseline, HMM POS, optional Stanza adapter, UD loader
  m08_parsing/           # optional Stanza dependency adapter, heuristic academic parser, optional Benepar adapter
src/pdf_nlp_assistant/processing/linguistic_pipeline.py
src/pdf_nlp_assistant/api/linguistic.py
tests/test_linguistic_*.py
```

No second application, registry, contract, database or UI is created.

---

## 6. Dataset availability (verified on disk)

### 6.1 NER

| Dataset | Files | Rows | Schema | Verified facts |
|---|---:|---:|---|---|
| ANERCorp | 1 | 25,008 | `word`, `tag` strings | token-level (no sentence boundaries), BIO tags: PERS/LOC/ORG/MISC |
| OpenNER 1.0 (Arabic) | 3 | 1,328 / 710 / 605 | `id`, `tokens`, `ner_tags` ints | 107-label ClassLabel; Arabic content |
| OpenNER 1.0 (English) | 3 | 12,543 / 2,001 / 2,077 | same | English content |
| OpenNER 1.0 (Romanian) | 2 | 9,000 / 2,000 | same | Romanian; must not be counted as Arabic/English |
| AdminSet-NER | 2 | 729 / 85 | `tokens`, `ner_tags` BIO strings | French administrative text |
| FrenchNER 4 Entities | 2 | 24,131 / 31,885 | `tokens`, `ner_tags` ints, `dataset` | heterogeneous sources; label names not embedded in Parquet metadata |

Total audited rows: 95,272 and 1,105,626 tokens (previous local audit). Files are readable with the installed `pyarrow`/`pandas`; no download is needed.

**Label mapping risk.** OpenNER uses 107 integer labels (B-/I- for LOC, ORG, PER, DATE, MONEY, PERCENT, etc.). ANERCorp and AdminSet use explicit BIO strings. FrenchNER uses integer tags without embedded names in the Parquet file. Any evaluation must map only verified labels and must not guess unknown ones.

### 6.2 POS / dependency / constituency

| Dataset | Archive | ConLL-U | Content |
|---|---|---:|---|
| UD Arabic-PADT | `DATASETS/parsing/Arabic UD Arabic-PADT/UD_Arabic-PADT-master.zip` | train/dev/test | Arabic UPOS/XPOS/FEATS/HEAD/DEPREL |
| UD French-GSD | `DATASETS/parsing/French UD French-GSD/...zip` | train/dev/test | French UPOS/FEATS/HEAD/DEPREL; XPOS mostly `_` |
| UD English-EWT | `DATASETS/parsing/English UD English-EWT/...zip` | train/dev/test | English UPOS/XPOS/FEATS/HEAD/DEPREL |

The same three archives also exist under `DATASETS/POS Tagging/`. **They are duplicate physical resources and must not be counted twice.** No constituency treebank exists anywhere in `DATASETS/`. `benepar` is not installed.

### 6.3 Dataset use decision

- All datasets remain **read-only**. No file is modified or deleted.
- UD archives are read in-memory from ZIP; no permanent extraction into `DATASETS/`.
- Bounded academic experiments may read a capped sample (configurable) for HMM POS/language detection evaluation. This is not production training and must be labelled academic.
- Production paths do **not** train on user PDFs and do not use dataset rows at inference.

---

## 7. Model availability

Registry entries relevant to Phase 06.3:

| ID | Role | Tasks | Licence status | Local weights | Usable now |
|---|---|---|---|---|---|
| `stanza` | PRODUCTION | POS, dependency | VERIFIED | no package, no models | **No** |
| `xlm-roberta-base` | PRODUCTION | NER, POS, classification | NOT_VERIFIED | none | **No** |
| `camelbert-msa` | PRODUCTION | NER | VERIFIED | none | **No** |
| `camembert-base` | PRODUCTION | NER | VERIFIED | none | **No** |
| `benepar` | ACADEMIC | constituency | NOT_VERIFIED | no package, no weights | **No** |

`storage/models/` contains only `.gitkeep`. No Hugging Face cache was found in the project. No model weight may be downloaded automatically. The API/UI must expose `available: false` with install/provisioning instructions.

**Consequence:** the production NER/POS/dependency/constituency engines are implemented as guarded adapters and refusal paths. Real inference is only claimed for rule-based, regex, gazetteer, HMM and heuristic components actually executed by the tests.

---

## 8. Dependency availability (measured)

| Package | Status |
|---|---|
| `nltk` | ABSENT |
| `spacy` | ABSENT |
| `stanza` | ABSENT |
| `torch` | ABSENT |
| `transformers` | ABSENT |
| `datasets` | ABSENT |
| `scikit-learn` | ABSENT |
| `seqeval` | ABSENT |
| `sklearn-crfsuite` | ABSENT |
| `benepar` | ABSENT |
| `langdetect` | ABSENT |
| `numpy` | 2.5.5 present |
| `pandas` / `pyarrow` | 3.1.2 / 26.0.1 present |
| `pypdf`, `pdfplumber`, `pytesseract`, `reportlab`, `python-bidi` | Phase 06.2 versions present |

Installation policy for this phase:

1. Install only lightweight libraries that do not embed model weights: `nltk` (stemmers; WordNet data remains optional) and `spacy` (blank tokenizers + Matcher/PhraseMatcher/DependencyMatcher demos).
2. **Do not** install `torch`, `transformers`, `stanza` or `benepar` in this phase unless a local weight/model provisioning plan exists. They would add hundreds of MB and still cannot run without downloaded weights.
3. **Do not** download NLTK corpora, UD models, Hugging Face weights or datasets. If a resource is absent, return a typed unavailable status with an install hint.
4. If `nltk` or `spacy` installation fails, all code must fall back to stdlib implementations and the reports must say so.

---

## 9. Compatibility problems identified

| ID | Problem | Resolution |
|---|---|---|
| C1 | Task module labels differ from the requested M04–M08 split | Re-label the six existing tasks; keep names/edges |
| C2 | `ModuleResult.input_reference` forbids inline text | Store text output in `data`; keep only document/hash/range references |
| C3 | No transformer/POS weights on disk | Guarded adapters + explicit unavailability; real rule/HMM paths |
| C4 | NER datasets use incompatible label encodings | Explicit per-dataset label maps; unknown labels skipped and counted |
| C5 | UD archives duplicated in two folders | One read-only ZIP loader; deduplicate by archive name/hash |
| C6 | French UD XPOS is mostly `_` | Return `xpos: null` when the corpus/tool does not provide it |
| C7 | No constituency treebank | Benepar adapter refuses; no fabricated tree |
| C8 | spaCy models absent | Use `spacy.blank` only for tokenization/matchers; never claim a trained pipeline |
| C9 | NLTK WordNet corpus absent | Lemmatization returns `wordnet_available=false` and a labelled rule-based fallback |
| C10 | Storing `TextTooShort` as SUCCESS would be misleading | Typed `PARTIAL_SUCCESS`/`FAILED` with explicit code, or structured warning for empty text |
| C11 | UI test asserts exactly 7 tabs | Update to 8 with the new section |
| C12 | API must not block on heavy CPU work | Synchronous FastAPI worker thread + strict text/token limits; no heavy model auto-load |

---

## 10. Implementation plan (incremental, test after each step)

### Step 1 — M04 preprocessing
- Unicode NFC, whitespace, punctuation options, number normalization, abbreviation handling, URL/email/emoji inventory, optional stopwords.
- Arabic: diacritics optional, alef/ya/ta-marbuta normalization, tatweel removal.
- Case folding fr/en as a derived view only.
- Tokenization/sentence segmentation language-aware with abbreviation protection.
- Porter/Snowball/Lancaster stemmers (NLTK when present, documented fallback otherwise).
- WordNet lemmatization if corpus present; rule-based fallback clearly labelled.
- Output original/cleaned/normalized/tokens/sentences/stems/lemmas/stats + transformations.
- Tests: ar/fr/en/mixed, diacritics, URLs, numbers, empty, Unicode.

### Step 2 — M05 language detection
- Script + stopword + diacritic evidence, paragraph-level segmentation.
- Mixed-language reporting, short/empty text, unsupported language.
- `confidence: null` unless a library score exists; `confidence_available=false`.
- Darija warning: MSA is assumed, Darija is not distinguished.
- Tests: ar/fr/en/mixed/short/empty/unsupported.

### Step 3 — M06 NER
- Real regex/gazetteer NER (PER/ORG/LOC/DATE/TIME/MONEY/PERCENT/PRODUCT/EVENT/MISC where supported) with exact char offsets.
- Rule-based, spaCy Matcher/PhraseMatcher, DependencyMatcher demo on constructed docs.
- HMM NER academic implementation (train/predict) with a small synthetic test; optional bounded local-data experiment.
- Optional CRF adapter (refuses if `sklearn-crfsuite` absent).
- Guarded transformer adapter for XLM-R/CAMeLBERT/CamemBERT; no fake predictions.
- Tests: offsets, languages, empty, missing model, dataset schema reader.

### Step 4 — M07 POS
- Rule-based UPOS baseline for ar/fr/en with char offsets.
- HMM POS tagger trained on a bounded UD sample; real accuracy/F1 evaluation on UD test sample.
- Guarded Stanza adapter; no claim if absent.
- Tests: token output schema, UPOS validity, offsets, real HMM evaluation, Stanza refusal.

### Step 5 — M08 parsing
- Guarded Stanza dependency adapter (explicit unavailable status).
- Academic heuristic dependency parser producing valid single-root UD-style arcs, labelled `academic_heuristic`; no UAS/LAS claimed.
- Guarded Benepar constituency adapter; explicit `CONSTITUENCY_UNAVAILABLE` for ar/fr/en until weights exist.
- Tests: arc validity, root uniqueness, head bounds, unavailable statuses.

### Step 6 — API + DAG
- `/api/linguistic/preprocess|language-detection|ner|pos|dependency-parsing|constituency-parsing|analyze`.
- Text or `document_id` input; `ModuleResult` envelope; typed errors; no existing route changes.
- Executors for the six existing linguistic tasks; no executor pretends a model ran.
- Tests: all endpoints, invalid input, document text, unavailable models, DAG.

### Step 7 — Streamlit
- 8th tab « Analyse Linguistique » in French LIGHT MODE.
- Text input, auto/manual language, preprocessing, tokens, stems/lemmas, NER highlights, POS table, dependency tree, constituency status, model/processing info, errors, PDF-text loading.
- Tests: AppTest headless, 8 tabs, no exception, new labels.

### Step 8 — Regression and reports
- Full `pytest -q` (178 + new tests).
- Live API smoke on a free port; Streamlit health check.
- Reports in `ANALYSIS/PHASE_06_3/` written from real runs only.
- Stop before Phase 06.4.

---

## 11. Definition of done for Phase 06.3

- All six linguistic tasks have real executors or explicit refusal executors.
- M04 works fully offline.
- M05 works offline with documented limits.
- M06 has a real rule/regex/gazetteer path and an HMM academic path; transformer path refuses explicitly.
- M07 has a real rule/HMM path with measured accuracy on local UD sample; Stanza path refuses explicitly.
- M08 has a guarded Stanza path and a labelled academic parser; constituency refuses explicitly.
- API and Streamlit work without breaking PDF endpoints.
- 178 existing tests still pass; new tests cover ar/fr/en/mixed/empty/Unicode/model-missing/dataset-missing/API/DAG.
- Course coverage matrix uses only evidence-backed statuses.
- No dataset, weight or previous report is modified.
