# Phase 06.3 — Test report

**Date:** 2026-12-13  
**Environment:** Windows 11, Python 3.12.10, 8 logical cores, ~15.81 GB RAM, no NVIDIA GPU, CPU-only.  
**Interpreter:** `.venv\Scripts\python.exe`  
**Command:** `python -m pytest -q`

---

## 1. Final result

| Metric | Value |
|---|---:|
| Tests collected | 260 |
| Passed | **260** |
| Failed | 0 |
| Errors | 0 |
| Skipped | 0 |
| Previous Phase 06.1/06.2 tests | 178 (all still passing) |
| New Phase 06.3 tests | 82 |

No test was made to pass by weakening an assertion. Real engines were used where they exist; unavailable engines are asserted as explicitly unavailable.

---

## 2. New tests by module

| File | Tests | Focus |
|---|---:|---|
| `tests/test_linguistic_preprocessing.py` | 17 | ar/fr/en/mixed offsets, Unicode, Arabic diacritics/tatweel, digits, URL/email/emoji, punctuation, stopwords, sentence splitting, empty/short, unsupported language, length limit, stemming/lemmatisation provenance |
| `tests/test_linguistic_language.py` | 11 | ar/fr/en detection, no invented confidence, mixed paragraphs, short/empty, unsupported Latin language, manual hint, invalid hint, Darija warning, length limit |
| `tests/test_linguistic_ner.py` | 12 | exact offsets per language, label coverage, production unavailability, auto fallback, real HMM training, documented split, academic demos, empty text, invalid engine, dataset honesty |
| `tests/test_linguistic_pos.py` | 10 | HMM offsets/UPOS validity, Stanza unavailability, Stanza fallback warning, rule fallback, UD evaluation, attached eval, empty text, invalid engine |
| `tests/test_linguistic_parsing.py` | 9 | valid heuristic trees per language, render/validate helpers, Stanza/heuristic capabilities, POS token reuse, empty text, constituency refusal, invalid engine |
| `tests/test_linguistic_pipeline.py` | 9 | complete analysis per language, mixed dominant language, empty text, token/sentence limits, ModuleResult envelopes, DAG execution, missing text skip |
| `tests/test_linguistic_api.py` | 14 | capabilities, datasets/evaluations, preprocess/options, language, NER/POS/dependency routes, NER offsets, constituency SKIPPED, complete analysis, empty text, invalid inputs, PDF-text analysis, missing document 404 |
| **Total new** | **82** | |

`tests/test_ui.py` was updated from 7 to 8 tabs and now asserts the new `_section_linguistic` section and “Analyse Linguistique” label.

---

## 3. Required scenario coverage

| Scenario | Covered by |
|---|---|
| Arabic text | preprocessing, language, NER, POS, parsing, pipeline |
| French text | same + UI default |
| English text | same |
| Mixed language | preprocessing + language + pipeline dominant-language warning |
| Empty text | preprocessing, language, NER, POS, parsing, pipeline, API |
| Short text | language warning, preprocessing warning |
| Unicode / emoji | preprocessing |
| Arabic diacritics / tatweel / alef / ya | preprocessing |
| Punctuation and numbers | preprocessing |
| Long input | preprocessing, language, pipeline, API 413 |
| Invalid input | API extra fields, missing field, invalid enum |
| Missing models | NER production, Stanza POS/dependency, Benepar |
| Missing datasets | dataset status readers report `exists=false` paths safely |
| Unsupported languages | German rejected by API/options, unsupported Latin detection warning |
| CPU / resource limits | settings tests + linguistic token/sentence limits |
| Model-loading errors | guarded adapters catch and report, never crash the request |
| API integration | `tests/test_linguistic_api.py` |
| Orchestrator integration | `tests/test_linguistic_pipeline.py` with a real `TaskGraph` + `Orchestrator` |
| PDF document integration | upload + extract + `/api/linguistic/documents/{id}/analyze` |
| Regression | full suite 260 passed |

---

## 4. Test honesty rules

- No mock is used as performance evidence. The NER/POS metric tests assert real trained HMM bundles and real bounded holdout scores.
- Unavailable engines are tested through their real refusal paths (`STANZA_NOT_INSTALLED`, `BENEPAR_NOT_INSTALLED_OR_NO_WEIGHTS`, `NO_LOCAL_NER_WEIGHTS_OR_LIBRARIES`).
- `confidence=null` is asserted, not a fabricated float.
- `UAS`/`LAS` are asserted to be `null` for the heuristic parser.
- The constituency endpoint is asserted to return `ModuleStatus.SKIPPED`, not a fabricated tree.
- Module labels are asserted to stay compatible with `configs/tasks.yaml`.

---

## 5. Defects found and fixed during implementation

| Defect | Resolution |
|---|---|
| Heuristic parser created a cycle on French/Arabic dates | Head anchors restricted to content words; validation + star fallback added |
| `stanza` engine request resolved to `engine="stanza"` instead of falling back | `resolved` now normalises to `auto` and falls back to HMM with a warning |
| Punctuation-removal expectation was wrong in the first test draft | Test corrected to the actual contract (`Bonjour le monde`) |
| PowerShell `Set-Content` added a UTF-8 BOM to a source file | BOM stripped; `test_all_python_sources_compile` passes |
| Hardcoded `stanza`/`benepar` substrings in settings/UI violated the no-hardcoded-model-id test | Config paths and UI labels renamed; registry-driven resolution preserved |
| `stanza_models_dir` field rename missed the M08 adapter | Updated to `ud_models_dir`; full suite green |

---

## 6. Live smoke checks

### API (uvicorn, port 8123)

| Check | Result |
|---|---|
| `GET /health` | `status=ok`, version `0.1.0` |
| `GET /api/linguistic/capabilities` | languages `ar,fr,en,mixed`; NER `rules`; POS `hmm`; dependency `academic_heuristic`; constituency `false` |
| `POST /api/linguistic/analyze` (French) | 11 tokens, 3 entities, tree valid, six module envelopes returned |

### Streamlit (headless, port 8124)

- `GET /_stcore/health` → HTTP 200 `ok`.
- Headless `AppTest` run: no exception, 8 top-level tabs, French labels present.

---

## 7. Warnings and non-blocking notes

- The full suite completed with **0 failures and no warning summary** in the final run.
- `spacy.blank` emits no trained-pipeline claim; no deprecation or model warning is surfaced by the tests.
- The HMM metric numbers are small-holdout academic results and are reported as such in the dataset report.

---

## 8. Reproduce

```powershell
$env:PYTHONIOENCODING="utf-8"
.\.venv\Scripts\python.exe -m pytest -q
```

Targeted:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_linguistic_preprocessing.py tests/test_linguistic_language.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_linguistic_ner.py tests/test_linguistic_pos.py tests/test_linguistic_parsing.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_linguistic_pipeline.py tests/test_linguistic_api.py tests/test_ui.py -q
```
