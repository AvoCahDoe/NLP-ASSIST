# Phase 06.3 — Implementation Verification Report

**Date:** 2026-12-13  
**Scope:** Verification-only review of existing M04–M08 code, models/resources, tests, API, Streamlit UI, task graph, course coverage matrix and phase documentation.  
**Final verdict: NOT VERIFIED**

## 1. Summary

The source tree contains M04 preprocessing, M05 language detection, M06 NER, M07 POS and M08 dependency/constituency parsing, as well as a linguistic pipeline, API router, Streamlit section and dedicated tests. Static inspection confirms substantial offline algorithms and explicit unavailable paths for absent production resources.

This checkout could not execute Python. `.venv\pyvenv.cfg` points to `C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe`, which is absent. The required `.venv\Scripts\python.exe` launcher returned `No Python at '"C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe"'`. `python` and `py` were not found on `PATH`. The same failure prevented all four requested pytest runs from reaching pytest. Consequently, this report does **not** validate runtime behavior, tests, live API responses or Streamlit execution. Previous reports say they passed; those results are historical evidence only.

No application code, existing report, dependency, dataset or model was modified or provisioned. This report is the only new artifact from this verification task.

## 2. M04–M08 implementation status

| Module | Source evidence | Algorithms / inference found in source | Local pretrained model | Verification result |
|---|---|---|---|---|
| M04 Text preprocessing | `src/pdf_nlp_assistant/modules/m04_preprocessing/{preprocessor,normalize,tokenize,stopwords,stem_lemma}.py` | Unicode and Arabic normalization, regex tokenization and sentence splitting, URL/email/emoji inventory, NLTK stemmers when importable, labelled closed-table lemma fallback | None required for core pipeline; WordNet optional | Code exists; runtime and current tests **not verified** |
| M05 Language detection | `src/pdf_nlp_assistant/modules/m05_language/detector.py` | Script, stopword and lexical-marker heuristic; explicitly uncalibrated scores | None | Code exists; runtime and current tests **not verified** |
| M06 NER | `src/pdf_nlp_assistant/modules/m06_ner/{ner,rules,gazetteers,hmm,academic,datasets}.py` | Deterministic rules/regex/gazetteers; bounded first-order HMM path; spaCy blank-pipeline academic matcher path | XLM-R, CAMeLBERT and CamemBERT are not locally provisioned | Fallback/source code exists; inference and current tests **not verified** |
| M07 POS | `src/pdf_nlp_assistant/modules/m07_pos/{tagger,hmm,rules,ud}.py` | Rule UPOS baseline and bounded first-order HMM trained from local UD data; guarded Stanza adapter | No Stanza models found | Fallback/source code exists; inference and current tests **not verified** |
| M08 Parsing | `src/pdf_nlp_assistant/modules/m08_parsing/{dependency,constituency,tree}.py` | Deterministic UD-style dependency tree with structural validation; guarded Stanza/Benepar paths | No Stanza or Benepar weights found | Heuristic/refusal logic exists; current runtime and tests **not verified** |

An existing class or adapter is not evidence of a functioning pretrained model. In particular, source inspection does not support claims of transformer NER, Stanza inference or Benepar constituency inference on this machine. The HMM paths are learned statistical fallbacks using local labelled datasets, not pretrained neural models. The dependency parser is expressly a heuristic and has no UAS/LAS claim.

### Contract, orchestration and error handling (static review)

- `processing/linguistic_pipeline.py` builds `ModuleResult` envelopes and `build_linguistic_executors`; `api/app.py` registers those executors over the existing placeholders. This is evidence of wiring, not evidence that imports or requests currently succeed.
- `api/linguistic.py` serializes single-task results through `ModuleResult.model_dump(mode="json")`; the complete analysis adds task envelopes. The API and pipeline tests contain contract, invalid-input, missing-document and missing-text cases, but could not be run.
- For compatibility, task graph module labels remain M04/M05 for the old task grouping. Tests and source distinguish that `ModuleResult.module_name` from `execution_metadata.implementation_module` (for example NER is graph M05 and implementation M06). This is documented in the implementation report but easy to misread as an M04–M08 mismatch.
- Source contains typed input errors, explicit model-unavailable reasons and constituency `SKIPPED` handling. Error behavior is not runtime-verified in this checkout.

## 3. Model and resource availability

Classification is based on files visible on disk and installed-package metadata, without Python imports (the interpreter is unavailable). “Installed” below therefore means a package directory and/or dist-info exists in the venv, not that it imports successfully.

| Resource | On-disk evidence | Classification |
|---|---|---|
| XLM-R-base | No NER weights under `storage/models`; `transformers`/`torch` package directories not found in `.venv\Lib\site-packages`; no model repository appeared in the inspected top-level Hugging Face cache listing | **NOT_INSTALLED** |
| CAMeLBERT | No local weights; inference libraries absent from the venv listing | **NOT_INSTALLED** |
| CamemBERT | No local weights; inference libraries absent from the venv listing | **NOT_INSTALLED** |
| Stanza Arabic/French/English models | No Stanza package directory and no model files under `storage/models`; UD treebank ZIPs are datasets, not Stanza model weights | **NOT_INSTALLED** |
| Benepar | No package directory or constituency weights under `storage/models` | **NOT_INSTALLED** |
| WordNet corpus | NLTK files/dist-info exist in the venv, but no corpus was found in the checked user and project NLTK data locations; source reports a labelled fallback | **PARTIALLY_AVAILABLE** (NLTK package files found; WordNet corpus not found) |
| NLTK | `nltk` and `nltk-3.10.4.dist-info` exist under `.venv\Lib\site-packages` | **INSTALLED_BUT_IMPORT_UNVERIFIED** |
| spaCy | `spacy` and `spacy-3.8.21.dist-info` exist under `.venv\Lib\site-packages`; no trained pipeline directory was found in the checked `spacy\data` location | **INSTALLED_BUT_IMPORT_UNVERIFIED**; blank pipelines only are claimed |
| `tokenizers` package | No matching package directory found in the venv package listing | **NOT_INSTALLED**; M04 source uses its own tokenizer and does not require it |
| `stanza`, `torch`, `transformers`, `benepar` | No matching package directories found in the venv package listing | **NOT_INSTALLED** |
| Local model root | `storage/models/` contains only `.gitkeep` | No model weights present in project storage |
| Local UD/NER datasets | UD ZIP archives and NER Parquet files exist under `DATASETS/` | Dataset resources available on disk; not equivalent to inference weights |

The Hugging Face hub listing inspected contained a dataset cache reference (`datasets--BEE-spoke-data--govdocs1-pdf-source`) and no model repository at the inspected depth. This is not an exhaustive system-wide cache search. No files were downloaded or opened beyond metadata/listings for this check.

## 4. Test execution results

The project declares `testpaths = ["tests"]` and `addopts = ["-ra"]` in `pyproject.toml`. The prior phase reports identify their interpreter as `.venv\Scripts\python.exe`. Four test runs were attempted with that interpreter:

| Scope | Command attempted | Result |
|---|---|---|
| Phase 06.1 regression tests | `.venv\Scripts\python.exe -m pytest tests/test_api.py tests/test_config_files.py tests/test_environment.py tests/test_license_gate.py tests/test_model_manager.py tests/test_module_result.py tests/test_orchestrator.py tests/test_registry.py tests/test_resources.py tests/test_settings.py tests/test_ui.py -q` | Launcher failed before pytest started: configured base Python is missing |
| Phase 06.2 PDF tests | `.venv\Scripts\python.exe -m pytest tests/test_documents_api.py tests/test_pdf_extraction.py tests/test_pdf_ingestion.py tests/test_pdf_layout.py tests/test_pdf_ocr.py -q` | Launcher failed before pytest started: configured base Python is missing |
| Phase 06.3 linguistic tests | `.venv\Scripts\python.exe -m pytest tests/test_linguistic_preprocessing.py tests/test_linguistic_language.py tests/test_linguistic_ner.py tests/test_linguistic_pos.py tests/test_linguistic_parsing.py tests/test_linguistic_pipeline.py tests/test_linguistic_api.py tests/test_ui.py -q` | Launcher failed before pytest started: configured base Python is missing |
| Full project regression | `.venv\Scripts\python.exe -m pytest -q` | Launcher failed before pytest started: configured base Python is missing |

**Current-run totals:** passed **0**, failed **0**, skipped **0**, warnings **0**; tests collected **0**. These zeros mean pytest never started, not that tests passed. There was one launcher/execution error for each attempted command. The reported historical results—127 passed for 06.1, 178 passed for 06.2, and 260 passed for 06.3—cannot substitute for current execution.

The venv also contains `pytest.exe`, but it is generated for the same broken venv and was not used as a workaround. No system Python was found through `python` or `py` on `PATH`; no installation or environment recreation was attempted.

## 5. Functional, API, UI and PDF validation

### Functional smoke tests

Representative Arabic, French, English and mixed-language cases are present in `tests/test_linguistic_preprocessing.py`, `test_linguistic_language.py`, `test_linguistic_ner.py`, `test_linguistic_pos.py`, `test_linguistic_parsing.py` and `test_linguistic_pipeline.py`. Static inspection confirms these tests assert offsets, selected outputs, language behavior and unavailable-engine handling. None ran in this verification. Therefore preprocessing, detection, NER, POS and parsing outputs are **NOT VERIFIED at runtime**.

### API

The router `src/pdf_nlp_assistant/api/linguistic.py` defines GET routes `/capabilities`, `/datasets`, `/evaluation/ner`, `/evaluation/pos`; POST routes `/preprocess`, `/language`, `/ner`, `/pos`, `/dependency`, `/constituency`, `/analyze`, and `/documents/{document_id}/analyze` under `/api/linguistic`. `tests/test_linguistic_api.py` names coverage for result envelopes, validation, missing models, PDF-text analysis and missing-document 404 behavior. The test client was not executable; there was no live API verification. JSON shapes, status codes and route behavior are **NOT VERIFIED at runtime**.

### Streamlit and PDF regression

`tests/test_ui.py` includes headless `AppTest` coverage for eight tabs, French/light-mode labels and the linguistic section. It could not run. No Streamlit health check or click-through validation was performed. PDF integration tests exist in `tests/test_documents_api.py` and the five PDF test files listed above, but could not run. Continued operation of the Phase 06.2 PDF flow is therefore **NOT VERIFIED** in this run.

## 6. Course coverage matrix review

Reviewed `analysis/PHASE_06_3/PHASE_06_3_COURSE_COVERAGE_MATRIX.csv` (semicolon-delimited). The matrix generally separates rules, bounded HMM experiments and unavailable neural components, which matches the source architecture. Specific review findings:

1. Rows marked `IMPLEMENTED_AND_TESTED` have source and test-file references, but the “tested” claim cannot be reconfirmed because pytest did not start.
2. `AVAILABLE_AS_ACADEMIC_EXPERIMENT` for HMM NER/POS and spaCy matchers is supported by implementation/evaluation code and prior reports, but is not re-executed here. Keep the academic qualifier and historical metric scope explicit.
3. Transformer NER, Stanza POS/dependency and Benepar are correctly marked partial/unavailable in substance: guarded adapters exist, but local packages/weights are missing. They are not functioning pretrained inference capabilities.
4. WordNet is correctly partial; lemmatization falls back to a closed irregular/rule table. Trained spaCy lemmatization, CRF, Bi-LSTM-CRF, DependencyMatcher, XPOS/FEATS prediction, calibrated confidence and UAS/LAS are not implemented as operational trained techniques in the current local resource set.
5. “Production” on the deterministic NER, POS and preprocessing rows describes their intended fallback use; it must not be read as evidence of learned-model accuracy.

No specific matrix row is contradicted by source existence, but its pass/test statuses are **not currently validated**. The matrix needs a fresh run result before its `IMPLEMENTED_AND_TESTED` wording can be treated as current evidence.

## 7. Documentation consistency

| Document | Finding |
|---|---|
| `PHASE_06_3_INITIAL_AUDIT.md` | Dated 2026-12-12; says M04–M08 modules, API, UI and tests are missing and proposes creating them. This conflicts with the current source tree and the later implementation report. |
| `PHASE_06_3_IMPLEMENTATION_REPORT.md` | Dated 2026-12-13; describes M04–M08 and integration as delivered. Its compatibility choice preserves DAG module labels M04/M05 while reporting implementation module IDs in payload metadata. This matches the inspected wiring. |
| `PHASE_06_3_TEST_REPORT.md` | Dated 2026-12-13; claims 260 passed and API/UI smoke checks. This verification could not reproduce those claims because the venv Python is missing. |
| `PHASE_06_3_FINAL_VALIDATION.md` | **Absent** from `analysis/PHASE_06_3/`; the requested comparison document does not exist in this checkout. |
| `PHASE_06_3_COURSE_COVERAGE_MATRIX.csv` | Evidence references are generally present; current “tested” labels cannot be refreshed until tests run. |

The earlier `PHASE_06_3_INITIAL_AUDIT.md` also proposes changing DAG labels, while the later implementation report says labels were deliberately preserved for compatibility. The code uses legacy graph labels in `ModuleResult.module_name` and records the implementation module separately. This is a deliberate documented compatibility choice, but should be kept explicit wherever M04–M08 names are shown.

## 8. Confirmed limitations

- No pretrained neural M06/M07/M08 capability can be confirmed locally; model root is empty and required libraries/models are not installed.
- NLTK and spaCy package files are present but cannot be imported/validated without the configured Python interpreter.
- WordNet corpus was not found in checked local paths; source has a labelled fallback.
- M05 confidence is heuristic, not calibrated; Darija is not distinguished from MSA according to source and existing reports.
- NER/POS HMM metrics in prior reports are bounded in-domain academic measurements, not production accuracy guarantees.
- M08 dependency output is an academic heuristic with structural validation only; UAS/LAS are null. Constituency output must remain explicitly unavailable/skipped.
- No current execution evidence is available for unit tests, smoke tests, API responses, Streamlit rendering or PDF regression.
- The local environment is currently unreproducible via its own venv launcher because its base Python path is stale/missing.

## 9. Recommended targeted corrections

These are recommendations only; no correction was applied.

1. Restore access to the Python 3.12.10 base interpreter at the path in `.venv\pyvenv.cfg`, or approve a controlled venv rebuild. Do not install or provision anything without separate authorization.
2. Once the venv launches, rerun the four commands listed above and capture pass/fail/skip/warning counts and any resource-dependent skips.
3. Only after tests execute, run local API and Streamlit smoke checks and record actual responses; verify representative ar/fr/en/mixed requests and the unavailable-model branches.
4. Reconcile the stale initial audit and the absent final validation report in a later documentation-authorized step. Preserve the current historical documents rather than silently replacing them.
5. Keep course-matrix statuses tied to freshly reproduced tests and distinguish guarded adapters from usable pretrained inference.
6. Do not add claims for transformer, Stanza, Benepar, WordNet or calibrated confidence unless local resources are provisioned and the relevant behavior is verified.

## 10. Verification boundary

This report records static source/file inspection and attempted commands only. No test completed; no API/Streamlit process ran; no output is claimed as a successful current execution. The verdict is **NOT VERIFIED**. Stop here and wait for explicit approval before changing application code, dependencies, data/model resources or existing documentation.
