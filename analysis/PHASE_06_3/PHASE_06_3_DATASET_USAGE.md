# Phase 06.3 — Dataset usage report

**Date:** 2026-12-13  
**Policy:** `DATASETS/` is read-only. Nothing was downloaded, modified, extracted permanently, trained from scratch at scale or fine-tuned. No dataset row is used at production inference.

---

## 1. Verified inventory

### 1.1 NER datasets

| Dataset | Files | Rows (verified) | Schema | Use in Phase 06.3 |
|---|---:|---:|---|---|
| AdminSet-NER | 2 | 729 train / 85 eval | `tokens`, `ner_tags` BIO strings (`O`, `B/I-PER`, `B/I-ORG`, `B/I-LOC`) | HMM NER train/eval for French |
| ANERCorp | 1 | 25,008 token rows | `word`, `tag` BIO strings (`B/I-PERS`, `B/I-LOC`, `B/I-ORG`, `B/I-MISC`) | HMM NER train/qualitative eval for Arabic |
| FrenchNER 4 Entities | 2 | 24,131 / 31,885 | `tokens`, `ner_tags` integer ids, `dataset` | Inspected only; **not** used for supervised evaluation |
| OpenNER 1.0 | 8 | Arabic 1,328 / 710 / 605; English 12,543 / 2,001 / 2,077; Romanian 9,000 / 2,000 | `id`, `tokens`, `ner_tags` integer ids, 115 labels | External benchmark only after leakage handling; **not** used for in-domain claims |

Key facts:

- Labels were read from the actual files. No label name was assumed.
- AdminSet and ANERCorp expose explicit BIO strings and were mapped with verified tables.
- FrenchNER stores integer ids without embedded label names in the local Parquet shards. Any id → label mapping would be a guess, so it is reported as **unusable for supervised evaluation**.
- OpenNER mixes source corpora and languages (Arabic, English, Romanian). Romanian shards are never counted as Arabic or English. OpenNER is excluded from the Phase 06.3 accuracy claims to avoid leakage and domain mixing.

### 1.2 UD treebanks

| Language | Archive | Used members | Content |
|---|---|---|---|
| ar | `DATASETS/parsing/Arabic UD Arabic-PADT/UD_Arabic-PADT-master.zip` | `ar_padt-ud-train/dev/test.conllu` | UPOS, XPOS, FEATS, HEAD, DEPREL |
| fr | `DATASETS/parsing/French UD French-GSD/UD_French-GSD-master.zip` | `fr_gsd-ud-train/dev/test.conllu` | UPOS, FEATS, HEAD, DEPREL; XPOS mostly `_` |
| en | `DATASETS/parsing/English UD English-EWT/UD_English-EWT-master.zip` | `en_ewt-ud-train/dev/test.conllu` | UPOS, XPOS, FEATS, HEAD, DEPREL |

The same archives also exist under `DATASETS/POS Tagging/`. They are duplicate physical resources and were **not counted twice**. The ZIP files are read in memory; nothing is extracted into `DATASETS/`.

No constituency treebank exists anywhere in `DATASETS/`.

---

## 2. Exact splits used for evaluation

### 2.1 HMM NER

| Language | Training | Evaluation | Metric scope |
|---|---|---|---|
| fr | AdminSet-NER, first 700 rows (44,577 tokens) | AdminSet-NER, 85 rows | `in_domain_holdout` |
| ar | ANERCorp, first 700 sentences | ANERCorp, next 85 sentences | `in_domain_holdout` |

The split is file-order based and bounded by configuration (`hmm_ner_train_rows=700`, `hmm_ner_eval_rows=85`). It is a small **in-domain holdout**, not a cross-domain benchmark.

Results:

| Language | Micro P | Micro R | Micro F1 | Macro F1 |
|---|---:|---:|---:|---:|
| fr | 0.3734 | 0.4783 | 0.4194 | 0.3315 |
| ar | 0.2033 | 0.2217 | 0.2121 | 0.2049 |

Per-label French F1: PERSON 0.6646, ORGANIZATION 0.2975, LOCATION 0.0323.  
Per-label Arabic F1: LOCATION 0.4158, ORGANIZATION 0.1782, PERSON 0.2011, MISC 0.0247.

### 2.2 HMM POS

| Language | Training | Evaluation | Tokens scored |
|---|---|---|---|
| ar | UD Arabic-PADT train, first 800 sentences | dev + test, first 300 sentences | 9,558 |
| fr | UD French-GSD train, first 800 sentences | dev + test, first 300 sentences | 7,345 |
| en | UD English-EWT train, first 800 sentences | dev + test, first 300 sentences | 5,708 |

Results:

| Language | Accuracy | Macro F1 |
|---|---:|---:|
| ar | 0.8399 | 0.6976 |
| fr | 0.8521 | 0.7614 |
| en | 0.8238 | 0.6761 |

Metric scope: token-level UPOS, `in_domain_holdout`, bounded first-N sample. These numbers are **not** directly comparable to full-treebank published results.

---

## 3. Leakage and fairness controls

- Training and evaluation files are disjoint for AdminSet (two physical shards) and for ANERCorp (first 700 vs next 85 sentences in file order).
- UD train vs dev/test are the official disjoint members of each archive.
- No test sentence was used to fit the HMM.
- No user PDF text is added to any training set.
- No production model was trained or fine-tuned on these datasets.
- OpenNER is excluded from in-domain claims because it aggregates multiple corpora and languages; using it without leakage handling would overstate performance.
- FrenchNER is excluded because a verified integer → label mapping is absent.
- Romanian OpenNER shards are never merged into Arabic or English counts.

---

## 4. What each dataset is used for in the code

| Dataset | Code reference | Use |
|---|---|---|
| AdminSet-NER | `m06_ner/datasets.py::load_admin_set` | Bounded HMM NER training/evaluation |
| ANERCorp | `m06_ner/datasets.py::load_aner_corp` | Bounded HMM NER training/evaluation |
| FrenchNER 4 Entities | `m06_ner/datasets.py::french_ner_status` | Status inspection only |
| OpenNER 1.0 | `m06_ner/datasets.py::openner_status` | Status inspection only |
| UD ar/fr/en | `m07_pos/ud.py::iter_conllu_sentences` | Bounded HMM POS training/evaluation |
| UD archives | `m08_parsing` (availability only) | No depparse training; Stanza would consume them if installed |

---

## 5. Dataset-related API output

`GET /api/linguistic/datasets` returns the real inventory and the usage map, including:

- `used_for_training_or_eval` per NER dataset;
- `openner.label_count = 115` and its external-benchmark-only usage;
- `french_ner.usable_for_supervised_eval = false` and the reason;
- `policy = "No dataset is downloaded. DATASETS/ is read-only. No transformer is trained or fine-tuned."`

`GET /api/linguistic/evaluation/ner` and `/api/linguistic/evaluation/pos` expose the splits and metrics above.

---

## 6. Reproducibility

The evaluations are deterministic for a fixed file order and configuration:

```powershell
$env:PYTHONIOENCODING="utf-8"
.\.venv\Scripts\python.exe -m pytest tests/test_linguistic_ner.py tests/test_linguistic_pos.py -q
```

The HMM bundles are `lru_cache`d per process; a fresh process retrains from the same bounded splits.
