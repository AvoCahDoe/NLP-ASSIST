# Model registry guide

The registry is declarative: `configs/models.yaml`. Business code never names a
model; it asks the registry by id or by task. A test enforces this for the
orchestrator, adapters, runtime, API, core and UI modules.

> No entry downloads or loads weights. `storage/models/` is empty.

## Record schema

```yaml
- id: "nllb-600m"                 # stable slug, unique
  display_name: "NLLB-200-distilled-600M"
  kind: MODEL                     # MODEL | LIBRARY | BINARY | ALGORITHM
  role: PRODUCTION                # PRODUCTION | ACADEMIC
  tasks: ["TRANSLATION"]          # task names from configs/tasks.yaml
  architecture: "NLLB encoder-decoder"
  languages: ["ar", "fr", "en", "ary"]
  provider: "Meta AI"
  source: "Hugging Face"
  params: 600000000               # null if unknown
  params_verified: true
  size_mb: 2400.0
  license: "CC-BY-NC-4.0"
  license_status: VERIFIED
  commercial_use: false           # required iff VERIFIED
  memory_est_mb: 3120.0
  device: ["CPU", "CUDA"]
  availability: "not_downloaded"  # not_downloaded | available | installed | not_applicable
  import_name: null
  binary_name: null
  notes: "..."
```

### Field rules

| Field | Rule |
|---|---|
| `id` | Non-empty, no whitespace, unique in the file |
| `kind` | One of `MODEL`, `LIBRARY`, `BINARY`, `ALGORITHM` |
| `role` | One of `PRODUCTION`, `ACADEMIC` |
| `tasks` | Non-empty list |
| `license_status` | `VERIFIED`, `NOT_VERIFIED`, `LICENSE_UNKNOWN`, `LICENSE_PENDING_VERIFICATION` |
| `commercial_use` | Boolean if `VERIFIED`, **must be null otherwise** |
| `memory_est_mb` | `null` or >= 0; null triggers a conservative 512 MB admission |
| `device` | Any of `CPU`, `CUDA`; `["CUDA"]` means CUDA-only |
| `availability` | Informational; `available`/`installed` make `loadable_now` true |

`NOT_VERIFIED` is exposed publicly as `LICENSE_UNKNOWN` through
`effective_license_status`.

## Licence statuses and decisions

| Status | Meaning |
|---|---|
| `VERIFIED` | Licence text checked in `MODEL_LICENSES_AND_PROVENANCE.md` |
| `NOT_VERIFIED` | No verified licence → public `LICENSE_UNKNOWN` |
| `LICENSE_UNKNOWN` | Explicitly unknown (accepted by the gate) |
| `LICENSE_PENDING_VERIFICATION` | Known but unresolved case (C1 mBART-50) |

Decision matrix (see `LicenseGate`):

| Status / commercial flag | ACADEMIC | NON_COMMERCIAL | COMMERCIAL |
|---|---|---|---|
| `VERIFIED` / `true` | allowed | allowed | allowed |
| `VERIFIED` / `false` | allowed + warning | allowed + warning | blocked (`LICENSE_NON_COMMERCIAL_COMMERCIAL_BLOCKED`) |
| `NOT_VERIFIED` / null | allowed + warning | blocked (`LICENSE_UNVERIFIED_NONCOMMERCIAL_BLOCKED`) | blocked (`LICENSE_UNKNOWN_COMMERCIAL_BLOCKED`) |
| `LICENSE_PENDING_VERIFICATION` / null | allowed + warning | blocked | blocked (`LICENSE_PENDING_VERIFICATION_COMMERCIAL_BLOCKED`) |

`fail_closed: false` relaxes only `NON_COMMERCIAL`; `COMMERCIAL` stays closed.
`ModelManager.get_or_load` calls `gate.ensure` before any resource admission, so
a blocked model cannot be loaded accidentally.

## Registry contents (29 entries)

| Category | Entries |
|---|---|
| PDF extraction | pypdf, pdfplumber, pymupdf (academic) |
| OCR | tesseract, paddleocr (academic) |
| Layout / document AI | docling, table-transformer, layoutlmv3 (academic) |
| Embeddings | bge-m3, minilm-multilingual, e5-large (academic), labse (academic) |
| POS / parsing | stanza, benepar (academic) |
| NER / classification | xlm-roberta-base, camelbert-msa, camembert-base, svm-linear |
| Summarisation | bart-large-cnn, mt5-base |
| Translation | nllb-600m, mbart-50, opus-mt-ar-fr (academic) |
| Speech | whisper-small, mms-asr (academic), xtts-v2 (academic), speecht5 (academic), mms-tts (academic) |
| Export | weasyprint |

Counts: **18 production, 11 academic**. Verified licences: 21. Unverified or
pending: 8.

## C1 — mBART-50

```yaml
license_status: "LICENSE_PENDING_VERIFICATION"
commercial_use: null
```

Consequences:

- never loadable in `COMMERCIAL`;
- loadable in `ACADEMIC` with an explicit warning;
- blocked by default in `NON_COMMERCIAL` (fail-closed);
- surfaced by `/models` and `/tasks/plan` feasibility, never silently omitted.

The old architecture reports are not edited; this declaration is the
traceable resolution.

## C2 — incomplete production matrix

`PRODUCTION_MODELS_MATRIX.csv` omitted four entries. They are restored here and
covered by tests:

| Model | Role | Task |
|---|---|---|
| `mt5-base` | PRODUCTION | SUMMARIZATION (Arabic) |
| `opus-mt-ar-fr` | ACADEMIC | TRANSLATION (ar→fr) |
| `svm-linear` | PRODUCTION | CLASSIFICATION (local TF-IDF + SVM) |
| `benepar` | ACADEMIC | CONSTITUENCY_PARSING (English demo) |

`FINAL_MODEL_DECISION_MATRIX.csv` is treated as authoritative over the
incomplete matrix.

## Adding a model

1. Append a record to `configs/models.yaml` with all mandatory fields.
2. If the licence is not verified, use `license_status: "NOT_VERIFIED"` and
   `commercial_use: null`. Never invent a licence.
3. Add it to the relevant task(s) from `configs/tasks.yaml`.
4. Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_registry.py tests\test_license_gate.py -q
```

5. No code change is needed: registry lookup, API output, licence gating and
   feasibility are dynamic.

## What “availability” does not mean

`availability: "not_downloaded"` documents reality. The foundation does not
fetch weights. The UI shows `loadable_now: false` for every model in this phase,
which is correct.
