# `ModuleResult` contract (schema 1.0)

Every module execution returns exactly one `ModuleResult`. The envelope is
stable across modules, languages and later phases. It is defined in
`contracts/module_result.py` with `extra="forbid"`.

## Fields

| Field | Type | Required | Meaning |
|---|---|---|---|
| `schema_version` | `"1.0"` | yes | Contract version |
| `task_id` | string | yes | Task name from the DAG (e.g. `NER`) |
| `module_name` | string | yes | Module/adapter identifier (e.g. `M05`) |
| `status` | enum | yes | `SUCCESS`, `PARTIAL_SUCCESS`, `FAILED`, `SKIPPED` |
| `language` | string/null | no | Detected or requested language (`ar`, `fr`, `en`, `ary`) |
| `input_reference` | object | no | References only: path, hash, page range, URI |
| `model_id` | string/null | no | Registry id, or null for non-model tasks |
| `created_at` | ISO 8601 UTC | yes | Creation timestamp |
| `data` | object | no | Structured output |
| `metrics` | object<string, number> | no | Finite numeric metrics |
| `warnings` | list<string> | no | Non-blocking messages |
| `errors` | list<string> | no | Blocking or diagnostic messages |
| `execution_metadata` | object | no | Device, placeholder flags, refusal code, execution id |

## Example

```json
{
  "schema_version": "1.0",
  "task_id": "NER",
  "module_name": "M05",
  "status": "SUCCESS",
  "language": "fr",
  "input_reference": {
    "path": "storage/uploads/doc.pdf",
    "sha256": "…",
    "pages": "1-4"
  },
  "model_id": "xlm-roberta-base",
  "created_at": "2026-12-12T21:00:00+00:00",
  "data": {"entities": []},
  "metrics": {"precision": 0.0},
  "warnings": [],
  "errors": [],
  "execution_metadata": {"device": "cpu"}
}
```

## Status semantics

| Status | Meaning | Satisfies dependants? |
|---|---|---|
| `SUCCESS` | Complete, valid output | yes |
| `PARTIAL_SUCCESS` | Usable output with documented limits | yes |
| `FAILED` | Blocking failure | no |
| `SKIPPED` | Deliberately not executed | no |

A skipped or failed dependency causes its dependants to be `SKIPPED` with
`DEPENDENCY_NOT_SATISFIED:<dep>=<status>`.

## Constructors

```python
ModuleResult.success("NER", "M05", language="fr", data={...})
ModuleResult.partial_success("OCR", "M02", warnings=["page 3 illisible"])
ModuleResult.failure("TRANSLATION", "M09", errors=["modele indisponible"])
ModuleResult.skipped("TEXT_TO_SPEECH", "M10", warnings=["TTS_DISABLED"])
```

## Invariants enforced by validation

1. `task_id` and `module_name` are non-empty after stripping.
2. `input_reference` cannot contain `content`, `raw_text`, `text`, `pdf_bytes`,
   `document_text`, `page_text` or `full_text`. Use a path/hash reference.
3. `metrics` values must be finite (no `NaN`, no `±inf`).
4. Unknown fields are rejected (schema drift fails loudly).
5. `created_at` defaults to timezone-aware UTC.

## Logging policy

The contract allows `data` to grow (future extraction results), but logs must
never contain full PDF content. `summarize_for_log`:

- truncates strings to 160 characters;
- limits collections to 10 items and depth to 4;
- redacts content-bearing keys (`content`, `text`, `raw_text`, `pdf_bytes`, ...).

Orchestrator logs only task id, status, model id, counts and warnings summary.
The API never returns PDF bytes.

## Versioning

`schema_version` is `"1.0"` in Phase 06.1. A breaking change requires a new
version and a migration note; additive optional fields stay within 1.x.
