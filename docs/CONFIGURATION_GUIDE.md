# Configuration guide

All application configuration is declarative, validated with pydantic and
loaded from `configs/app.yaml`. Environment variables override individual YAML
leaves without editing files.

## Precedence

1. `configs/app.yaml` (or the path passed to `load_settings`).
2. `PDFNLP_*` environment variables / `.env` values exported to the process.

There is no hidden third source. Unknown YAML keys are rejected
(`extra="forbid"`), and invalid values raise `ConfigurationError` at startup.

## Environment override syntax

The separator for nested keys is `__`:

```powershell
$env:PDFNLP_LICENSES__MODE = "COMMERCIAL"
$env:PDFNLP_RESOURCES__RAM_SAFETY_MARGIN_GB = "1.5"
$env:PDFNLP_RESOURCES__ALLOW_CUDA = "false"
$env:PDFNLP_API__PORT = "9001"
```

Only leaves already declared in `app.yaml` can be overridden. This prevents
silent typos (`PDFNLP_LICENCE_MODE` does nothing and is not invented as a key).
Booleans accept `1/true/yes/on`; lists accept comma-separated values.

`.env.example` documents the supported variables. The real `.env` is
git-ignored.

## Full reference

### Top level

| Key | Default | Meaning |
|---|---|---|
| `app_name` | `PDF NLP Assistant` | Display name |
| `version` | `0.1.0` | Application version |
| `environment` | `development` | `development`, `test`, `production` |
| `debug` | `false` | Debug flag (never enables fake data) |
| `config_version` | `1.0` | Configuration schema version |

### `storage`

| Key | Default |
|---|---|
| `root` | `storage` |
| `uploads` | `storage/uploads` |
| `processed` | `storage/processed` |
| `results` | `storage/results` |
| `cache` | `storage/cache` |

Relative paths resolve from the project root. `ensure_directories()` creates
them at API startup. Content is runtime data and is git-ignored.

### `logging`

| Key | Default | Meaning |
|---|---|---|
| `level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `dir` | `logs` | Rotating log directory |
| `max_bytes` | `10485760` | 10 MB per file |
| `backup_count` | `5` | Rotated files kept |
| `console` | `true` | Also log to stderr |

The log formatter is UTF-8. A defensive stream handler avoids crashes on
non-UTF-8 Windows consoles. Full PDF content is never logged; payloads are
summarised and content-bearing keys are redacted.

### `limits`

| Key | Default |
|---|---|
| `max_upload_size_mb` | `50` |
| `max_pages` | `500` |
| `task_timeout_seconds` | `300` |

These are declared for later phases; Phase 06.1 does not accept uploads.

### `resources`

| Key | Default | Meaning |
|---|---|---|
| `ram_safety_margin_gb` | `3.0` | Free RAM kept after a model load |
| `max_heavy_models` | `1` | Simultaneous heavy models |
| `max_light_models` | `4` | Simultaneous light models |
| `heavy_model_threshold_mb` | `300.0` | Heavy classification threshold |
| `idle_unload_seconds` | `600` | Idle delay before unload |
| `allow_cuda` | `true` | Permit CUDA when really available |
| `force_cpu` | `false` | Force CPU execution |

`allow_cuda: true` does **not** create a GPU. The resource manager only reports
a GPU when `nvidia-smi` answers. CUDA-only models are refused otherwise.

### `licenses`

| Key | Default | Meaning |
|---|---|---|
| `mode` | `ACADEMIC` | `ACADEMIC`, `NON_COMMERCIAL`, `COMMERCIAL` |
| `fail_closed` | `true` | Block unverified licences in non-commercial modes |

`COMMERCIAL` is always fail-closed regardless of `fail_closed`.

### `models`

| Key | Default | Meaning |
|---|---|---|
| `registry_file` | `configs/models.yaml` | Registry path |
| `task_graph_file` | `configs/tasks.yaml` | DAG path |
| `weights_dir` | `storage/models` | Future weights location (empty) |
| `load_policy` | `lazy` | `lazy` only in this phase |

### `api`

| Key | Default |
|---|---|
| `host` | `127.0.0.1` |
| `port` | `8000` |
| `cors_origins` | `http://127.0.0.1:8501`, `http://localhost:8501` |

### `ui`

| Key | Default |
|---|---|
| `api_base_url` | `http://127.0.0.1:8000` |
| `request_timeout_seconds` | `2.0` |

The Streamlit sidebar lets the user change the API URL at runtime without
editing the file.

## Examples

### Academic mode, CPU only

```yaml
licenses:
  mode: "ACADEMIC"
  fail_closed: true
resources:
  force_cpu: true
  allow_cuda: false
```

### Commercial evaluation

```yaml
licenses:
  mode: "COMMERCIAL"
  fail_closed: true
```

Expected: NLLB-600M, MMS ASR, XTTS-v2 and LayoutLMv3 are blocked because their
verified licences are non-commercial; mBART-50 is blocked as pending; XLM-R is
blocked as unknown. Tesseract, BGE-M3 and BART-large-CNN remain allowed.

## Validation behaviour

| Situation | Result |
|---|---|
| Missing YAML file | `ConfigurationError` with `path` details |
| Invalid YAML | `ConfigurationError` |
| Unknown key | `ConfigurationError` |
| Invalid enum/type | `ConfigurationError` |
| Negative margin | `ConfigurationError` |
| Missing registry file | `ConfigurationError` |
| Invalid model entry | `ConfigurationError` with index |

Configuration is read once per API/UI process. A change requires a restart
(Streamlit re-runs the script on interaction, but the API must be restarted).
