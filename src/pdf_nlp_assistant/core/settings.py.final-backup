"""Configuration loading with YAML defaults and ``PDFNLP_*`` env overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Mapping

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pdf_nlp_assistant.core.errors import ConfigurationError

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_PREFIX = "PDFNLP_"


class StorageSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root: str = "storage"
    uploads: str = "storage/uploads"
    processed: str = "storage/processed"
    results: str = "storage/results"
    cache: str = "storage/cache"
    temp: str = "storage/temp"


class LoggingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    dir: str = "logs"
    max_bytes: int = 10 * 1024 * 1024
    backup_count: int = 5
    console: bool = True

    @field_validator("max_bytes")
    @classmethod
    def _positive_bytes(cls, value: int) -> int:
        if value < 1024:
            raise ValueError("logging.max_bytes doit etre >= 1024")
        return value


class LimitsSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_upload_size_mb: int = 50
    max_pages: int = 500
    task_timeout_seconds: int = 300


class ResourceSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ram_safety_margin_gb: float = 3.0
    max_heavy_models: int = 1
    max_light_models: int = 4
    heavy_model_threshold_mb: float = 300.0
    idle_unload_seconds: int = 600
    allow_cuda: bool = True
    force_cpu: bool = False

    @field_validator("max_heavy_models", "max_light_models")
    @classmethod
    def _positive_slots(cls, value: int) -> int:
        if value < 1:
            raise ValueError("le nombre de slots doit etre >= 1")
        return value

    @field_validator("ram_safety_margin_gb")
    @classmethod
    def _non_negative_margin(cls, value: float) -> float:
        if value < 0:
            raise ValueError("ram_safety_margin_gb doit etre >= 0")
        return value


class LicenseSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["ACADEMIC", "NON_COMMERCIAL", "COMMERCIAL"] = "ACADEMIC"
    fail_closed: bool = True


class ModelsSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    registry_file: str = "configs/models.yaml"
    task_graph_file: str = "configs/tasks.yaml"
    weights_dir: str = "storage/models"
    load_policy: Literal["lazy", "eager"] = "lazy"


class ApiSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:8501", "http://localhost:8501"]
    )


class UiSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_base_url: str = "http://127.0.0.1:8000"
    request_timeout_seconds: float = 2.0


class PdfSettings(BaseModel):
    """PDF/OCR/layout limits for Phase 06.2 (CPU-first, page by page)."""

    model_config = ConfigDict(extra="forbid")

    default_ocr_dpi: int = 300
    max_ocr_dpi: int = 400
    max_image_pixels: int = 40_000_000
    min_native_chars: int = 25
    scanned_max_chars: int = 20
    max_ocr_pages_per_run: int = 100
    ocr_timeout_seconds: int = 120
    page_batch_size: int = 4
    temp_retention_hours: int = 24
    max_tables_per_page: int = 20
    max_table_rows: int = 500
    max_table_columns: int = 50
    max_words_per_page: int = 20_000
    max_layout_elements_per_page: int = 5_000
    enable_docling: bool = False
    allow_encrypted: bool = False
    tesseract_executable: str | None = None
    tessdata_dir: str | None = None

    @field_validator("default_ocr_dpi", "max_ocr_dpi")
    @classmethod
    def _dpi_range(cls, value: int) -> int:
        if not 72 <= value <= 600:
            raise ValueError("le DPI doit etre compris entre 72 et 600")
        return value

    @field_validator(
        "max_image_pixels",
        "min_native_chars",
        "scanned_max_chars",
        "max_ocr_pages_per_run",
        "ocr_timeout_seconds",
        "page_batch_size",
        "temp_retention_hours",
        "max_tables_per_page",
        "max_table_rows",
        "max_table_columns",
        "max_words_per_page",
        "max_layout_elements_per_page",
    )
    @classmethod
    def _positive_values(cls, value: int) -> int:
        if value < 1:
            raise ValueError("les limites PDF doivent etre >= 1")
        return value

    @model_validator(mode="after")
    def _dpi_coherence(self) -> "PdfSettings":
        if self.default_ocr_dpi > self.max_ocr_dpi:
            raise ValueError("default_ocr_dpi ne peut pas depasser max_ocr_dpi")
        return self


class LinguisticSettings(BaseModel):
    """CPU-first limits and options for the Phase 06.3 linguistic modules.

    These limits are deliberately conservative: the machine has 8 logical
    cores, about 16 GB RAM and no GPU. Every pretrained model stays optional;
    nothing here triggers a download.
    """

    model_config = ConfigDict(extra="forbid")

    max_text_chars: int = 50_000
    max_tokens: int = 12_000
    max_sentences: int = 2_000
    max_paragraphs: int = 500
    min_language_chars: int = 20
    hmm_pos_train_sentences: int = 800
    hmm_pos_eval_sentences: int = 300
    hmm_ner_train_rows: int = 700
    hmm_ner_eval_rows: int = 85
    enable_hmm_pos: bool = True
    enable_hmm_ner_academic: bool = True
    enable_spacy_demos: bool = True
    arabic_remove_diacritics: bool = True
    arabic_normalize_alef: bool = True
    arabic_normalize_ya: bool = True
    arabic_normalize_ta_marbuta: bool = False
    arabic_normalize_hamza: bool = False
    remove_stopwords_default: bool = False
    ud_models_dir: str = "storage/models/ud"
    ner_weights_dir: str = "storage/models/ner"
    constituency_weights_dir: str = "storage/models/constituency"
    ner_datasets_dir: str = "DATASETS/NER"
    ud_datasets_dir: str = "DATASETS/parsing"

    @field_validator(
        "max_text_chars",
        "max_tokens",
        "max_sentences",
        "max_paragraphs",
        "min_language_chars",
        "hmm_pos_train_sentences",
        "hmm_pos_eval_sentences",
        "hmm_ner_train_rows",
        "hmm_ner_eval_rows",
    )
    @classmethod
    def _positive_linguistic_limits(cls, value: int) -> int:
        if value < 1:
            raise ValueError("les limites linguistiques doivent etre >= 1")
        return value


class GenerationSettings(BaseModel):
    """Resource bounds for local summarization and translation requests."""

    model_config = ConfigDict(extra="forbid")

    max_summarization_chars: int = 300_000
    summary_chunk_sentences: int = 80
    summary_max_sentences: int = 100
    max_translation_chars: int = 200_000
    translation_chunk_chars: int = 1_500
    translation_batch_size: int = 4
    translation_max_chunks: int = 500

    @field_validator(
        "max_summarization_chars", "summary_chunk_sentences", "summary_max_sentences",
        "max_translation_chars", "translation_chunk_chars", "translation_batch_size",
        "translation_max_chunks",
    )
    @classmethod
    def _positive_generation_bounds(cls, value: int) -> int:
        if value < 1:
            raise ValueError("generation limits must be positive")
        return value


class SpeechSettings(BaseModel):
    """Audio upload and CPU inference guardrails."""

    model_config = ConfigDict(extra="forbid")

    max_audio_upload_mb: int = 50
    max_audio_duration_seconds: int = 1800
    min_sample_rate_hz: int = 8000
    max_sample_rate_hz: int = 192000
    max_audio_channels: int = 2
    cpu_threads: int = 4
    allowed_formats: list[str] = Field(default_factory=lambda: ["wav", "mp3", "flac", "m4a"])

    @field_validator("max_audio_upload_mb", "max_audio_duration_seconds", "min_sample_rate_hz", "max_sample_rate_hz", "max_audio_channels", "cpu_threads")
    @classmethod
    def _positive_speech_limits(cls, value: int) -> int:
        if value < 1:
            raise ValueError("speech limits must be positive")
        return value

    @model_validator(mode="after")
    def _coherent_rates(self) -> "SpeechSettings":
        if self.min_sample_rate_hz > self.max_sample_rate_hz:
            raise ValueError("minimum sample rate must not exceed maximum")
        return self


class AppSettings(BaseModel):
    """Validated application configuration."""

    model_config = ConfigDict(extra="forbid")

    app_name: str = "PDF NLP Assistant"
    version: str = "0.1.0"
    environment: Literal["development", "test", "production"] = "development"
    debug: bool = False
    config_version: str = "1.0"

    storage: StorageSettings = Field(default_factory=StorageSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    limits: LimitsSettings = Field(default_factory=LimitsSettings)
    resources: ResourceSettings = Field(default_factory=ResourceSettings)
    licenses: LicenseSettings = Field(default_factory=LicenseSettings)
    models: ModelsSettings = Field(default_factory=ModelsSettings)
    api: ApiSettings = Field(default_factory=ApiSettings)
    ui: UiSettings = Field(default_factory=UiSettings)
    pdf: PdfSettings = Field(default_factory=PdfSettings)
    linguistic: LinguisticSettings = Field(default_factory=LinguisticSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    speech: SpeechSettings = Field(default_factory=SpeechSettings)

    project_root: Path = Field(default=DEFAULT_PROJECT_ROOT, exclude=True)

    # -- path helpers -------------------------------------------------
    def resolve_path(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return (self.project_root / path).resolve()

    def storage_dir(self, name: str = "root") -> Path:
        return self.resolve_path(getattr(self.storage, name))

    def models_file(self) -> Path:
        return self.resolve_path(self.models.registry_file)

    def tasks_file(self) -> Path:
        return self.resolve_path(self.models.task_graph_file)

    def log_dir(self) -> Path:
        return self.resolve_path(self.logging.dir)

    def ensure_directories(self) -> None:
        for path in (
            self.storage_dir("root"),
            self.storage_dir("uploads"),
            self.storage_dir("processed"),
            self.storage_dir("results"),
            self.storage_dir("cache"),
            self.storage_dir("temp"),
            self.resolve_path(self.models.weights_dir),
            self.log_dir(),
        ):
            path.mkdir(parents=True, exist_ok=True)


def project_root() -> Path:
    override = os.environ.get(f"{ENV_PREFIX}PROJECT_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return DEFAULT_PROJECT_ROOT


def _coerce(existing: Any, raw: str) -> Any:
    if isinstance(existing, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(existing, int) and not isinstance(existing, bool):
        return int(raw)
    if isinstance(existing, float):
        return float(raw)
    if isinstance(existing, list):
        return [item.strip() for item in raw.split(",") if item.strip()]
    return raw


def apply_env_overrides(
    data: dict[str, Any],
    environ: Mapping[str, str] | None = None,
    prefix: str = ENV_PREFIX,
) -> dict[str, Any]:
    """Override YAML leaves with ``PDFNLP_SECTION__KEY`` variables.

    Only leaves already declared in the YAML file are overridable. This keeps
    the configuration surface explicit and prevents silent typo variables.
    """

    env = os.environ if environ is None else environ
    declared: list[tuple[str, ...]] = []

    def walk(node: Any, path: tuple[str, ...]) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, path + (str(key),))
        else:
            declared.append(path)

    walk(data, ())

    for path in declared:
        env_key = prefix + "__".join(part.upper() for part in path)
        if env_key not in env:
            continue
        current: Any = data
        for part in path[:-1]:
            current = current[part]
        current[path[-1]] = _coerce(current[path[-1]], env[env_key])
    return data


def load_settings(
    path: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    root: str | Path | None = None,
) -> AppSettings:
    """Load and validate ``configs/app.yaml``.

    Raises:
        ConfigurationError: when the file is missing, unreadable or invalid.
    """

    base = Path(root).resolve() if root is not None else project_root()
    config_path = Path(path) if path is not None else base / "configs" / "app.yaml"
    if not config_path.is_absolute():
        config_path = (base / config_path).resolve()

    if not config_path.exists():
        raise ConfigurationError(
            f"Fichier de configuration introuvable: {config_path}",
            details={"path": str(config_path)},
        )

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:  # pragma: no cover - defensive
        raise ConfigurationError(
            f"Impossible de lire la configuration: {exc}",
            details={"path": str(config_path)},
        ) from exc

    if not isinstance(raw, dict):
        raise ConfigurationError(
            "La configuration racine doit etre un objet YAML",
            details={"path": str(config_path)},
        )

    data = apply_env_overrides(raw, environ)
    data["project_root"] = base
    try:
        return AppSettings.model_validate(data)
    except Exception as exc:  # pydantic.ValidationError
        raise ConfigurationError(
            f"Configuration invalide: {exc}",
            details={"path": str(config_path)},
        ) from exc
