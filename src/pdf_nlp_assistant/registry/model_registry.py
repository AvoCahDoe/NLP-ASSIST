"""Declarative model registry loaded from ``configs/models.yaml``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pdf_nlp_assistant.core.errors import ConfigurationError, ModelNotFoundError

LicenseStatus = Literal[
    "VERIFIED",
    "NOT_VERIFIED",
    "LICENSE_UNKNOWN",
    "LICENSE_PENDING_VERIFICATION",
]

#: Registry statuses that must never be reported as a verified licence.
UNVERIFIED_STATUSES = frozenset({"NOT_VERIFIED", "LICENSE_UNKNOWN", "LICENSE_PENDING_VERIFICATION"})


class ModelRecord(BaseModel):
    """One model, library, binary or algorithm entry."""

    model_config = ConfigDict(extra="forbid")

    id: str
    display_name: str
    kind: Literal["MODEL", "LIBRARY", "BINARY", "ALGORITHM"]
    role: Literal["PRODUCTION", "ACADEMIC"]
    tasks: list[str] = Field(min_length=1)
    architecture: str | None = None
    languages: list[str] = Field(default_factory=list)
    provider: str
    source: str
    params: int | None = None
    params_verified: bool = False
    size_mb: float | None = None
    license: str | None = None
    license_status: LicenseStatus
    commercial_use: bool | None = None
    memory_est_mb: float | None = None
    device: list[str] = Field(default_factory=lambda: ["CPU"])
    availability: str = "not_downloaded"
    import_name: str | None = None
    binary_name: str | None = None
    notes: str | None = None

    @field_validator("id")
    @classmethod
    def _slug(cls, value: str) -> str:
        if not value or any(char.isspace() for char in value):
            raise ValueError(f"identifiant de modele invalide: {value!r}")
        return value

    @field_validator("size_mb", "memory_est_mb")
    @classmethod
    def _non_negative(cls, value: float | None) -> float | None:
        if value is not None and value < 0:
            raise ValueError("les tailles memoire doivent etre >= 0")
        return value

    @model_validator(mode="after")
    def _license_coherence(self) -> "ModelRecord":
        if self.license_status == "VERIFIED" and self.commercial_use is None:
            raise ValueError(
                f"{self.id}: commercial_use doit etre renseigne quand la licence est VERIFIED"
            )
        if self.license_status != "VERIFIED" and self.commercial_use is not None:
            raise ValueError(
                f"{self.id}: commercial_use doit rester null tant que la licence n'est pas VERIFIED"
            )
        return self

    def is_heavy(self, threshold_mb: float) -> bool:
        return self.memory_est_mb is not None and self.memory_est_mb >= threshold_mb

    def requires_cuda_only(self) -> bool:
        devices = {device.upper() for device in self.device}
        return bool(devices) and devices == {"CUDA"}

    def supports_cpu(self) -> bool:
        return "CPU" in {device.upper() for device in self.device}

    def to_public_dict(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        data["effective_license_status"] = (
            "LICENSE_UNKNOWN" if self.license_status == "NOT_VERIFIED" else self.license_status
        )
        data["verified_license"] = self.license_status == "VERIFIED"
        return data


class ModelRegistry:
    """Read-only, validated view over the declarative registry."""

    def __init__(self, records: list[ModelRecord], *, source: str = "<memory>") -> None:
        self._records = records
        self.source = source
        self._by_id: dict[str, ModelRecord] = {}
        for record in records:
            if record.id in self._by_id:
                raise ConfigurationError(
                    f"Identifiant de modele duplique dans le registre: {record.id}",
                    details={"source": source},
                )
            self._by_id[record.id] = record

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelRegistry":
        registry_path = Path(path)
        if not registry_path.exists():
            raise ConfigurationError(
                f"Registre de modeles introuvable: {registry_path}",
                details={"path": str(registry_path)},
            )
        try:
            raw = yaml.safe_load(registry_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:  # pragma: no cover - defensive
            raise ConfigurationError(f"Registre illisible: {exc}") from exc
        entries = raw.get("models")
        if not isinstance(entries, list) or not entries:
            raise ConfigurationError(
                "Le registre doit contenir une liste 'models' non vide",
                details={"path": str(registry_path)},
            )
        records: list[ModelRecord] = []
        for index, entry in enumerate(entries):
            try:
                records.append(ModelRecord.model_validate(entry))
            except Exception as exc:
                raise ConfigurationError(
                    f"Entree de modele invalide a l'index {index}: {exc}",
                    details={"path": str(registry_path), "index": index},
                ) from exc
        return cls(records, source=str(registry_path))

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self):
        return iter(self._records)

    def all(self, *, role: str | None = None) -> list[ModelRecord]:
        if role is None:
            return list(self._records)
        return [record for record in self._records if record.role == role]

    def get(self, model_id: str) -> ModelRecord:
        try:
            return self._by_id[model_id]
        except KeyError as exc:
            raise ModelNotFoundError(model_id) from exc

    def maybe_get(self, model_id: str) -> ModelRecord | None:
        return self._by_id.get(model_id)

    def ids(self) -> list[str]:
        return [record.id for record in self._records]

    def by_task(self, task: str, *, role: str | None = None) -> list[ModelRecord]:
        return [
            record
            for record in self._records
            if task in record.tasks and (role is None or record.role == role)
        ]

    def production_models_for(self, task: str) -> list[ModelRecord]:
        return self.by_task(task, role="PRODUCTION")

    def counts(self) -> dict[str, int]:
        production = sum(1 for record in self._records if record.role == "PRODUCTION")
        return {
            "total": len(self._records),
            "production": production,
            "academic": len(self._records) - production,
            "verified_license": sum(
                1 for record in self._records if record.license_status == "VERIFIED"
            ),
            "unverified_license": sum(
                1 for record in self._records if record.license_status in UNVERIFIED_STATUSES
            ),
        }

    def task_names(self) -> list[str]:
        names: list[str] = []
        for record in self._records:
            for task in record.tasks:
                if task not in names:
                    names.append(task)
        return names
