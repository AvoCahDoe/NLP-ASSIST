"""``ModuleResult``: the single result contract of every pipeline module."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MODULE_RESULT_SCHEMA_VERSION = "1.0"

_FORBIDDEN_INPUT_KEYS = {
    "content",
    "raw_text",
    "text",
    "pdf_bytes",
    "document_text",
    "page_text",
    "full_text",
}


class ModuleStatus(str, Enum):
    SUCCESS = "SUCCESS"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


class ModuleResult(BaseModel):
    """Stable envelope returned by every module execution.

    ``input_reference`` holds *references* (path, hash, page range), never the
    PDF payload itself, so results stay log-safe and serialisable.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = MODULE_RESULT_SCHEMA_VERSION
    task_id: str
    module_name: str
    status: ModuleStatus
    language: str | None = None
    input_reference: dict[str, Any] = Field(default_factory=dict)
    model_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    data: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("task_id", "module_name")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("task_id/module_name ne peuvent pas etre vides")
        return value

    @field_validator("input_reference")
    @classmethod
    def _no_inline_content(cls, value: dict[str, Any]) -> dict[str, Any]:
        forbidden = _FORBIDDEN_INPUT_KEYS.intersection({str(key).lower() for key in value})
        if forbidden:
            raise ValueError(
                "input_reference ne doit contenir que des references, pas de contenu: "
                + ", ".join(sorted(forbidden))
            )
        return value

    @field_validator("metrics")
    @classmethod
    def _finite_metrics(cls, value: dict[str, float]) -> dict[str, float]:
        for key, metric in value.items():
            if metric != metric or metric in (float("inf"), float("-inf")):
                raise ValueError(f"metrique non finie: {key}")
        return value

    @property
    def is_success(self) -> bool:
        return self.status in (ModuleStatus.SUCCESS, ModuleStatus.PARTIAL_SUCCESS)

    @property
    def is_blocking(self) -> bool:
        """A failed or skipped result blocks its dependants."""
        return self.status in (ModuleStatus.FAILED, ModuleStatus.SKIPPED)

    # -- constructors -------------------------------------------------
    @classmethod
    def success(cls, task_id: str, module_name: str, **kwargs: Any) -> "ModuleResult":
        return cls(task_id=task_id, module_name=module_name, status=ModuleStatus.SUCCESS, **kwargs)

    @classmethod
    def partial_success(
        cls, task_id: str, module_name: str, *, warnings: list[str] | None = None, **kwargs: Any
    ) -> "ModuleResult":
        return cls(
            task_id=task_id,
            module_name=module_name,
            status=ModuleStatus.PARTIAL_SUCCESS,
            warnings=warnings or [],
            **kwargs,
        )

    @classmethod
    def failure(
        cls,
        task_id: str,
        module_name: str,
        *,
        errors: list[str] | None = None,
        **kwargs: Any,
    ) -> "ModuleResult":
        return cls(
            task_id=task_id,
            module_name=module_name,
            status=ModuleStatus.FAILED,
            errors=errors or ["Echec du module"],
            **kwargs,
        )

    @classmethod
    def skipped(
        cls,
        task_id: str,
        module_name: str,
        *,
        warnings: list[str] | None = None,
        **kwargs: Any,
    ) -> "ModuleResult":
        return cls(
            task_id=task_id,
            module_name=module_name,
            status=ModuleStatus.SKIPPED,
            warnings=warnings or ["Tache ignoree"],
            **kwargs,
        )
