"""Licence gating: decides whether a model may be used in the active mode.

Resolution of architecture inconsistency C1: ``mBART-50`` is registered as
``LICENSE_PENDING_VERIFICATION`` and is therefore blocked in ``COMMERCIAL``
mode while remaining usable (with a warning) in ``ACADEMIC`` mode.
"""

from __future__ import annotations

from enum import Enum
from typing import Iterable

from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.core.errors import LicenseRestrictionError
from pdf_nlp_assistant.registry.model_registry import ModelRecord


class LicenseMode(str, Enum):
    ACADEMIC = "ACADEMIC"
    NON_COMMERCIAL = "NON_COMMERCIAL"
    COMMERCIAL = "COMMERCIAL"


class LicenseDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    mode: LicenseMode
    allowed: bool
    reason: str
    registry_status: str
    effective_status: str
    commercial_use: bool | None = None
    requires_warning: bool = False
    warnings: list[str] = Field(default_factory=list)

    def to_public_dict(self) -> dict[str, object]:
        data = self.model_dump(mode="json")
        return data


def _effective_status(record: ModelRecord) -> str:
    """Map registry ``NOT_VERIFIED`` onto the public ``LICENSE_UNKNOWN``."""

    if record.license_status == "NOT_VERIFIED":
        return "LICENSE_UNKNOWN"
    return record.license_status


class LicenseGate:
    """Evaluate licences for one mode. Commercial mode is always fail-closed."""

    def __init__(self, mode: LicenseMode | str, *, fail_closed: bool = True) -> None:
        self.mode = LicenseMode(mode)
        self.fail_closed = fail_closed

    # -- evaluation ---------------------------------------------------
    def evaluate(self, record: ModelRecord) -> LicenseDecision:
        status = record.license_status
        effective = _effective_status(record)
        base = {
            "model_id": record.id,
            "mode": self.mode,
            "registry_status": status,
            "effective_status": effective,
            "commercial_use": record.commercial_use,
        }

        if self.mode is LicenseMode.COMMERCIAL:
            if status == "LICENSE_PENDING_VERIFICATION":
                return self._blocked(base, "LICENSE_PENDING_VERIFICATION_COMMERCIAL_BLOCKED")
            if status in {"NOT_VERIFIED", "LICENSE_UNKNOWN"}:
                return self._blocked(base, "LICENSE_UNKNOWN_COMMERCIAL_BLOCKED")
            if record.commercial_use is not True:
                return self._blocked(base, "LICENSE_NON_COMMERCIAL_COMMERCIAL_BLOCKED")
            return LicenseDecision(
                **base,
                allowed=True,
                reason="LICENSE_ALLOWED_COMMERCIAL_PERMISSIVE",
            )

        if self.mode is LicenseMode.NON_COMMERCIAL:
            if status != "VERIFIED":
                if self.fail_closed:
                    return self._blocked(base, "LICENSE_UNVERIFIED_NONCOMMERCIAL_BLOCKED")
                return LicenseDecision(
                    **base,
                    allowed=True,
                    reason="LICENSE_ALLOWED_UNVERIFIED_FAIL_OPEN",
                    requires_warning=True,
                    warnings=[
                        f"{record.id}: licence non verifiee ({effective}) acceptee car "
                        "fail_closed=false en mode NON_COMMERCIAL."
                    ],
                )
            warning = []
            if record.commercial_use is False:
                warning.append(
                    f"{record.id}: licence non commerciale connue ({record.license})."
                )
            return LicenseDecision(
                **base,
                allowed=True,
                reason="LICENSE_ALLOWED_NONCOMMERCIAL_VERIFIED",
                requires_warning=bool(warning),
                warnings=warning,
            )

        # ACADEMIC: everything is allowed, but restrictions are always surfaced.
        warnings: list[str] = []
        if effective != "VERIFIED":
            warnings.append(
                f"{record.id}: licence non verifiee ({effective}); usage academique "
                "uniquement, validation juridique requise avant toute autre usage."
            )
        elif record.commercial_use is False:
            warnings.append(
                f"{record.id}: licence non commerciale ({record.license}); "
                "usage commercial interdit."
            )
        return LicenseDecision(
            **base,
            allowed=True,
            reason="LICENSE_ALLOWED_ACADEMIC",
            requires_warning=bool(warnings),
            warnings=warnings,
        )

    @staticmethod
    def _blocked(base: dict[str, object], reason: str) -> LicenseDecision:
        return LicenseDecision(
            **base,
            allowed=False,
            reason=reason,
            requires_warning=True,
            warnings=[f"Mode {base['mode']}: modele bloque ({reason})."],
        )

    # -- enforcement --------------------------------------------------
    def ensure(self, record: ModelRecord) -> LicenseDecision:
        decision = self.evaluate(record)
        if not decision.allowed:
            raise LicenseRestrictionError(
                f"Le modele {record.id!r} est interdit en mode {self.mode.value} "
                f"({decision.reason}).",
                details=decision.to_public_dict(),
            )
        return decision

    def filter_allowed(self, records: Iterable[ModelRecord]) -> list[ModelRecord]:
        return [record for record in records if self.evaluate(record).allowed]

    def blocked(self, records: Iterable[ModelRecord]) -> list[ModelRecord]:
        return [record for record in records if not self.evaluate(record).allowed]
