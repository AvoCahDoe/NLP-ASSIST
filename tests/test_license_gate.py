"""Licence gating across the three modes, including C1 (mBART-50)."""

from __future__ import annotations

import pytest

from pdf_nlp_assistant.core.errors import LicenseRestrictionError
from pdf_nlp_assistant.registry.license_gate import LicenseGate, LicenseMode

CASE_MODELS = ["nllb-600m", "mms-asr", "mms-tts-ara", "layoutlmv3", "mbart-50"]


@pytest.mark.parametrize("model_id", CASE_MODELS)
def test_academic_allows_everything_with_explicit_warnings(registry, model_id):
    gate = LicenseGate("ACADEMIC")
    decision = gate.evaluate(registry.get(model_id))
    assert decision.allowed is True
    assert decision.requires_warning is True
    assert decision.warnings


@pytest.mark.parametrize(
    "model_id",
    ["nllb-600m", "mms-asr", "mms-tts-ara", "layoutlmv3"],
)
def test_non_commercial_allows_verified_non_commercial_models(registry, model_id):
    gate = LicenseGate("NON_COMMERCIAL")
    decision = gate.evaluate(registry.get(model_id))
    assert decision.allowed is True
    assert decision.mode is LicenseMode.NON_COMMERCIAL


def test_non_commercial_blocks_pending_mbart(registry):
    gate = LicenseGate("NON_COMMERCIAL")
    decision = gate.evaluate(registry.get("mbart-50"))
    assert decision.allowed is False
    assert decision.reason == "LICENSE_UNVERIFIED_NONCOMMERCIAL_BLOCKED"
    assert decision.registry_status == "LICENSE_PENDING_VERIFICATION"


@pytest.mark.parametrize(
    ("model_id", "expected_reason"),
    [
        ("nllb-600m", "LICENSE_NON_COMMERCIAL_COMMERCIAL_BLOCKED"),
        ("mms-asr", "LICENSE_NON_COMMERCIAL_COMMERCIAL_BLOCKED"),
        ("mms-tts-ara", "LICENSE_NON_COMMERCIAL_COMMERCIAL_BLOCKED"),
        ("layoutlmv3", "LICENSE_NON_COMMERCIAL_COMMERCIAL_BLOCKED"),
        ("mbart-50", "LICENSE_PENDING_VERIFICATION_COMMERCIAL_BLOCKED"),
    ],
)
def test_commercial_blocks_all_case_models(registry, model_id, expected_reason):
    gate = LicenseGate("COMMERCIAL")
    decision = gate.evaluate(registry.get(model_id))
    assert decision.allowed is False
    assert decision.reason == expected_reason


def test_commercial_blocks_unknown_licence(registry):
    gate = LicenseGate("COMMERCIAL")
    decision = gate.evaluate(registry.get("xlm-roberta-base"))
    assert decision.allowed is False
    assert decision.reason == "LICENSE_UNKNOWN_COMMERCIAL_BLOCKED"
    assert decision.effective_status == "LICENSE_UNKNOWN"


def test_commercial_allows_verified_permissive_model(registry):
    gate = LicenseGate("COMMERCIAL")
    assert gate.evaluate(registry.get("tesseract")).allowed is True
    assert gate.evaluate(registry.get("bge-m3")).allowed is True
    assert gate.evaluate(registry.get("bart-large-cnn")).allowed is True


def test_commercial_is_always_fail_closed(registry):
    gate = LicenseGate("COMMERCIAL", fail_closed=False)
    assert gate.evaluate(registry.get("xlm-roberta-base")).allowed is False
    assert gate.evaluate(registry.get("mbart-50")).allowed is False


def test_non_commercial_fail_open_is_explicit(registry):
    gate = LicenseGate("NON_COMMERCIAL", fail_closed=False)
    decision = gate.evaluate(registry.get("mbart-50"))
    assert decision.allowed is True
    assert decision.reason == "LICENSE_ALLOWED_UNVERIFIED_FAIL_OPEN"
    assert decision.warnings


def test_ensure_raises_license_restriction_with_details(registry):
    gate = LicenseGate("COMMERCIAL")
    with pytest.raises(LicenseRestrictionError) as excinfo:
        gate.ensure(registry.get("nllb-600m"))
    payload = excinfo.value.to_dict()
    assert payload["error"]["code"] == "LICENSE_RESTRICTION"
    assert payload["error"]["details"]["model_id"] == "nllb-600m"


def test_filter_and_blocked_helpers(registry):
    gate = LicenseGate("COMMERCIAL")
    records = [registry.get("tesseract"), registry.get("nllb-600m"), registry.get("mbart-50")]
    allowed = gate.filter_allowed(records)
    blocked = gate.blocked(records)
    assert [record.id for record in allowed] == ["tesseract"]
    assert {record.id for record in blocked} == {"nllb-600m", "mbart-50"}


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError):
        LicenseGate("PUBLIC_DOMAIN")
