"""Core package: errors, settings, logging and asset discovery."""

from pdf_nlp_assistant.core.errors import (
    CapabilityUnavailableError,
    ConfigurationError,
    LicenseRestrictionError,
    ModelNotFoundError,
    ModuleExecutionError,
    PdfNlpError,
    ResourceUnavailableError,
    TaskDependencyError,
)
from pdf_nlp_assistant.core.settings import AppSettings, load_settings

__all__ = [
    "AppSettings",
    "CapabilityUnavailableError",
    "ConfigurationError",
    "LicenseRestrictionError",
    "ModelNotFoundError",
    "ModuleExecutionError",
    "PdfNlpError",
    "ResourceUnavailableError",
    "TaskDependencyError",
    "load_settings",
]
