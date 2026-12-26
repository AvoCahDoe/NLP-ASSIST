"""Runtime: hardware detection, resource admission and model lifecycle."""

from pdf_nlp_assistant.runtime.dependencies import (
    NativeDependency,
    detect_native_dependencies,
    native_summary,
)
from pdf_nlp_assistant.runtime.model_manager import ModelManager, build_model_manager
from pdf_nlp_assistant.runtime.resources import (
    HardwareSnapshot,
    LoadedModel,
    ResourceDecision,
    ResourceManager,
    detect_hardware,
)

__all__ = [
    "HardwareSnapshot",
    "LoadedModel",
    "ModelManager",
    "NativeDependency",
    "ResourceDecision",
    "ResourceManager",
    "build_model_manager",
    "detect_hardware",
    "detect_native_dependencies",
    "native_summary",
]
