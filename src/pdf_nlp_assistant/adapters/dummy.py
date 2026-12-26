"""Placeholder and refusal executors used by the foundation orchestrator.

None of these executors call a model. ``PlaceholderExecutor`` returns a
``SKIPPED`` result carrying an explicit placeholder warning, and
``RefusalExecutor`` documents a deliberately unavailable capability.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pdf_nlp_assistant.contracts.module_result import ModuleResult
from pdf_nlp_assistant.registry.model_registry import ModelRecord

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pdf_nlp_assistant.runtime.model_manager import ModelManager


class PlaceholderExecutor:
    """Callable executor that never produces fake NLP output."""

    def __init__(self, task: str, module: str, *, note: str | None = None) -> None:
        self.task = task
        self.module = module
        self.note = note or "Executeur placeholder de la phase 06.1."

    def __call__(self, planned_task, context: dict[str, Any]) -> ModuleResult:
        return ModuleResult.skipped(
            task_id=planned_task.name,
            module_name=self.module,
            warnings=[f"PLACEHOLDER_EXECUTOR: {self.note}"],
            execution_metadata={
                "placeholder": True,
                "real_inference": False,
                "task": planned_task.name,
                "license_mode": context.get("license_mode"),
            },
        )


class RefusalExecutor:
    """Executor for a capability that is intentionally refused."""

    def __init__(self, task: str, module: str, *, code: str, reason: str) -> None:
        self.task = task
        self.module = module
        self.code = code
        self.reason = reason

    def __call__(self, planned_task, context: dict[str, Any]) -> ModuleResult:
        return ModuleResult.skipped(
            task_id=planned_task.name,
            module_name=self.module,
            warnings=[f"{self.code}: {self.reason}"],
            execution_metadata={
                "placeholder": True,
                "real_inference": False,
                "refusal_code": self.code,
                "reason": self.reason,
            },
        )


class ModelBackedPlaceholderExecutor:
    """Binds a task to a registered model through the ``ModelManager``.

    Loading goes through licence + resource gates. In phase 06.1 the adapter
    is a ``DummyAdapter`` and the result remains explicitly a placeholder.
    """

    def __init__(self, task: str, module: str, model_id: str, manager: ModelManager) -> None:
        self.task = task
        self.module = module
        self.model_id = model_id
        self.manager = manager

    def __call__(self, planned_task, context: dict[str, Any]) -> ModuleResult:
        adapter = self.manager.get_or_load(self.model_id, task_name=planned_task.name)
        adapter.load()
        result = adapter.run(
            planned_task.name,
            {"context": context},
            task_id=planned_task.name,
        )
        return result


def build_default_executors(
    task_definitions,
    manager: ModelManager,
    *,
    unavailable_tasks: dict[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Build the default placeholder executor map for every planned task.

    ``unavailable_tasks`` maps task name -> (code, reason) for capabilities
    that must refuse explicitly (TTS, constituency parsing).
    """

    refusals = unavailable_tasks or {}
    executors: dict[str, Any] = {}
    for definition in task_definitions:
        if definition.name in refusals:
            code, reason = refusals[definition.name]
            executors[definition.name] = RefusalExecutor(
                definition.name, definition.module, code=code, reason=reason
            )
            continue
        models: list[ModelRecord] = [
            record
            for record in manager.registry.production_models_for(definition.name)
            if manager.gate.evaluate(record).allowed
        ]
        if models:
            executors[definition.name] = ModelBackedPlaceholderExecutor(
                definition.name, definition.module, models[0].id, manager
            )
        else:
            executors[definition.name] = PlaceholderExecutor(
                definition.name,
                definition.module,
                note="Aucun modele autorise pour cette tache dans le mode courant.",
            )
    return executors


__all__ = [
    "ModelBackedPlaceholderExecutor",
    "PlaceholderExecutor",
    "RefusalExecutor",
    "build_default_executors",
]
