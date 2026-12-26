"""Task orchestrator: plan execution with dependency and failure isolation."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Protocol

from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.contracts.module_result import ModuleResult, ModuleStatus
from pdf_nlp_assistant.core.errors import ModuleExecutionError, PdfNlpError
from pdf_nlp_assistant.core.logging_config import get_logger, summarize_for_log
from pdf_nlp_assistant.orchestration.task_graph import ExecutionPlan, PlannedTask

logger = get_logger("orchestrator")


class TaskExecutor(Protocol):
    def __call__(self, task: PlannedTask, context: dict[str, Any]) -> ModuleResult: ...


class ExecutionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution_id: str
    schema_version: str = "1.0"
    order: list[str] = Field(default_factory=list)
    results: list[ModuleResult] = Field(default_factory=list)
    statuses: dict[str, ModuleStatus] = Field(default_factory=dict)
    summary: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    started_at: datetime
    finished_at: datetime

    def result_for(self, task_name: str) -> ModuleResult | None:
        for result in self.results:
            if result.task_id == task_name:
                return result
        return None

    @property
    def all_successful(self) -> bool:
        return all(status == ModuleStatus.SUCCESS for status in self.statuses.values())


class Orchestrator:
    """Executes a validated ``ExecutionPlan``.

    Invariants:
      * a task runs only when all its dependencies succeeded
        (``SUCCESS`` or ``PARTIAL_SUCCESS``);
      * a failure only blocks its transitive dependants, never independent
        branches;
      * a disabled task is skipped with an explicit warning;
      * a missing executor produces a ``SKIPPED`` result (never fake output).
    """

    def __init__(
        self,
        graph,
        executors: dict[str, TaskExecutor] | None = None,
    ) -> None:
        self.graph = graph
        self.executors: dict[str, TaskExecutor] = dict(executors or {})

    def register_executor(self, task_name: str, executor: TaskExecutor) -> None:
        if not self.graph.has(task_name):
            raise PdfNlpError(f"Tache inconnue: {task_name}")
        self.executors[task_name] = executor

    def plan(self, requested: list[str]) -> ExecutionPlan:
        return self.graph.plan(requested)

    def execute(
        self,
        plan: ExecutionPlan,
        *,
        context: dict[str, Any] | None = None,
        execution_id: str | None = None,
    ) -> ExecutionReport:
        started_at = datetime.now(timezone.utc)
        started_monotonic = time.monotonic()
        run_id = execution_id or f"exec-{uuid.uuid4().hex[:12]}"
        run_context: dict[str, Any] = {
            "execution_id": run_id,
            "started_at": started_at.isoformat(),
        }
        run_context.update(context or {})
        run_context.setdefault("results", {})

        results: list[ModuleResult] = []
        statuses: dict[str, ModuleStatus] = {}

        for task in plan.tasks:
            if not task.enabled:
                result = ModuleResult.skipped(
                    task_id=task.name,
                    module_name=task.module,
                    warnings=[
                        f"TASK_DISABLED:{task.name}: tache desactivee par configuration."
                    ],
                    execution_metadata={"skipped_by": "configuration", "order": task.order},
                )
                self._record(result, results, statuses, run_context)
                continue

            blocked = [
                (dependency, statuses.get(dependency))
                for dependency in task.dependencies
                if statuses.get(dependency) not in (ModuleStatus.SUCCESS, ModuleStatus.PARTIAL_SUCCESS)
            ]
            if blocked:
                result = ModuleResult.skipped(
                    task_id=task.name,
                    module_name=task.module,
                    warnings=[
                        "DEPENDENCY_NOT_SATISFIED:"
                        + ",".join(f"{name}={status.value if status else 'MISSING'}" for name, status in blocked)
                    ],
                    execution_metadata={
                        "skipped_by": "dependency",
                        "blocking_dependencies": [name for name, _ in blocked],
                    },
                )
                self._record(result, results, statuses, run_context)
                continue

            executor = self.executors.get(task.name)
            if executor is None:
                result = ModuleResult.skipped(
                    task_id=task.name,
                    module_name=task.module,
                    warnings=[
                        f"NO_EXECUTOR_REGISTERED:{task.name}: aucun executeur enregistre "
                        "(phase 06.1)."
                    ],
                    execution_metadata={"skipped_by": "missing_executor"},
                )
                self._record(result, results, statuses, run_context)
                continue

            try:
                result = executor(task, run_context)
                if not isinstance(result, ModuleResult):
                    raise ModuleExecutionError(
                        f"L'executeur de {task.name} a retourne "
                        f"{type(result).__name__} au lieu de ModuleResult"
                    )
            except PdfNlpError as exc:
                result = ModuleResult.failure(
                    task_id=task.name,
                    module_name=task.module,
                    errors=[f"{exc.code}: {exc.message}"],
                    execution_metadata={"exception": type(exc).__name__, "code": exc.code},
                )
            except Exception as exc:  # noqa: BLE001 - isolation boundary
                logger.exception("Echec isole de la tache %s", task.name)
                result = ModuleResult.failure(
                    task_id=task.name,
                    module_name=task.module,
                    errors=[f"MODULE_EXECUTION_ERROR: {type(exc).__name__}: {exc}"],
                    execution_metadata={
                        "exception": type(exc).__name__,
                        "error_code": "MODULE_EXECUTION_ERROR",
                    },
                )
            self._record(result, results, statuses, run_context)

        finished_at = datetime.now(timezone.utc)
        summary = {status.value: 0 for status in ModuleStatus}
        for status in statuses.values():
            summary[status.value] += 1
        report = ExecutionReport(
            execution_id=run_id,
            order=list(plan.order),
            results=results,
            statuses=statuses,
            summary=summary,
            warnings=list(plan.warnings),
            started_at=started_at,
            finished_at=finished_at,
        )
        logger.info(
            "Execution %s terminee en %.3fs: %s",
            run_id,
            time.monotonic() - started_monotonic,
            summarize_for_log(summary),
        )
        return report

    @staticmethod
    def _record(
        result: ModuleResult,
        results: list[ModuleResult],
        statuses: dict[str, ModuleStatus],
        context: dict[str, Any],
    ) -> None:
        results.append(result)
        statuses[result.task_id] = result.status
        context.setdefault("results", {})[result.task_id] = result
        logger.debug(
            "Tache %s -> %s (model=%s, warnings=%s)",
            result.task_id,
            result.status.value,
            result.model_id,
            summarize_for_log(result.warnings),
        )


def make_success_executor(
    module: str = "test",
    *,
    data: dict[str, Any] | None = None,
    model_id: str | None = None,
) -> Callable[[PlannedTask, dict[str, Any]], ModuleResult]:
    """Helper used by tests and demos to simulate a successful module."""

    def executor(task: PlannedTask, context: dict[str, Any]) -> ModuleResult:
        return ModuleResult.success(
            task_id=task.name,
            module_name=module,
            model_id=model_id,
            data=dict(data or {"task": task.name}),
            execution_metadata={"simulated": True, "execution_id": context.get("execution_id")},
        )

    return executor


def make_failure_executor(
    module: str = "test", *, message: str = "Echec simule"
) -> Callable[[PlannedTask, dict[str, Any]], ModuleResult]:
    def executor(task: PlannedTask, context: dict[str, Any]) -> ModuleResult:
        raise ModuleExecutionError(message)

    return executor
