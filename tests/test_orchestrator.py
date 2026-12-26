"""Task DAG planning and orchestration semantics."""

from __future__ import annotations

import pytest

from pdf_nlp_assistant.contracts.module_result import ModuleResult, ModuleStatus
from pdf_nlp_assistant.core.errors import ModuleExecutionError, TaskDependencyError
from pdf_nlp_assistant.orchestration.orchestrator import (
    Orchestrator,
    make_failure_executor,
    make_success_executor,
)
from pdf_nlp_assistant.orchestration.task_graph import TaskDefinition, TaskGraph


def _custom_graph() -> TaskGraph:
    return TaskGraph(
        [
            TaskDefinition(name="A", module="mA"),
            TaskDefinition(name="B", module="mB", dependencies=["A"]),
            TaskDefinition(name="C", module="mC"),
        ]
    )


def test_plan_adds_transitive_dependencies(graph):
    plan = graph.plan(["NER"])
    assert "PDF_UPLOAD" in plan.order
    assert "PDF_EXTRACTION" in plan.order
    assert "TEXT_PREPROCESSING" in plan.order
    assert "LANGUAGE_DETECTION" in plan.order
    assert "NER" in plan.order
    # Pruning: unrelated branches must not be planned.
    assert "SUMMARIZATION" not in plan.order
    assert "TRANSLATION" not in plan.order
    assert "OCR" not in plan.order


def test_plan_marks_dependency_added_tasks(graph):
    plan = graph.plan(["NER"])
    requested = {task.name for task in plan.tasks if task.explicitly_requested}
    added = {task.name for task in plan.tasks if task.added_as_dependency}
    assert requested == {"NER"}
    assert "PDF_EXTRACTION" in added
    assert plan.task("PDF_EXTRACTION").added_as_dependency is True


def test_plan_order_is_topological_and_stable(graph):
    plan = graph.plan(["TRANSLATION", "SUMMARIZATION"])
    for task in plan.tasks:
        task_index = plan.order.index(task.name)
        for dependency in task.dependencies:
            assert plan.order.index(dependency) < task_index
    # Running the same request twice yields the same order.
    assert graph.plan(["TRANSLATION", "SUMMARIZATION"]).order == plan.order


def test_plan_deduplicates_requests(graph):
    plan = graph.plan(["NER", "NER"])
    assert plan.requested == ["NER"]
    assert plan.order.count("NER") == 1


def test_unknown_task_is_rejected(graph):
    with pytest.raises(TaskDependencyError) as excinfo:
        graph.plan(["NOT_A_TASK"])
    assert excinfo.value.details["unknown_tasks"] == ["NOT_A_TASK"]


def test_empty_request_is_rejected(graph):
    with pytest.raises(TaskDependencyError):
        graph.plan([])


def test_disabled_task_is_flagged_in_plan_warnings(graph):
    disabled_graph = TaskGraph([TaskDefinition(name="DISABLED", module="m", enabled=False)])
    plan = disabled_graph.plan(["DISABLED"])
    assert plan.task("DISABLED").enabled is False
    assert any(warning.startswith("TASK_DISABLED:DISABLED") for warning in plan.warnings)


def test_cycle_is_detected():
    with pytest.raises(TaskDependencyError) as excinfo:
        TaskGraph(
            [
                TaskDefinition(name="A", module="m", dependencies=["B"]),
                TaskDefinition(name="B", module="m", dependencies=["A"]),
            ]
        )
    assert "cycle" in str(excinfo.value).lower()
    assert excinfo.value.details["cycle"]


def test_self_dependency_is_rejected():
    with pytest.raises(TaskDependencyError):
        TaskGraph([TaskDefinition(name="A", module="m", dependencies=["A"])])


def test_unknown_dependency_is_rejected():
    with pytest.raises(TaskDependencyError):
        TaskGraph([TaskDefinition(name="A", module="m", dependencies=["Z"])])


def test_duplicate_task_is_rejected():
    with pytest.raises(Exception):
        TaskGraph(
            [
                TaskDefinition(name="A", module="m"),
                TaskDefinition(name="A", module="m"),
            ]
        )


def test_successful_execution_in_order(graph):
    plan = graph.plan(["PDF_EXTRACTION"])
    executors = {
        "PDF_UPLOAD": make_success_executor("M01"),
        "PDF_VALIDATION": make_success_executor("M01"),
        "PDF_METADATA": make_success_executor("M01"),
        "PDF_PAGE_ANALYSIS": make_success_executor("M02"),
        "PDF_EXTRACTION": make_success_executor("M02"),
    }
    report = Orchestrator(graph, executors).execute(plan)
    assert all(status is ModuleStatus.SUCCESS for status in report.statuses.values())
    assert report.summary["SUCCESS"] == 5
    assert report.all_successful is True
    assert [result.task_id for result in report.results] == plan.order


def test_failure_is_isolated_to_dependants():
    graph = _custom_graph()
    plan = graph.plan(["B", "C"])
    executors = {
        "A": make_failure_executor("mA", message="A casse"),
        "B": make_success_executor("mB"),
        "C": make_success_executor("mC"),
    }
    report = Orchestrator(graph, executors).execute(plan)
    assert report.statuses["A"] is ModuleStatus.FAILED
    assert report.statuses["B"] is ModuleStatus.SKIPPED
    assert report.statuses["C"] is ModuleStatus.SUCCESS
    blocked = report.result_for("B")
    assert blocked is not None
    assert any(warning.startswith("DEPENDENCY_NOT_SATISFIED") for warning in blocked.warnings)
    assert "A=FAILED" in blocked.warnings[0]


def test_partial_success_satisfies_dependants():
    graph = _custom_graph()
    plan = graph.plan(["B"])

    def partial(task, context):
        return ModuleResult.partial_success(
            task_id=task.name, module_name="mA", warnings=["partiel"]
        )

    report = Orchestrator(graph, {"A": partial, "B": make_success_executor("mB")}).execute(plan)
    assert report.statuses["A"] is ModuleStatus.PARTIAL_SUCCESS
    assert report.statuses["B"] is ModuleStatus.SUCCESS


def test_unexpected_exception_becomes_failed_result():
    graph = _custom_graph()
    plan = graph.plan(["A"])

    def boom(task, context):
        raise RuntimeError("boom")

    report = Orchestrator(graph, {"A": boom}).execute(plan)
    assert report.statuses["A"] is ModuleStatus.FAILED
    result = report.result_for("A")
    assert result is not None
    assert "MODULE_EXECUTION_ERROR" in result.errors[0]
    assert result.execution_metadata["exception"] == "RuntimeError"


def test_module_execution_error_is_captured():
    graph = _custom_graph()
    report = Orchestrator(graph, {"A": make_failure_executor("mA")}).execute(graph.plan(["A"]))
    result = report.result_for("A")
    assert result is not None
    assert result.status is ModuleStatus.FAILED
    assert result.execution_metadata["code"] == "MODULE_EXECUTION_ERROR"


def test_missing_executor_is_skipped_not_faked():
    graph = _custom_graph()
    report = Orchestrator(graph, {}).execute(graph.plan(["A"]))
    result = report.result_for("A")
    assert result is not None
    assert result.status is ModuleStatus.SKIPPED
    assert any(warning.startswith("NO_EXECUTOR_REGISTERED") for warning in result.warnings)


def test_disabled_task_is_skipped_with_explicit_code(graph):
    disabled_graph = TaskGraph([TaskDefinition(name="DISABLED", module="m", enabled=False)])
    report = Orchestrator(disabled_graph, {}).execute(disabled_graph.plan(["DISABLED"]))
    result = report.result_for("DISABLED")
    assert result is not None
    assert result.status is ModuleStatus.SKIPPED
    assert any(warning.startswith("TASK_DISABLED:DISABLED") for warning in result.warnings)


def test_executor_returning_wrong_type_is_contained():
    graph = _custom_graph()
    report = Orchestrator(graph, {"A": lambda task, context: {"status": "SUCCESS"}}).execute(
        graph.plan(["A"])
    )
    result = report.result_for("A")
    assert result is not None
    assert result.status is ModuleStatus.FAILED
    assert "ModuleResult" in result.errors[0]


def test_run_context_shares_results(graph):
    seen: dict[str, object] = {}

    def executor(task, context):
        seen["results"] = dict(context.get("results", {}))
        seen["execution_id"] = context.get("execution_id")
        return ModuleResult.success(task_id=task.name, module_name=task.module)

    report = Orchestrator(graph, {"PDF_UPLOAD": executor}).execute(
        graph.plan(["PDF_UPLOAD"]), context={"license_mode": "ACADEMIC"}
    )
    assert report.execution_id.startswith("exec-")
    assert seen["execution_id"] == report.execution_id
    assert seen["results"] == {}
