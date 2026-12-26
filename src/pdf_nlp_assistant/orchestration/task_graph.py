"""Task DAG loaded from ``configs/tasks.yaml`` with pruning and cycle checks."""

from __future__ import annotations

import heapq
from pathlib import Path
from typing import Iterable

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from pdf_nlp_assistant.core.errors import ConfigurationError, TaskDependencyError


class TaskDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    module: str
    description: str = ""
    dependencies: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    enabled: bool = True

    @field_validator("name", "module")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("name/module ne peuvent pas etre vides")
        return value


class PlannedTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    module: str
    description: str = ""
    dependencies: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    enabled: bool = True
    order: int = 0
    explicitly_requested: bool = False
    added_as_dependency: bool = False


class ExecutionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    requested: list[str] = Field(default_factory=list)
    order: list[str] = Field(default_factory=list)
    tasks: list[PlannedTask] = Field(default_factory=list)
    edges: list[tuple[str, str]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    source: str = "<memory>"

    def task(self, name: str) -> PlannedTask:
        for task in self.tasks:
            if task.name == name:
                return task
        raise TaskDependencyError(f"Tache absente du plan: {name}")

    def dependencies_of(self, name: str) -> list[str]:
        return list(self.task(name).dependencies)

    def to_public_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class TaskGraph:
    """Validated DAG of processing tasks."""

    def __init__(self, definitions: Iterable[TaskDefinition], *, source: str = "<memory>") -> None:
        self._definitions: dict[str, TaskDefinition] = {}
        self._declaration_order: dict[str, int] = {}
        for index, definition in enumerate(definitions):
            if definition.name in self._definitions:
                raise ConfigurationError(
                    f"Tache dupliquee dans le graphe: {definition.name}",
                    details={"source": source},
                )
            self._definitions[definition.name] = definition
            self._declaration_order[definition.name] = index
        self.source = source
        self._validate_dependencies()
        self._topological_order = self._compute_topological_order()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TaskGraph":
        graph_path = Path(path)
        if not graph_path.exists():
            raise ConfigurationError(
                f"Graphe de taches introuvable: {graph_path}",
                details={"path": str(graph_path)},
            )
        try:
            raw = yaml.safe_load(graph_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:  # pragma: no cover - defensive
            raise ConfigurationError(f"Graphe de taches illisible: {exc}") from exc
        entries = raw.get("tasks")
        if not isinstance(entries, list) or not entries:
            raise ConfigurationError("Le graphe doit contenir une liste 'tasks' non vide")
        definitions: list[TaskDefinition] = []
        for index, entry in enumerate(entries):
            try:
                definitions.append(TaskDefinition.model_validate(entry))
            except Exception as exc:
                raise ConfigurationError(
                    f"Definition de tache invalide a l'index {index}: {exc}"
                ) from exc
        return cls(definitions, source=str(graph_path))

    def __len__(self) -> int:
        return len(self._definitions)

    def __iter__(self):
        return iter(self._definitions.values())

    def all(self) -> list[TaskDefinition]:
        return [self._definitions[name] for name in self._topological_order]

    def get(self, name: str) -> TaskDefinition:
        try:
            return self._definitions[name]
        except KeyError as exc:
            raise TaskDependencyError(
                f"Tache inconnue: {name}", details={"task": name}
            ) from exc

    def has(self, name: str) -> bool:
        return name in self._definitions

    @property
    def names(self) -> list[str]:
        return list(self._topological_order)

    def _validate_dependencies(self) -> None:
        for definition in self._definitions.values():
            for dependency in definition.dependencies:
                if dependency == definition.name:
                    raise TaskDependencyError(
                        f"Auto-dependance interdite: {definition.name}",
                        details={"task": definition.name},
                    )
                if dependency not in self._definitions:
                    raise TaskDependencyError(
                        f"Dependance inconnue '{dependency}' pour la tache "
                        f"{definition.name!r}",
                        details={"task": definition.name, "dependency": dependency},
                    )

    def _compute_topological_order(self) -> list[str]:
        indegree = {
            name: len(definition.dependencies)
            for name, definition in self._definitions.items()
        }
        children: dict[str, list[str]] = {name: [] for name in self._definitions}
        for name, definition in self._definitions.items():
            for dependency in definition.dependencies:
                children[dependency].append(name)

        # Stable order: declaration index breaks ties deterministically.
        heap: list[tuple[int, str]] = [
            (self._declaration_order[name], name) for name, degree in indegree.items() if degree == 0
        ]
        heapq.heapify(heap)
        ordered: list[str] = []
        while heap:
            _, name = heapq.heappop(heap)
            ordered.append(name)
            for child in children[name]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    heapq.heappush(heap, (self._declaration_order[child], child))

        if len(ordered) != len(self._definitions):
            cycle = self._find_cycle(indegree)
            raise TaskDependencyError(
                "Cycle detecte dans le graphe de taches: " + " -> ".join(cycle),
                details={"cycle": cycle},
            )
        return ordered

    def _find_cycle(self, indegree: dict[str, int]) -> list[str]:
        remaining = {name for name, degree in indegree.items() if degree > 0}
        # Walk dependencies until a node repeats.
        start = next(iter(sorted(remaining, key=lambda name: self._declaration_order[name])))
        path: list[str] = []
        current = start
        while current not in path:
            path.append(current)
            candidates = [
                dependency
                for dependency in self._definitions[current].dependencies
                if dependency in remaining
            ]
            if not candidates:
                break
            current = candidates[0]
        if current in path:
            cycle_start = path.index(current)
            return path[cycle_start:] + [current]
        return sorted(remaining, key=lambda name: self._declaration_order[name])

    # -- planning -----------------------------------------------------
    def plan(self, requested: Iterable[str]) -> ExecutionPlan:
        requested_list = [name for name in requested]
        if not requested_list:
            raise TaskDependencyError("Aucune tache demandee")
        unknown = [name for name in requested_list if name not in self._definitions]
        if unknown:
            raise TaskDependencyError(
                "Taches inconnues demandees: " + ", ".join(sorted(unknown)),
                details={"unknown_tasks": sorted(unknown)},
            )

        requested_set: set[str] = set()
        deduplicated: list[str] = []
        for name in requested_list:
            if name not in requested_set:
                requested_set.add(name)
                deduplicated.append(name)

        needed: set[str] = set()
        stack = list(deduplicated)
        while stack:
            name = stack.pop()
            if name in needed:
                continue
            needed.add(name)
            stack.extend(self._definitions[name].dependencies)

        ordered_names = [name for name in self._topological_order if name in needed]
        planned: list[PlannedTask] = []
        warnings: list[str] = []
        for index, name in enumerate(ordered_names):
            definition = self._definitions[name]
            explicitly_requested = name in requested_set
            planned.append(
                PlannedTask(
                    name=name,
                    module=definition.module,
                    description=definition.description,
                    dependencies=list(definition.dependencies),
                    outputs=list(definition.outputs),
                    enabled=definition.enabled,
                    order=index,
                    explicitly_requested=explicitly_requested,
                    added_as_dependency=not explicitly_requested,
                )
            )
            if not definition.enabled:
                warnings.append(
                    f"TASK_DISABLED:{name}: tache desactivee par configuration."
                )

        edges = [
            (dependency, definition.name)
            for definition in self._definitions.values()
            if definition.name in needed
            for dependency in definition.dependencies
        ]
        return ExecutionPlan(
            requested=deduplicated,
            order=ordered_names,
            tasks=planned,
            edges=edges,
            warnings=warnings,
            source=self.source,
        )
