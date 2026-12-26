"""Declarative configuration files: tasks, models and cross-file coherence."""

from __future__ import annotations

from pathlib import Path

import yaml

from pdf_nlp_assistant.registry.license_gate import LicenseGate, LicenseMode


def test_task_graph_is_complete_and_valid(graph):
    assert len(graph) == 33
    for definition in graph:
        assert definition.module.startswith("M")
        assert definition.outputs
    assert all(definition.enabled for definition in graph)
    assert graph.get("TEXT_TO_SPEECH").dependencies == []


def test_every_task_except_structural_ones_has_a_model(registry, graph):
    structural = {
        "PDF_UPLOAD",
        "PDF_VALIDATION",
        "PDF_METADATA",
        "PDF_PAGE_ANALYSIS",
        "NATIVE_TEXT_EXTRACTION",
        "SCANNED_PAGE_DETECTION",
        "OCR_TEXT_INTEGRATION",
        "LAYOUT_EXTRACTION",
        "DOCUMENT_RESULT",
        "TEXT_PREPROCESSING",
        "LANGUAGE_DETECTION",
        "SEMANTIC_SEARCH",
    }
    for definition in graph:
        if definition.name in structural:
            continue
        assert registry.by_task(definition.name), definition.name


def test_all_license_modes_are_supported():
    for mode in ("ACADEMIC", "NON_COMMERCIAL", "COMMERCIAL"):
        assert LicenseGate(mode).mode is LicenseMode(mode)


def test_c1_c2_resolution_is_declared_in_configs(project_root: Path):
    models = yaml.safe_load(
        (project_root / "configs" / "models.yaml").read_text(encoding="utf-8")
    )["models"]
    by_id = {model["id"]: model for model in models}
    assert by_id["mbart-50"]["license_status"] == "LICENSE_PENDING_VERIFICATION"
    assert "C1" in by_id["mbart-50"]["notes"]
    assert "C2" in by_id["mt5-base"]["notes"]
    for model_id in ("mt5-base", "opus-mt-ar-fr", "svm-linear", "benepar"):
        assert model_id in by_id


def test_model_registry_tasks_exist_in_task_graph(project_root: Path):
    models = yaml.safe_load(
        (project_root / "configs" / "models.yaml").read_text(encoding="utf-8")
    )["models"]
    tasks = yaml.safe_load(
        (project_root / "configs" / "tasks.yaml").read_text(encoding="utf-8")
    )["tasks"]
    task_names = {task["name"] for task in tasks}
    assert all(
        task_name in task_names
        for model in models
        for task_name in model["tasks"]
    )


def test_translation_and_sentiment_models_have_matching_tasks(registry):
    assert "m2m100-418m" in {
        model.id for model in registry.by_task("TRANSLATION")
    }
    assert registry.get("pypdf").tasks == ["PDF_EXTRACTION"]
    assert registry.get("lstm-imdb").tasks == ["SENTIMENT_LSTM"]
    assert registry.get("gru-imdb").tasks == ["SENTIMENT_GRU"]
    assert registry.get("simplernn-imdb").tasks == ["SENTIMENT_SIMPLERNN"]


def test_app_config_matches_foundation_constraints(settings):
    assert settings.licenses.mode in {"ACADEMIC", "NON_COMMERCIAL", "COMMERCIAL"}
    assert settings.licenses.fail_closed is True
    assert settings.resources.max_heavy_models == 1
    assert settings.resources.ram_safety_margin_gb >= 0
    assert settings.models.load_policy == "lazy"
    assert settings.models.weights_dir.endswith("storage/models")


def test_no_secret_is_committed(project_root: Path):
    env_example = (project_root / ".env.example").read_text(encoding="utf-8")
    assert "PDFNLP_LICENSES__MODE=ACADEMIC" in env_example
    gitignore = (project_root / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore
    assert ".venv/" in gitignore
