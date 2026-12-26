"""Streamlit UI structure and source compilability."""

from __future__ import annotations

import shutil
from pathlib import Path

import streamlit as st
import yaml

from pdf_nlp_assistant.core.settings import load_settings
from pdf_nlp_assistant.registry.license_gate import LicenseGate
from pdf_nlp_assistant.registry.model_registry import ModelRegistry
from pdf_nlp_assistant.runtime.resources import ResourceManager
from pdf_nlp_assistant.ui import streamlit_app as ui


def test_ui_module_imports_and_exposes_sections():
    assert "Fondation" in ui.APP_TITLE
    for function in (
        ui.main,
        ui._section_dashboard,
        ui._section_system,
        ui._section_resources,
        ui._section_models,
        ui._section_selection,
        ui._section_graph,
        ui._section_pdf_processing,
        ui._section_linguistic,
        ui._section_phase064_classification,
        ui._section_embeddings,
        ui._section_phase065_summary_translation,
        ui._section_speech,
        ui._word2vec_section,
        ui._section_sentiment,
    ):
        assert callable(function)


def test_ui_is_french_and_light_mode(project_root: Path):
    source = (project_root / "src" / "pdf_nlp_assistant" / "ui" / "streamlit_app.py").read_text(
        encoding="utf-8"
    )
    for label in (
        "Tableau de bord",
        "Statut système",
        "Ressources matérielles",
        "Modèles disponibles",
        "Sélection des fonctionnalités",
        "Graphe d'exécution",
        "Traitement PDF",
        "Analyse Linguistique",
        "LIGHT MODE",
    ):
        assert label in source
    theme = (project_root / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'base = "light"' in theme
    assert 'backgroundColor = "#ffffff"' in theme


def test_mermaid_rendering():
    diagram = ui._mermaid([("PDF_UPLOAD", "PDF_EXTRACTION")])
    assert diagram.startswith("graph LR")
    assert 'PDF_UPLOAD["PDF_UPLOAD"] --> PDF_EXTRACTION["PDF_EXTRACTION"]' in diagram
    assert ui._mermaid([]).startswith("graph LR")


def test_status_icon():
    assert ui._status_icon(True) == "✅"
    assert ui._status_icon(False) == "❌"


def test_local_model_rows_are_complete(registry):
    rows = ui._models_rows(None, registry, LicenseGate("ACADEMIC"))
    assert len(rows) == len(registry)
    assert {"ID", "Autorisé", "Statut licence", "Raison"}.issubset(rows[0])


def test_streamlit_app_runs_headless_without_exception(project_root: Path):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(
        str(project_root / "src" / "pdf_nlp_assistant" / "ui" / "streamlit_app.py"),
        default_timeout=180,
    )
    app.run()
    assert len(app.exception) == 0, [exception.value for exception in app.exception]
    expected_tabs = {
        "Accueil / Dashboard",
        "Traitement PDF",
        "Analyse Linguistique",
        "Classification",
        "Recherche et Similarité",
        "Résumé de Documents",
        "Traduction",
        "Traitement Vocal",
        "Word2Vec — Arabic",
        "Analyse de Sentiment — IMDB",
    }
    assert expected_tabs.issubset({tab.label for tab in app.tabs})
    assert any("Fondation" in title.value for title in app.title)


def test_streamlit_pymupdf_layout_end_to_end_in_isolated_storage(
    project_root: Path, tmp_path: Path, monkeypatch
):
    from streamlit.testing.v1 import AppTest

    isolated_root = tmp_path / "project"
    configs = isolated_root / "configs"
    configs.mkdir(parents=True)
    for filename in ("app.yaml", "models.yaml", "tasks.yaml"):
        shutil.copy2(project_root / "configs" / filename, configs / filename)
    app_config_path = configs / "app.yaml"
    app_config = yaml.safe_load(app_config_path.read_text(encoding="utf-8"))
    app_config["models"]["weights_dir"] = str(project_root / "storage" / "models")
    app_config_path.write_text(
        yaml.safe_dump(app_config, allow_unicode=True), encoding="utf-8"
    )

    settings = load_settings(root=isolated_root)
    settings.ensure_directories()
    registry = ModelRegistry.from_yaml(settings.models_file())
    gate = LicenseGate(settings.licenses.mode, fail_closed=settings.licenses.fail_closed)
    resources = ResourceManager(settings)
    from pdf_nlp_assistant.processing.pipeline import PdfPipeline
    from pdf_nlp_assistant.storage.files import DocumentStore

    store = DocumentStore(settings)
    pipeline = PdfPipeline(
        settings, store, registry=registry, gate=gate, resources=resources
    )
    fixture = project_root / "tests" / "fixtures" / "pdfs" / "table_native.pdf"
    pipeline.ingest(fixture, original_filename=fixture.name)
    store.close()

    monkeypatch.setenv("PDFNLP_PROJECT_ROOT", str(isolated_root))
    st.cache_resource.clear()
    ui._local_services.clear()
    ui._local_context.clear()
    try:
        app = AppTest.from_file(
            str(project_root / "src" / "pdf_nlp_assistant" / "ui" / "streamlit_app.py"),
            default_timeout=60,
        )
        app.run()
        assert not app.exception, [item.value for item in app.exception]

        for engine_name in ("pymupdf", "table-transformer"):
            engine = next(
                item for item in app.selectbox if item.label == "Moteur de layout"
            )
            engine.set_value(engine_name).run()
            layout_button = next(
                item for item in app.button if item.key == "pdf_layout_btn"
            )
            layout_button.click().run()
            assert not app.exception, [item.value for item in app.exception]
            assert any("Layout extrait" in item.value for item in app.success)
            if engine_name == "table-transformer":
                assert "TABLE" in str([item.value for item in app.json])

        assert (
            ui._local_services()["pdf_pipeline"].table_transformer.gate.mode.value
            == "ACADEMIC"
        )
    finally:
        ui._local_services.clear()
        ui._local_context.clear()


def test_streamlit_tts_generic_router_end_to_end_in_isolated_storage(
    project_root: Path, tmp_path: Path, monkeypatch
):
    from streamlit.testing.v1 import AppTest

    isolated_root = tmp_path / "project"
    configs = isolated_root / "configs"
    configs.mkdir(parents=True)
    for filename in ("app.yaml", "models.yaml", "tasks.yaml"):
        shutil.copy2(project_root / "configs" / filename, configs / filename)
    app_config_path = configs / "app.yaml"
    app_config = yaml.safe_load(app_config_path.read_text(encoding="utf-8"))
    app_config["models"]["weights_dir"] = str(project_root / "storage" / "models")
    app_config_path.write_text(yaml.safe_dump(app_config, allow_unicode=True), encoding="utf-8")
    monkeypatch.setenv("PDFNLP_PROJECT_ROOT", str(isolated_root))
    st.cache_resource.clear()
    ui._local_services.clear()
    ui._local_context.clear()
    try:
        app = AppTest.from_file(
            str(project_root / "src" / "pdf_nlp_assistant" / "ui" / "streamlit_app.py"),
            default_timeout=90,
        )
        app.run()
        assert not app.exception, [item.value for item in app.exception]
        tts_status = ui._local_services()["speech"].model_info()["tts_by_language"]["en"]
        app.text_area(key="tts_text").set_value("Hello from the generic MMS-TTS route.")
        app.button(key="speech_synthesize_btn").click().run()
        assert not app.exception, [item.value for item in app.exception]
        if tts_status["available"]:
            assert any("mms-tts-eng" in item.value for item in app.success)
            assert len(app.get("audio")) == 1
        else:
            assert any("Synthèse vocale indisponible" in item.value for item in app.error)
        if ui._local_services()["speech"].runtime.speecht5_availability()["available"]:
            tts_model = next(
                item for item in app.selectbox if item.label == "Moteur TTS"
            )
            tts_model.set_value("speecht5").run()
            app.text_area(key="tts_text").set_value("Hello from the SpeechT5 Streamlit route.")
            app.button(key="speech_synthesize_btn").click().run()
            assert not app.exception, [item.value for item in app.exception]
            assert any("speecht5" in item.value for item in app.success)
            assert len(app.get("audio")) == 1
    finally:
        ui._local_services.clear()
        ui._local_context.clear()


def test_streamlit_tesseract_ocr_end_to_end_in_isolated_storage(
    project_root: Path, tmp_path: Path, monkeypatch
):
    from streamlit.testing.v1 import AppTest

    isolated_root = tmp_path / "project"
    configs = isolated_root / "configs"
    configs.mkdir(parents=True)
    for filename in ("app.yaml", "models.yaml", "tasks.yaml"):
        shutil.copy2(project_root / "configs" / filename, configs / filename)
    app_config_path = configs / "app.yaml"
    app_config = yaml.safe_load(app_config_path.read_text(encoding="utf-8"))
    app_config["models"]["weights_dir"] = str(project_root / "storage" / "models")
    app_config_path.write_text(yaml.safe_dump(app_config, allow_unicode=True), encoding="utf-8")

    monkeypatch.setenv("PDFNLP_PROJECT_ROOT", str(isolated_root))
    st.cache_resource.clear()
    ui._local_services.clear()
    ui._local_context.clear()
    settings = load_settings(root=isolated_root)
    settings.ensure_directories()
    registry = ModelRegistry.from_yaml(settings.models_file())
    gate = LicenseGate(settings.licenses.mode, fail_closed=settings.licenses.fail_closed)
    resources = ResourceManager(settings)
    from pdf_nlp_assistant.processing.pipeline import PdfPipeline
    from pdf_nlp_assistant.storage.files import DocumentStore

    store = DocumentStore(settings)
    pipeline = PdfPipeline(
        settings, store, registry=registry, gate=gate, resources=resources
    )
    fixture = project_root / "tests" / "fixtures" / "pdfs" / "scanned_simulated.pdf"
    record, _, _ = pipeline.ingest(fixture, original_filename=fixture.name)
    pipeline.extract(record.id)
    store.close()

    try:
        app = AppTest.from_file(
            str(project_root / "src" / "pdf_nlp_assistant" / "ui" / "streamlit_app.py"),
            default_timeout=60,
        )
        app.run()
        assert not app.exception, [item.value for item in app.exception]
        language = next(
            item for item in app.selectbox if item.label == "Langue OCR"
        )
        language.set_value("eng").run()
        engine = next(
            item for item in app.selectbox if item.label == "Moteur OCR"
        )
        engine.set_value("paddleocr").run()
        ocr_button = next(
            item for item in app.button if item.key == "pdf_ocr_btn"
        )
        ocr_button.click().run(timeout=180)
        assert not app.exception, [item.value for item in app.exception]
        if ui._local_services()["pdf_pipeline"].ocr.status(refresh=True).available:
            assert any("OCR" in item.value and "page" in item.value for item in app.success), (
                [item.value for item in app.success],
                [item.value for item in app.error],
            )
            assert app.json
        else:
            assert any("OCR indisponible" in item.value for item in app.error)
    finally:
        ui._local_services.clear()
        ui._local_context.clear()


def test_all_python_sources_compile(project_root: Path):
    root = project_root / "src"
    checked = 0
    for path in root.rglob("*.py"):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
        checked += 1
    assert checked >= 15
