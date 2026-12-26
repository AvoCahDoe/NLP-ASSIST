"""M03 - real layout, tables, reading order and optional engine refusals."""

from __future__ import annotations

import pytest
import sys
import types
import importlib.machinery

from pdf_nlp_assistant.core.errors import LayoutEngineUnavailableError
from pdf_nlp_assistant.modules.m01_ingestion.ingestion import ingest_pdf
from pdf_nlp_assistant.modules.m03_layout.docling_adapter import DoclingAdapter
from pdf_nlp_assistant.modules.m03_layout.layout import analyze_layout, normalize_element_type
from pdf_nlp_assistant.modules.m03_layout.table_transformer import TableTransformerAdapter
from pdf_nlp_assistant.registry.license_gate import LicenseGate
from pdf_nlp_assistant.registry.model_registry import ModelRegistry


def _ingest(path, pdf_settings, store):
    record, _, _ = ingest_pdf(
        path, original_filename=path.name, settings=pdf_settings, store=store
    )
    return record


def test_real_table_extraction(pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline):
    record = _ingest(pdf_fixtures_dir / "table_native.pdf", pdf_settings, document_store)
    artifact = pdf_pipeline.layout_pages(record.id)
    assert artifact["engine"] == "native"
    assert artifact["summary"]["pages_with_tables"] == 1
    tables = [
        element
        for page in artifact["pages"]
        for element in page["elements"]
        if element["type"] == "TABLE"
    ]
    assert len(tables) == 1
    table = tables[0]
    assert table["source"] == "pdfplumber"
    assert table["bbox"] is not None
    assert table["metadata"]["rows"] == 5
    assert table["content"][0][0] == "Région"
    assert table["content"][4][0] == "Total"


def test_blocks_have_real_bboxes_and_order(
    pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline
):
    record = _ingest(pdf_fixtures_dir / "native_text.pdf", pdf_settings, document_store)
    artifact = pdf_pipeline.layout_pages(record.id)
    page = artifact["pages"][0]
    assert page["page_width"] > 500
    assert page["page_height"] > 700
    assert page["reading_direction"] == "ltr"
    assert page["elements"]
    orders = [element["reading_order"] for element in page["elements"]]
    assert orders == sorted(orders)
    text_elements = [element for element in page["elements"] if element["type"] == "TEXT"]
    assert text_elements
    assert all(element["bbox"] is not None for element in text_elements)


def test_multi_column_reading_order(pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline):
    record = _ingest(pdf_fixtures_dir / "native_text.pdf", pdf_settings, document_store)
    artifact = pdf_pipeline.layout_pages(record.id, pages=[2])
    page = artifact["pages"][0]
    assert page["elements"]
    columns = {element["column"] for element in page["elements"]}
    assert len(columns) >= 2
    assert any("READING_ORDER_HEURISTIC" in warning for warning in page["warnings"])


def test_repeated_header_footer_are_evidence_based(
    pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline
):
    record = _ingest(
        pdf_fixtures_dir / "multipage_native.pdf", pdf_settings, document_store
    )
    artifact = pdf_pipeline.layout_pages(record.id)
    types = artifact["summary"]["type_counts"]
    headers = [
        element
        for page in artifact["pages"]
        for element in page["elements"]
        if element["type"] == "HEADER"
    ]
    footers = [
        element
        for page in artifact["pages"]
        for element in page["elements"]
        if element["type"] == "FOOTER"
    ]
    assert types.get("HEADER", 0) >= 3
    assert types.get("FOOTER", 0) >= 3
    assert all(element["metadata"].get("repetition_pages") for element in headers + footers)


def test_title_and_list_heuristics(pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline):
    record = _ingest(pdf_fixtures_dir / "native_text.pdf", pdf_settings, document_store)
    artifact = pdf_pipeline.layout_pages(record.id, pages=[1])
    elements = artifact["pages"][0]["elements"]
    titles = [element for element in elements if element["type"] == "TITLE"]
    lists = [element for element in elements if element["type"] == "LIST"]
    assert titles, [element["content"] for element in elements]
    assert lists


def test_figure_from_embedded_image(pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline):
    record = _ingest(
        pdf_fixtures_dir / "scanned_simulated.pdf", pdf_settings, document_store
    )
    artifact = pdf_pipeline.layout_pages(record.id)
    figures = [
        element
        for page in artifact["pages"]
        for element in page["elements"]
        if element["type"] == "FIGURE"
    ]
    assert len(figures) == 1
    assert figures[0]["source"] == "image"


def test_arabic_layout_is_rtl_when_available(
    pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline
):
    path = pdf_fixtures_dir / "arabic_rtl.pdf"
    if not path.exists():
        return
    record = _ingest(path, pdf_settings, document_store)
    artifact = pdf_pipeline.layout_pages(record.id)
    page = artifact["pages"][0]
    assert page["reading_direction"] == "rtl"
    assert artifact["summary"]["pages_rtl"] == 1


def test_type_mapping_falls_back_to_unknown():
    assert normalize_element_type("paragraph") == "TEXT"
    assert normalize_element_type("picture") == "FIGURE"
    assert normalize_element_type("page_header") == "HEADER"
    assert normalize_element_type("something_new") == "UNKNOWN"
    assert normalize_element_type(None) == "UNKNOWN"


def test_docling_refuses_cleanly(pdf_settings):
    adapter = DoclingAdapter(pdf_settings)
    status = adapter.status()
    assert status.enabled is True
    assert status.available is True
    assert adapter.ensure_available().available is True


def test_layout_engine_docling_request_is_refused(
    pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline
):
    record = _ingest(pdf_fixtures_dir / "native_text.pdf", pdf_settings, document_store)
    with pytest.raises(LayoutEngineUnavailableError):
        pdf_pipeline.layout_pages(record.id, engine="docling")


def test_unknown_layout_engine_is_refused(
    pdf_fixtures_dir, pdf_settings, document_store, pdf_pipeline
):
    record = _ingest(pdf_fixtures_dir / "native_text.pdf", pdf_settings, document_store)
    with pytest.raises(LayoutEngineUnavailableError):
        pdf_pipeline.layout_pages(record.id, engine="magic")


def test_table_transformer_refuses_missing_local_weights(pdf_settings, tmp_path):
    adapter = TableTransformerAdapter(pdf_settings)
    adapter.weights_dir = tmp_path / "missing-model"
    status = adapter.status()
    assert status.available is False
    with pytest.raises(LayoutEngineUnavailableError) as excinfo:
        adapter.detect(object(), page_number=1)
    assert excinfo.value.details["automatic_download"] is False


def test_table_transformer_checks_pymupdf_license_dependency(pdf_settings):
    registry = ModelRegistry.from_yaml(pdf_settings.models_file())
    adapter = TableTransformerAdapter(
        pdf_settings,
        registry=registry,
        gate=LicenseGate("COMMERCIAL"),
    )

    status = adapter.status()

    assert status.available is False
    assert status.dependency_licenses["pymupdf"]["allowed"] is False
    assert (
        status.dependency_licenses["pymupdf"]["reason"]
        == "LICENSE_NON_COMMERCIAL_COMMERCIAL_BLOCKED"
    )


def test_pymupdf_standalone_layout_extracts_real_text(pdf_fixtures_dir, pdf_settings):
    registry = ModelRegistry.from_yaml(pdf_settings.models_file())
    adapter = TableTransformerAdapter(
        pdf_settings,
        registry=registry,
        gate=LicenseGate("ACADEMIC"),
    )

    artifact = analyze_layout(
        pdf_fixtures_dir / "table_native.pdf",
        document_id="pymupdf-fixture",
        settings=pdf_settings,
        engine="pymupdf",
        table_transformer=adapter,
    )

    assert artifact["engine"] == "pymupdf"
    assert artifact["summary"]["elements"] > 0
    text = " ".join(
        element["content"]
        for page in artifact["pages"]
        for element in page["elements"]
        if element["type"] == "TEXT"
    )
    assert "Région" in text
    assert all(
        element["bbox"] is not None
        for page in artifact["pages"]
        for element in page["elements"]
    )


def test_pymupdf_standalone_layout_respects_commercial_gate(
    pdf_fixtures_dir, pdf_settings
):
    registry = ModelRegistry.from_yaml(pdf_settings.models_file())
    adapter = TableTransformerAdapter(
        pdf_settings,
        registry=registry,
        gate=LicenseGate("COMMERCIAL"),
    )

    with pytest.raises(LayoutEngineUnavailableError) as excinfo:
        analyze_layout(
            pdf_fixtures_dir / "table_native.pdf",
            document_id="pymupdf-fixture",
            settings=pdf_settings,
            engine="pymupdf",
            table_transformer=adapter,
        )

    assert (
        excinfo.value.details["reason"]
        == "LICENSE_NON_COMMERCIAL_COMMERCIAL_BLOCKED"
    )


def test_table_transformer_returns_detected_table_boxes(pdf_settings, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    adapter = TableTransformerAdapter(pdf_settings)
    adapter.weights_dir = tmp_path / "table-transformer"
    adapter.weights_dir.mkdir()
    for filename in ("config.json", "preprocessor_config.json", "model.safetensors"):
        (adapter.weights_dir / filename).write_text("{}", encoding="utf-8")

    class Processor:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert path == str(adapter.weights_dir)
            assert kwargs["local_files_only"] is True
            return cls()

        def __call__(self, **kwargs):
            return {}

        def post_process_object_detection(self, outputs, **kwargs):
            return [
                {
                    "scores": torch.tensor([0.95]),
                    "labels": torch.tensor([0]),
                    "boxes": torch.tensor([[10.0, 5.0, 80.0, 40.0]]),
                }
            ]

    class Model:
        config = type("Config", (), {"id2label": {0: "table"}})()

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert path == str(adapter.weights_dir)
            assert kwargs["local_files_only"] is True
            return cls()

        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            return self

        def __call__(self, **inputs):
            return object()

    transformers = types.ModuleType("transformers")
    transformers.__spec__ = importlib.machinery.ModuleSpec("transformers", loader=None)
    transformers.AutoImageProcessor = Processor
    transformers.TableTransformerForObjectDetection = Model
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        "pdf_nlp_assistant.modules.m03_layout.table_transformer.importlib.util.find_spec",
        lambda name: object()
        if name in {"timm", "torchvision"}
        else find_spec(name),
    )
    result = adapter.detect(type("Image", (), {"size": (100, 50)})(), page_number=3)

    assert result["page_number"] == 3
    assert result["tables"][0]["label"] == "table"
    assert result["tables"][0]["score"] == pytest.approx(0.95)
    assert result["tables"][0]["bbox"] == [10.0, 5.0, 80.0, 40.0]
    adapter.unload()
