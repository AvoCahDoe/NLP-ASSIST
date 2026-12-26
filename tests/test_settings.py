"""Configuration loading, validation and environment overrides."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from pdf_nlp_assistant.core.errors import ConfigurationError
from pdf_nlp_assistant.core.settings import load_settings


def test_load_default_settings(settings):
    assert settings.app_name == "PDF NLP Assistant"
    assert settings.licenses.mode == "ACADEMIC"
    assert settings.licenses.fail_closed is True
    assert settings.resources.ram_safety_margin_gb == 3.0
    assert settings.resources.max_heavy_models == 1
    assert settings.models.load_policy == "lazy"
    assert settings.api.port == 8000


def test_env_overrides_are_applied(project_root: Path):
    settings = load_settings(
        root=project_root,
        environ={
            "PDFNLP_LICENSES__MODE": "COMMERCIAL",
            "PDFNLP_RESOURCES__RAM_SAFETY_MARGIN_GB": "1.5",
            "PDFNLP_RESOURCES__ALLOW_CUDA": "false",
            "PDFNLP_API__PORT": "9001",
            "PDFNLP_DEBUG": "true",
        },
    )
    assert settings.licenses.mode == "COMMERCIAL"
    assert settings.resources.ram_safety_margin_gb == 1.5
    assert settings.resources.allow_cuda is False
    assert settings.api.port == 9001
    assert settings.debug is True


def test_invalid_env_value_raises_configuration_error(project_root: Path):
    with pytest.raises(ConfigurationError):
        load_settings(
            root=project_root,
            environ={"PDFNLP_LICENSES__MODE": "PUBLIC_DOMAIN"},
        )


def test_missing_file_raises_configuration_error(tmp_path: Path):
    with pytest.raises(ConfigurationError) as excinfo:
        load_settings(path=tmp_path / "absent.yaml", root=tmp_path)
    assert "introuvable" in str(excinfo.value)


def test_unknown_key_is_rejected(tmp_path: Path):
    config = tmp_path / "app.yaml"
    config.write_text("app_name: test\nunexpected_section: 1\n", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_settings(path=config, root=tmp_path)


def test_invalid_yaml_is_rejected(tmp_path: Path):
    config = tmp_path / "app.yaml"
    config.write_text("app_name: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_settings(path=config, root=tmp_path)


def test_relative_paths_resolve_from_project_root(project_root: Path, settings):
    assert settings.resolve_path("configs/app.yaml") == project_root / "configs" / "app.yaml"
    assert settings.models_file().exists()
    assert settings.tasks_file().exists()
    assert settings.storage_dir("root") == project_root / "storage"


def test_ensure_directories_creates_storage(settings):
    settings.ensure_directories()
    for path in (
        settings.storage_dir("root"),
        settings.storage_dir("uploads"),
        settings.storage_dir("results"),
        settings.log_dir(),
    ):
        assert path.is_dir()


def test_yaml_comments_and_accents_are_read_as_utf8(project_root: Path):
    raw = yaml.safe_load((project_root / "configs" / "app.yaml").read_text(encoding="utf-8"))
    assert raw["licenses"]["mode"] == "ACADEMIC"
