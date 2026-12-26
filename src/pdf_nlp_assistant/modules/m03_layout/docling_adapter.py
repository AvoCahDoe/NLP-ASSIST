"""Optional Docling adapter.

Docling is not installed in this environment and Phase 06.2 never downloads
model weights automatically. The adapter therefore refuses explicitly unless:

1. ``pdf.enable_docling`` is true;
2. the ``docling`` Python package is importable;
3. a local model directory is already populated (no remote download).

Native pdfplumber extraction remains the default and always works.
"""

from __future__ import annotations

import importlib.util
import sys
import subprocess
import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from pdf_nlp_assistant.core.errors import LayoutEngineUnavailableError
from pdf_nlp_assistant.core.settings import AppSettings


class DoclingStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    installed: bool
    python_compatible: bool
    native_dependencies_present: bool
    models_present: bool
    available: bool
    models_dir: str
    message: str
    install_hint: str | None = None


class DoclingAdapter:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.models_dir = settings.resolve_path(settings.models.weights_dir) / "docling"

    def status(self) -> DoclingStatus:
        enabled = bool(self.settings.pdf.enable_docling)
        installed = importlib.util.find_spec("docling") is not None
        isolated_python = self.settings.project_root / ".venv-docling" / "Scripts" / "python.exe"
        isolated_native_present = False
        if isolated_python.is_file():
            try:
                completed = subprocess.run(
                    [str(isolated_python), "-c", "import docling,docling_core; print(getattr(docling,'__version__','installed'))"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                installed = installed or completed.returncode == 0
                isolated_native_present = completed.returncode == 0
            except (OSError, subprocess.SubprocessError):
                installed = False
        python_compatible = sys.version_info[:2] == (3, 12)
        # Docling relies on compiled native helpers; checking them avoids a
        # late failure when only the Python facade is installed.
        native_dependencies_present = (
            isolated_native_present
            or importlib.util.find_spec("docling_parse") is not None
        )
        models_present = self.models_dir.is_dir() and any(self.models_dir.iterdir())
        if not models_present:
            hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
            models_present = any(
                hf_cache.glob("models--docling-project--*")
            )
        available = (
            enabled
            and installed
            and python_compatible
            and native_dependencies_present
            and models_present
        )
        if not enabled:
            message = "Docling desactive par configuration (pdf.enable_docling=false)."
            hint = "Activez pdf.enable_docling=true apres installation et provisionnement local."
        elif not python_compatible:
            message = (
                "Python incompatible avec Docling: 3.12 est requis, version "
                f"courante {sys.version.split()[0]}."
            )
            hint = "Utilisez l'environnement Python 3.12 du projet."
        elif not installed:
            message = "Paquet Python docling absent."
            hint = "Installez docling dans .venv puis relancez la detection."
        elif not native_dependencies_present:
            message = (
                "Docling installe mais ses dependances natives (docling_parse) "
                "sont absentes."
            )
            hint = "Reinstallez docling avec ses dependances natives pour Python 3.12."
        elif not models_present:
            message = (
                "Docling installe mais aucun modele local dans "
                f"{self.models_dir}; aucun telechargement automatique."
            )
            hint = "Provisionnez manuellement les modeles Docling dans ce dossier."
        else:
            message = "Docling disponible avec modeles locaux."
            hint = None
        return DoclingStatus(
            enabled=enabled,
            installed=installed,
            python_compatible=python_compatible,
            native_dependencies_present=native_dependencies_present,
            models_present=models_present,
            available=available,
            models_dir=str(self.models_dir),
            message=message,
            install_hint=hint,
        )

    def ensure_available(self) -> DoclingStatus:
        status = self.status()
        if not status.available:
            raise LayoutEngineUnavailableError(
                status.message,
                details={
                    "engine": "docling",
                    "enabled": status.enabled,
                    "installed": status.installed,
                    "python_compatible": status.python_compatible,
                    "native_dependencies_present": status.native_dependencies_present,
                    "models_present": status.models_present,
                    "install_hint": status.install_hint,
                    "automatic_download": False,
                },
            )
        return status

    def convert(self, path: str | Path, *, pages: list[int] | None = None) -> dict[str, Any]:
        """Convert with Docling, using local models only.

        This path is intentionally not exercised by the test suite because
        Docling is absent; it must never be reported as validated.
        """

        self.ensure_available()
        try:
            isolated_python = self.settings.project_root / ".venv-docling" / "Scripts" / "python.exe"
            if isolated_python.is_file():
                script = (
                    "import json; "
                    "from docling.document_converter import DocumentConverter; "
                    f"r=DocumentConverter().convert({str(path)!r}); "
                    "d=r.document.export_to_dict(); "
                    "print('__DOCLING_JSON__'+json.dumps(d,ensure_ascii=False))"
                )
                completed = subprocess.run(
                    [str(isolated_python), "-c", script],
                    capture_output=True,
                    text=True,
                    timeout=600,
                    check=False,
                    cwd=str(self.settings.project_root),
                )
                if completed.returncode != 0:
                    raise RuntimeError(completed.stderr[-1000:] or "Docling conversion failed")
                marker = "__DOCLING_JSON__"
                payload = next(
                    (line[len(marker):] for line in reversed(completed.stdout.splitlines()) if line.startswith(marker)),
                    None,
                )
                if payload is None:
                    raise RuntimeError("Docling conversion produced no JSON payload")
                data = json.loads(payload)
            else:
                from docling.datamodel.base_models import InputFormat  # type: ignore
                from docling.datamodel.pipeline_options import PdfPipelineOptions  # type: ignore
                from docling.document_converter import DocumentConverter, PdfFormatOption  # type: ignore
                options = PdfPipelineOptions(
                    artifacts_path=str(self.models_dir),
                    do_ocr=False,
                    do_table_structure=True,
                    generate_page_images=False,
                )
                converter = DocumentConverter(
                    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
                )
                result = converter.convert(str(path))
                data = result.document.export_to_dict()
        except Exception as exc:  # noqa: BLE001
            raise LayoutEngineUnavailableError(
                f"Import Docling impossible: {type(exc).__name__}: {exc}",
                details={"engine": "docling"},
            ) from exc
        return {"engine": "docling", "pages": pages, "raw": data}


__all__ = ["DoclingAdapter", "DoclingStatus"]
