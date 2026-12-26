"""Measure and record the real runtime environment (no fabrication)."""

from __future__ import annotations

import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import psutil

from pdf_nlp_assistant.core.settings import load_settings, project_root
from pdf_nlp_assistant.core.test_assets import discover_test_pdfs
from pdf_nlp_assistant.runtime.dependencies import detect_native_dependencies
from pdf_nlp_assistant.runtime.resources import detect_hardware

PACKAGES = [
    "pdf-nlp-assistant",
    "fastapi",
    "uvicorn",
    "pydantic",
    "pydantic-settings",
    "PyYAML",
    "python-dotenv",
    "psutil",
    "httpx",
    "streamlit",
    "pytest",
    "pandas",
    "numpy",
    "pyarrow",
]


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main() -> int:
    repo = project_root()
    settings = load_settings(root=repo)
    hardware = detect_hardware(repo)
    assets = discover_test_pdfs(repo)
    native = detect_native_dependencies()

    report = {
        "generated_from": str(repo),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "prefix": sys.prefix,
            "base_prefix": sys.base_prefix,
            "in_virtualenv": sys.prefix != sys.base_prefix,
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "packages": {name: package_version(name) for name in PACKAGES},
        "hardware": hardware.model_dump(mode="json"),
        "psutil": {
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "cpu_count_physical": psutil.cpu_count(logical=False),
        },
        "configuration": {
            "license_mode": settings.licenses.mode,
            "fail_closed": settings.licenses.fail_closed,
            "load_policy": settings.models.load_policy,
            "ram_safety_margin_gb": settings.resources.ram_safety_margin_gb,
            "max_heavy_models": settings.resources.max_heavy_models,
            "max_light_models": settings.resources.max_light_models,
        },
        "native_dependencies": [dependency.to_public_dict() for dependency in native],
        "test_pdfs": assets.to_public_dict(),
    }

    output = repo / "ANALYSIS" / "IMPLEMENTATION" / "PHASE_06_1" / "environment_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nEcrit: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
