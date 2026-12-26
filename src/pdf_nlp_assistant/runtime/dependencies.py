"""Detection of native dependencies (Tesseract, FFmpeg, GTK/Pango/HarfBuzz).

Absence of these tools never blocks the foundation. Detection is explicit so
the API and the UI can display actionable messages instead of failing later.
"""

from __future__ import annotations

import ctypes.util
import os
import shutil
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class NativeDependency(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    kind: str
    available: bool
    path: str | None = None
    version: str | None = None
    required_for_foundation: bool = False
    message: str

    def to_public_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


def _run_version(command: list[str], *, timeout: int = 5) -> str | None:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - platform defence
        return None
    if completed.returncode != 0:
        return None
    output = (completed.stdout or completed.stderr or "").strip()
    return output.splitlines()[0].strip() if output else None


def _find_library(candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        found = ctypes.util.find_library(candidate)
        if found:
            return found
        located = shutil.which(candidate)
        if located:
            return located
    return None


def _scan_path_for(names: tuple[str, ...]) -> str | None:
    search_dirs = [Path(entry) for entry in os.environ.get("PATH", "").split(os.pathsep) if entry]
    gtk_env = os.environ.get("GTK_BIN")
    if gtk_env:
        search_dirs.append(Path(gtk_env))
    for directory in search_dirs:
        try:
            if not directory.is_dir():
                continue
        except OSError:  # pragma: no cover - defensive
            continue
        for name in names:
            candidate = directory / name
            try:
                if candidate.exists():
                    return str(candidate)
            except OSError:  # pragma: no cover - defensive
                continue
    return None


def detect_tesseract(*, executable: str | None = None) -> NativeDependency:
    configured_executable = executable
    executable = executable or shutil.which("tesseract")
    if not executable or (configured_executable and not Path(executable).is_file()):
        return NativeDependency(
            name="tesseract",
            kind="binary",
            available=False,
            path=configured_executable,
            message=(
                "Tesseract introuvable dans le chemin configure ou PATH. L'OCR sera indisponible, "
                "mais la fondation reste operationnelle."
            ),
        )
    version = _run_version([executable, "--version"])
    return NativeDependency(
        name="tesseract",
        kind="binary",
        available=True,
        path=executable,
        version=version,
        message="Tesseract detecte. Packs ara/fra/eng a verifier separement.",
    )


def detect_ffmpeg() -> NativeDependency:
    executable = shutil.which("ffmpeg")
    if not executable:
        return NativeDependency(
            name="ffmpeg",
            kind="binary",
            available=False,
            message=(
                "FFmpeg introuvable dans PATH. La conversion audio/video sera "
                "indisponible, sans impact sur la fondation."
            ),
        )
    version = _run_version([executable, "-version"])
    return NativeDependency(
        name="ffmpeg",
        kind="binary",
        available=True,
        path=executable,
        version=version,
        message="FFmpeg detecte.",
    )


def detect_gtk_stack() -> NativeDependency:
    pango = _find_library(("pango-1.0-0", "libpango-1.0-0", "pango-1.0"))
    pango = pango or _scan_path_for(("libpango-1.0-0.dll", "pango-1.0-0.dll"))
    harfbuzz = _find_library(("harfbuzz", "libharfbuzz-0", "harfbuzz-0"))
    harfbuzz = harfbuzz or _scan_path_for(("libharfbuzz-0.dll", "harfbuzz-0.dll"))
    available = bool(pango and harfbuzz)
    missing = [
        name
        for name, value in (("Pango", pango), ("HarfBuzz", harfbuzz))
        if not value
    ]
    if available:
        message = "GTK/Pango/HarfBuzz detectes: export PDF RTL possible."
    else:
        message = (
            "Pile GTK incomplete (manquant: "
            + ", ".join(missing)
            + "). WeasyPrint RTL indisponible; fallback ReportLab/bidi prevu."
        )
    return NativeDependency(
        name="gtk-pango-harfbuzz",
        kind="library",
        available=available,
        path=pango or harfbuzz,
        message=message,
    )


def detect_native_dependencies(
    *, tesseract_executable: str | None = None
) -> list[NativeDependency]:
    return [detect_tesseract(executable=tesseract_executable), detect_ffmpeg(), detect_gtk_stack()]


def native_summary(dependencies: list[NativeDependency] | None = None) -> dict[str, object]:
    deps = dependencies or detect_native_dependencies()
    return {
        "required_for_foundation": all(
            dep.available for dep in deps if dep.required_for_foundation
        ),
        "all_available": all(dep.available for dep in deps),
        "available": [dep.name for dep in deps if dep.available],
        "missing": [dep.name for dep in deps if not dep.available],
        "dependencies": [dep.to_public_dict() for dep in deps],
    }
