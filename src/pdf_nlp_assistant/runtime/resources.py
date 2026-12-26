"""Real hardware detection and model load admission control.

The resource manager is deliberately conservative: a heavy model needs the
configured RAM safety margin (3 GB by default) *on top of* its estimated
footprint. GPU availability is only reported when ``nvidia-smi`` actually
answers; absence of a real CUDA device is never hidden.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import psutil
from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.core.errors import ResourceUnavailableError
from pdf_nlp_assistant.core.settings import AppSettings, ResourceSettings

DEFAULT_UNKNOWN_MEMORY_MB = 512.0
_MB = 1024.0 * 1024.0


class HardwareSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    captured_at: datetime
    platform: str
    python_version: str
    cpu_count_logical: int
    cpu_percent: float
    ram_total_mb: float
    ram_available_mb: float
    disk_free_gb: float
    gpu_available: bool
    gpu_name: str | None = None
    gpu_memory_mb: float | None = None
    gpu_source: str = "none"

    @property
    def ram_available_gb(self) -> float:
        return round(self.ram_available_mb / 1024.0, 2)

    @property
    def ram_total_gb(self) -> float:
        return round(self.ram_total_mb / 1024.0, 2)


class LoadedModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    memory_est_mb: float
    heavy: bool
    loaded_at: float
    device: str = "cpu"


class ResourceDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    allowed: bool
    reason: str
    message: str
    heavy: bool
    effective_memory_mb: float
    margin_mb: float
    snapshot: HardwareSnapshot
    warnings: list[str] = Field(default_factory=list)

    def to_public_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


def _detect_nvidia_gpu() -> tuple[str | None, float | None, str]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None, None, "none"
    try:
        completed = subprocess.run(
            [
                executable,
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - platform defence
        return None, None, "none"
    if completed.returncode != 0 or not completed.stdout.strip():
        return None, None, "none"
    first_line = completed.stdout.strip().splitlines()[0]
    parts = [part.strip() for part in first_line.split(",")]
    if not parts or not parts[0]:
        return None, None, "none"
    name = parts[0]
    memory_mb: float | None = None
    if len(parts) > 1:
        try:
            memory_mb = float(parts[1])
        except ValueError:
            memory_mb = None
    return name, memory_mb, "nvidia-smi"


def detect_hardware(project_root: Path | None = None) -> HardwareSnapshot:
    """Capture real CPU / RAM / disk / GPU figures."""

    memory = psutil.virtual_memory()
    root = Path(project_root) if project_root is not None else Path.cwd()
    try:
        disk = shutil.disk_usage(root)
        disk_free_gb = round(disk.free / (1024.0**3), 2)
    except OSError:  # pragma: no cover - defensive
        disk_free_gb = 0.0
    gpu_name, gpu_memory, gpu_source = _detect_nvidia_gpu()
    return HardwareSnapshot(
        captured_at=datetime.now(timezone.utc),
        platform=platform.platform(),
        python_version=sys.version.split()[0],
        cpu_count_logical=psutil.cpu_count(logical=True) or 0,
        cpu_percent=float(psutil.cpu_percent(interval=None)),
        ram_total_mb=round(memory.total / _MB, 2),
        ram_available_mb=round(memory.available / _MB, 2),
        disk_free_gb=disk_free_gb,
        gpu_available=gpu_name is not None,
        gpu_name=gpu_name,
        gpu_memory_mb=gpu_memory,
        gpu_source=gpu_source,
    )


class ResourceManager:
    """Admission control for lazy model loading."""

    def __init__(
        self,
        settings: AppSettings | ResourceSettings,
        *,
        snapshot_provider: Callable[[], HardwareSnapshot] | None = None,
        time_fn: Callable[[], float] = time.time,
    ) -> None:
        self.settings = settings
        self._resource_settings = (
            settings.resources if isinstance(settings, AppSettings) else settings
        )
        root = settings.project_root if isinstance(settings, AppSettings) else None
        self._snapshot_provider = snapshot_provider or (lambda: detect_hardware(root))
        self._time_fn = time_fn
        self._loaded: dict[str, LoadedModel] = {}
        self._lock = threading.RLock()
        self._last_snapshot: HardwareSnapshot | None = None
        self._last_snapshot_at = 0.0
        self._cache_seconds = 2.0

    # -- hardware -----------------------------------------------------
    def snapshot(self, *, force: bool = False) -> HardwareSnapshot:
        now = self._time_fn()
        with self._lock:
            if (
                not force
                and self._last_snapshot is not None
                and now - self._last_snapshot_at < self._cache_seconds
            ):
                return self._last_snapshot
        snapshot = self._snapshot_provider()
        with self._lock:
            self._last_snapshot = snapshot
            self._last_snapshot_at = now
        return snapshot

    @property
    def margin_mb(self) -> float:
        return float(self._resource_settings.ram_safety_margin_gb) * 1024.0

    # -- admission ----------------------------------------------------
    def evaluate_load(
        self,
        *,
        model_id: str,
        memory_est_mb: float | None,
        heavy: bool,
        device: Iterable[str] | None = None,
    ) -> ResourceDecision:
        snapshot = self.snapshot(force=True)
        effective_memory = (
            float(memory_est_mb) if memory_est_mb is not None else DEFAULT_UNKNOWN_MEMORY_MB
        )
        warnings: list[str] = []
        if memory_est_mb is None:
            warnings.append(
                f"{model_id}: empreinte memoire inconnue, {DEFAULT_UNKNOWN_MEMORY_MB:.0f} Mo "
                "utilises pour l'admission."
            )

        base = {
            "model_id": model_id,
            "heavy": heavy,
            "effective_memory_mb": effective_memory,
            "margin_mb": self.margin_mb,
            "snapshot": snapshot,
            "warnings": warnings,
        }

        devices = {str(item).upper() for item in (device or ["CPU"])}
        if devices == {"CUDA"} and not snapshot.gpu_available:
            return ResourceDecision(
                **base,
                allowed=False,
                reason="RESOURCE_DEVICE_UNAVAILABLE",
                message=(
                    f"{model_id} requiert un GPU CUDA, mais aucun GPU reel n'est detecte."
                ),
            )

        with self._lock:
            loaded = list(self._loaded.values())

        heavy_loaded = [model for model in loaded if model.heavy]
        light_loaded = [model for model in loaded if not model.heavy]

        if heavy and len(heavy_loaded) >= self._resource_settings.max_heavy_models:
            return ResourceDecision(
                **base,
                allowed=False,
                reason="RESOURCE_HEAVY_SLOT_BUSY",
                message=(
                    "Un modele lourd est deja charge "
                    f"({', '.join(model.model_id for model in heavy_loaded)}); "
                    "maximum 1 modele lourd simultane."
                ),
            )
        if not heavy and len(light_loaded) >= self._resource_settings.max_light_models:
            return ResourceDecision(
                **base,
                allowed=False,
                reason="RESOURCE_LIGHT_SLOT_BUSY",
                message=(
                    f"{len(light_loaded)} modeles legers deja charges "
                    f"(maximum {self._resource_settings.max_light_models})."
                ),
            )

        required_mb = effective_memory + self.margin_mb
        if snapshot.ram_available_mb < required_mb:
            return ResourceDecision(
                **base,
                allowed=False,
                reason="RESOURCE_INSUFFICIENT_RAM",
                message=(
                    f"RAM insuffisante: {snapshot.ram_available_mb:.0f} Mo disponibles, "
                    f"{required_mb:.0f} Mo requis (modele {effective_memory:.0f} Mo + "
                    f"marge {self.margin_mb:.0f} Mo)."
                ),
            )

        return ResourceDecision(
            **base,
            allowed=True,
            reason="RESOURCE_ALLOWED",
            message=(
                f"Chargement autorise: {snapshot.ram_available_mb:.0f} Mo disponibles, "
                f"{required_mb:.0f} Mo requis."
            ),
        )

    # -- lifecycle ----------------------------------------------------
    def acquire(
        self,
        model_id: str,
        *,
        memory_est_mb: float | None,
        heavy: bool,
        device: Iterable[str] | None = None,
    ) -> ResourceDecision:
        decision = self.evaluate_load(
            model_id=model_id, memory_est_mb=memory_est_mb, heavy=heavy, device=device
        )
        if not decision.allowed:
            raise ResourceUnavailableError(
                decision.message,
                details=decision.to_public_dict(),
            )
        with self._lock:
            if model_id in self._loaded:
                return decision
            self._loaded[model_id] = LoadedModel(
                model_id=model_id,
                memory_est_mb=decision.effective_memory_mb,
                heavy=heavy,
                loaded_at=self._time_fn(),
            )
        return decision

    def release(self, model_id: str) -> bool:
        with self._lock:
            return self._loaded.pop(model_id, None) is not None

    def is_loaded(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._loaded

    def loaded_models(self) -> list[LoadedModel]:
        with self._lock:
            return list(self._loaded.values())

    def unload_idle(self, *, now: float | None = None) -> list[str]:
        current = self._time_fn() if now is None else now
        idle_limit = self._resource_settings.idle_unload_seconds
        with self._lock:
            stale = [
                model_id
                for model_id, model in self._loaded.items()
                if current - model.loaded_at >= idle_limit
            ]
            for model_id in stale:
                self._loaded.pop(model_id, None)
        return stale

    def state(self) -> dict[str, object]:
        snapshot = self.snapshot()
        with self._lock:
            loaded = [model.model_dump(mode="json") for model in self._loaded.values()]
        return {
            "snapshot": snapshot.model_dump(mode="json"),
            "limits": {
                "max_heavy_models": self._resource_settings.max_heavy_models,
                "max_light_models": self._resource_settings.max_light_models,
                "ram_safety_margin_gb": self._resource_settings.ram_safety_margin_gb,
                "heavy_model_threshold_mb": self._resource_settings.heavy_model_threshold_mb,
            },
            "loaded_models": loaded,
        }
