"""Local Table Transformer table-region detection."""

from __future__ import annotations

import gc
import importlib.util
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.core.errors import LayoutEngineUnavailableError
from pdf_nlp_assistant.core.settings import AppSettings
from pdf_nlp_assistant.registry.license_gate import LicenseGate
from pdf_nlp_assistant.registry.model_registry import ModelRegistry
from pdf_nlp_assistant.runtime.resources import ResourceManager

MODEL_ID = "table-transformer"


class TableTransformerStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    installed: bool
    weights_present: bool
    available: bool
    weights_dir: str
    message: str
    license: dict[str, Any] | None = None
    dependency_licenses: dict[str, Any] = Field(default_factory=dict)
    resource: dict[str, Any] | None = None


class TableTransformerAdapter:
    def __init__(
        self,
        settings: AppSettings,
        *,
        registry: ModelRegistry | None = None,
        gate: LicenseGate | None = None,
        resources: ResourceManager | None = None,
    ) -> None:
        self.settings = settings
        self.weights_dir = (
            settings.resolve_path(settings.models.weights_dir)
            / "phase2"
            / "table-transformer"
        )
        self.registry, self.gate, self.resources = registry, gate, resources
        self._processor = None
        self._model = None

    def status(self) -> TableTransformerStatus:
        installed = (
            importlib.util.find_spec("transformers") is not None
            and importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("PIL") is not None
            and importlib.util.find_spec("timm") is not None
            and importlib.util.find_spec("torchvision") is not None
        )
        weights_present = (
            (self.weights_dir / "config.json").is_file()
            and (self.weights_dir / "preprocessor_config.json").is_file()
            and any(
                (self.weights_dir / name).is_file()
                for name in ("model.safetensors", "pytorch_model.bin")
            )
        )
        license_info = None
        dependency_licenses = {}
        resource_info = None
        allowed = True
        if self.registry is not None:
            record = self.registry.maybe_get(MODEL_ID)
            if record is None:
                allowed = False
            elif self.gate is not None:
                decision = self.gate.evaluate(record)
                license_info = decision.model_dump(mode="json")
                allowed = decision.allowed
            pdf_record = self.registry.maybe_get("pymupdf")
            if pdf_record is None:
                allowed = False
            elif self.gate is not None:
                decision = self.gate.evaluate(pdf_record)
                dependency_licenses[pdf_record.id] = decision.model_dump(mode="json")
                allowed = allowed and decision.allowed
        if self.resources is not None and not self.resources.is_loaded(MODEL_ID):
            memory_est_mb = (
                float(record.memory_est_mb or 400)
                if self.registry is not None and record is not None
                else 400.0
            )
            heavy = (
                self.resources.settings.resources.heavy_model_threshold_mb
                <= memory_est_mb
            )
            decision = self.resources.evaluate_load(
                model_id=MODEL_ID,
                memory_est_mb=memory_est_mb,
                heavy=heavy,
                device=["CPU"],
            )
            resource_info = decision.to_public_dict()
            allowed = allowed and decision.allowed
        elif self.resources is not None:
            resource_info = {
                "model_id": MODEL_ID,
                "allowed": True,
                "reason": "RESOURCE_MODEL_ALREADY_LOADED",
            }

        available = installed and weights_present and allowed
        if not installed:
            message = (
                "transformers, torch, Pillow, timm ou torchvision absent: "
                "Table Transformer indisponible."
            )
        elif not weights_present:
            message = f"Poids Table Transformer absents de {self.weights_dir}; aucun telechargement automatique."
        elif not allowed:
            message = "Licence ou ressources indisponibles pour Table Transformer."
        else:
            message = "Table Transformer local pret pour la detection de tableaux."
        return TableTransformerStatus(
            installed=installed,
            weights_present=weights_present,
            available=available,
            weights_dir=str(self.weights_dir),
            message=message,
            license=license_info,
            dependency_licenses=dependency_licenses,
            resource=resource_info,
        )

    def detect(self, image: Any, *, page_number: int = 1) -> dict[str, Any]:
        if self._model is None:
            status = self.status()
            if not status.available:
                raise LayoutEngineUnavailableError(
                    status.message,
                    details={
                        "engine": "table-transformer",
                        "weights_dir": status.weights_dir,
                        "automatic_download": False,
                    },
                )
            record = self.registry.get(MODEL_ID) if self.registry is not None else None
            if record is not None and self.gate is not None:
                self.gate.ensure(record)
                self.gate.ensure(self.registry.get("pymupdf"))
            acquired = False
            if self.resources is not None:
                memory_est_mb = float(record.memory_est_mb or 400) if record else 400.0
                heavy = (
                    self.resources.settings.resources.heavy_model_threshold_mb
                    <= memory_est_mb
                )
                self.resources.acquire(
                    MODEL_ID,
                    memory_est_mb=memory_est_mb,
                    heavy=heavy,
                    device=["CPU"],
                )
                acquired = True
            try:
                from transformers import AutoImageProcessor, TableTransformerForObjectDetection

                self._processor = AutoImageProcessor.from_pretrained(
                    str(self.weights_dir), local_files_only=True
                )
                self._model = TableTransformerForObjectDetection.from_pretrained(
                    str(self.weights_dir), local_files_only=True
                )
                self._model.to("cpu")
                self._model.eval()
            except Exception as exc:
                self._processor = self._model = None
                if acquired and self.resources is not None:
                    self.resources.release(MODEL_ID)
                raise LayoutEngineUnavailableError(
                    f"Chargement local de Table Transformer impossible: {type(exc).__name__}: {exc}",
                    details={"engine": "table-transformer", "weights_dir": str(self.weights_dir)},
                ) from exc

        import torch

        inputs = self._processor(images=image, return_tensors="pt")
        with torch.inference_mode():
            outputs = self._model(**inputs)
        height, width = image.size[1], image.size[0]
        detections = self._processor.post_process_object_detection(
            outputs,
            threshold=0.5,
            target_sizes=torch.tensor([[height, width]]),
        )[0]
        labels = self._model.config.id2label
        tables = []
        for score, label_id, box in zip(
            detections["scores"], detections["labels"], detections["boxes"]
        ):
            label = str(labels.get(int(label_id), ""))
            if "table" not in label.lower():
                continue
            tables.append(
                {
                    "label": label,
                    "score": float(score),
                    "bbox": [round(float(value), 2) for value in box.tolist()],
                }
            )
        return {"page_number": page_number, "tables": tables}

    def unload(self) -> None:
        self._model = self._processor = None
        if self.resources is not None:
            self.resources.release(MODEL_ID)
        gc.collect()


__all__ = ["TableTransformerAdapter", "TableTransformerStatus"]
