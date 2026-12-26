"""Isolated LayoutLMv3 FUNSD inference adapter."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


class LayoutLMv3Adapter:
    def __init__(self, settings) -> None:
        self.project_root = Path(settings.project_root)
        self.python = self.project_root / ".venv-layoutlm" / "Scripts" / "python.exe"
        self.model_dir = self.project_root / "storage" / "models" / "layoutlmv3-funsd"

    def status(self) -> dict[str, Any]:
        available = (
            self.python.is_file()
            and self.model_dir.is_dir()
            and (self.model_dir / "model.safetensors").is_file()
        )
        return {
            "available": available,
            "license": "CC-BY-NC-SA-4.0",
            "checkpoint": str(self.model_dir),
            "python": str(self.python),
            "task": "FUNSD token classification",
            "message": (
                "LayoutLMv3 FUNSD operationnel dans l'environnement isole."
                if available
                else "LayoutLMv3 checkpoint ou environnement isole absent."
            ),
        }

    def analyze(
        self,
        image_path: str | Path,
        words: list[str],
        boxes: list[list[int]],
    ) -> dict[str, Any]:
        status = self.status()
        if not status["available"]:
            raise RuntimeError(status["message"])
        script = (
            "import json,torch,sys;"
            "from PIL import Image;"
            "from transformers import LayoutLMv3Processor,LayoutLMv3ForTokenClassification;"
            f"p={str(self.model_dir)!r};"
            f"image=Image.open({str(image_path)!r}).convert('RGB');"
            f"words={words!r};"
            f"boxes={boxes!r};"
            "processor=LayoutLMv3Processor.from_pretrained(p,apply_ocr=False,local_files_only=True);"
            "model=LayoutLMv3ForTokenClassification.from_pretrained(p,local_files_only=True).cpu().eval();"
            "enc=processor(images=[image],text=[words],boxes=[boxes],return_tensors='pt',padding=True,truncation=True);"
            "logits=model(**enc).logits;"
            "ids=logits.argmax(-1).squeeze(0).tolist();"
            "print('__LAYOUTLMV3_JSON__'+json.dumps({'labels':model.config.id2label,'ids':ids,'shape':list(logits.shape),'words':words}))"
        )
        completed = subprocess.run(
            [str(self.python), "-c", script],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
            cwd=str(self.project_root),
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr[-1000:] or "LayoutLMv3 inference failed")
        marker = "__LAYOUTLMV3_JSON__"
        payload = next(
            (line[len(marker):] for line in reversed(completed.stdout.splitlines()) if line.startswith(marker)),
            None,
        )
        if payload is None:
            raise RuntimeError("LayoutLMv3 produced no JSON payload")
        data = json.loads(payload)
        data["engine"] = "layoutlmv3-funsd"
        data["real_inference"] = True
        return data
