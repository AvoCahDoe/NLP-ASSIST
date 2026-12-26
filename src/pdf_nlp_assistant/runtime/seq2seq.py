"""Local-only lazy runtime for compatible Hugging Face seq2seq models."""
from __future__ import annotations

import gc
import importlib.util
from pathlib import Path

from pdf_nlp_assistant.core.errors import ResourceUnavailableError
from pdf_nlp_assistant.runtime.local_weights import (
    cached_transformer_directory,
    has_tokenizer_assets,
    has_transformer_weights,
)

HF_REPOSITORIES = {
    "m2m100-418m": "facebook/m2m100_418M",
    "bart-large-cnn": "facebook/bart-large-cnn",
    "mt5-base": "google/mt5-base",
    "mT5_multilingual_XLSum": "csebuetnlp/mT5_multilingual_XLSum",
    "nllb-600m": "facebook/nllb-200-distilled-600M",
    "mbart-50": "facebook/mbart-large-50-many-to-many-mmt",
    "opus-mt-ar-fr": "Helsinki-NLP/opus-mt-ar-fr",
}


class LocalSeq2SeqRuntime:
    """Shares one CPU seq2seq model slot across summarization and translation."""

    def __init__(self, registry, gate, resources, weights_dir: Path) -> None:
        self.registry, self.gate, self.resources = registry, gate, resources
        self.weights_dir = Path(weights_dir)
        self.loaded_id: str | None = None
        self.tokenizer = None
        self.model = None
        self.last_error: str | None = None

    def _model_directory(self, model_id: str) -> Path:
        phase2_dir = self.weights_dir / "phase2" / model_id
        if has_transformer_weights(phase2_dir) and has_tokenizer_assets(phase2_dir):
            return phase2_dir
        local_dir = self.weights_dir / model_id
        if has_transformer_weights(local_dir) and has_tokenizer_assets(local_dir):
            return local_dir
        repository = HF_REPOSITORIES.get(model_id)
        cached_dir = cached_transformer_directory(repository) if repository else None
        if (
            cached_dir is not None
            and has_transformer_weights(cached_dir)
            and has_tokenizer_assets(cached_dir)
        ):
            return cached_dir
        return local_dir

    def availability(self, model_id: str) -> dict:
        record = self.registry.get(model_id)
        allowed = self.gate.evaluate(record)
        path = self._model_directory(model_id)
        has_transformers = importlib.util.find_spec("transformers") is not None
        installed = has_transformer_weights(path)
        tokenizer_present = has_tokenizer_assets(path)
        already_loaded = self.loaded_id == model_id and self.model is not None
        resource = None
        reason = None
        if not allowed.allowed:
            reason = allowed.reason
        elif not already_loaded:
            resource = self.resources.evaluate_load(model_id=model_id, memory_est_mb=record.memory_est_mb, heavy=record.is_heavy(self.resources.settings.resources.heavy_model_threshold_mb), device=["CPU"])
        if allowed.allowed and not installed:
            reason = "MODEL_UNAVAILABLE: local weights are missing"
        elif allowed.allowed and not tokenizer_present:
            reason = "MODEL_UNAVAILABLE: local tokenizer assets are missing"
        elif allowed.allowed and installed and not has_transformers:
            reason = "MODEL_UNAVAILABLE: transformers is not installed"
        elif allowed.allowed and installed and has_transformers and not already_loaded and resource is not None and not resource.allowed:
            reason = resource.reason
        resource_allowed = already_loaded or (resource is not None and resource.allowed)
        return {"model_id": model_id, "available": bool(allowed.allowed and installed and tokenizer_present and has_transformers and resource_allowed), "weights_path": str(path), "weights_present": installed, "tokenizer_present": tokenizer_present, "transformers_installed": has_transformers, "license": allowed.to_public_dict(), "resource": resource.to_public_dict() if resource else None, "reason": reason, "loaded": already_loaded}

    def load(self, model_id: str):
        if self.loaded_id == model_id and self.model is not None:
            return self.tokenizer, self.model
        if self.loaded_id:
            self.unload()
        info = self.availability(model_id)
        if not info["available"]:
            self.last_error = info["reason"] or "MODEL_UNAVAILABLE"
            reason = str(info["reason"] or "MODEL_UNAVAILABLE").split(":", 1)[0]
            raise ResourceUnavailableError(
                self.last_error,
                details={"reason": reason, "model_id": model_id},
            )
        record = self.registry.get(model_id)
        self.gate.ensure(record)
        heavy = self.resources.settings.resources.heavy_model_threshold_mb <= (record.memory_est_mb or 0)
        self.resources.acquire(model_id, memory_est_mb=record.memory_est_mb, heavy=heavy, device=["CPU"])
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            model_dir = str(self._model_directory(model_id))
            tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True)
            model.to("cpu"); model.eval()
            self.tokenizer, self.model, self.loaded_id = tokenizer, model, model_id
            self.last_error = None
            return tokenizer, model
        except Exception as exc:
            self.resources.release(model_id)
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise ResourceUnavailableError("MODEL_UNAVAILABLE: local model loading failed", details={"model_id": model_id, "error": self.last_error}) from exc

    def generate(self, model_id: str, text: str, *, max_input_tokens: int, max_new_tokens: int, prefix: str = "", source_lang_code: str | None = None, target_lang_code: str | None = None, num_beams: int = 4) -> str:
        return self.generate_batch(model_id, [text], max_input_tokens=max_input_tokens, max_new_tokens=max_new_tokens, prefix=prefix, source_lang_code=source_lang_code, target_lang_code=target_lang_code, num_beams=num_beams)[0]

    def generate_batch(self, model_id: str, texts: list[str], *, max_input_tokens: int, max_new_tokens: int, prefix: str = "", source_lang_code: str | None = None, target_lang_code: str | None = None, num_beams: int = 4) -> list[str]:
        tokenizer, model = self.load(model_id)
        import torch
        if source_lang_code and hasattr(tokenizer, "src_lang"):
            tokenizer.src_lang = source_lang_code
        encoded = tokenizer([prefix + text for text in texts], return_tensors="pt", padding=True, truncation=False)
        if encoded["input_ids"].shape[1] > max_input_tokens:
            raise ValueError("input chunk exceeds model token limit; split the source into smaller chunks")
        with torch.inference_mode():
            kwargs = {"max_new_tokens": max_new_tokens, "num_beams": num_beams, "no_repeat_ngram_size": 3}
            if target_lang_code:
                code_map = getattr(tokenizer, "lang_code_to_id", {})
                target_token_id = code_map.get(target_lang_code)
                if target_token_id is None:
                    candidate_id = tokenizer.convert_tokens_to_ids(target_lang_code)
                    if candidate_id != getattr(tokenizer, "unk_token_id", None):
                        target_token_id = candidate_id
                if target_token_id is None:
                    raise ValueError(f"target language code unsupported by {model_id}: {target_lang_code}")
                kwargs["forced_bos_token_id"] = target_token_id
            output = model.generate(**encoded, **kwargs)
        return [tokenizer.decode(row, skip_special_tokens=True).strip() for row in output]

    def unload(self) -> None:
        if self.loaded_id:
            model_id = self.loaded_id
            self.model = self.tokenizer = None
            self.loaded_id = None
            self.resources.release(model_id)
            gc.collect()

    def info(self) -> dict:
        return {"loaded_model": self.loaded_id, "last_error": self.last_error}
