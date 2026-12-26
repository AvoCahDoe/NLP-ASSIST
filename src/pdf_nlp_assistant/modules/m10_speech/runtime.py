"""Lazy, CPU-only ASR and TTS loaders backed by registry/gate/resources."""
from __future__ import annotations

from typing import Any

import gc
import importlib.util
from io import BytesIO
from pathlib import Path
import wave

from pdf_nlp_assistant.core.errors import ResourceUnavailableError
from pdf_nlp_assistant.runtime.local_weights import (
    cached_transformer_directory,
    has_tokenizer_assets,
    has_transformer_weights,
)

TTS_REPOSITORIES = {
    "mms-tts-ara": "facebook/mms-tts-ara",
    "mms-tts-fra": "facebook/mms-tts-fra",
    "mms-tts-eng": "facebook/mms-tts-eng",
}


class LocalSpeechRuntime:
    ASR_ID = "whisper-small"
    MMS_ASR_ID = "mms-asr"
    TTS_MODEL_IDS = {"ar": "mms-tts-ara", "fr": "mms-tts-fra", "en": "mms-tts-eng"}
    TTS_ID = "mms-tts-eng"  # default TTS model ID
    SPEECHT5_MODEL_DIR = "speecht5"
    SPEECHT5_VOCODER_DIR = "speecht5_hifigan"

    def __init__(self, registry, gate, resources, weights_dir: Path, *, cpu_threads: int = 4) -> None:
        self.registry, self.gate, self.resources = registry, gate, resources
        self.weights_dir, self.cpu_threads = Path(weights_dir), cpu_threads
        self.loaded_id: str | None = None
        self.model = self.processor = self.vocoder = None
        self.last_error: str | None = None
        self.current_language: str | None = None

    def _model_directory(self, model_id: str) -> Path:
        local_dir = self.weights_dir / model_id
        if has_transformer_weights(local_dir) and has_tokenizer_assets(local_dir):
            return local_dir
        repository = TTS_REPOSITORIES.get(model_id)
        cached_dir = cached_transformer_directory(repository) if repository else None
        if (
            cached_dir is not None
            and has_transformer_weights(cached_dir)
            and has_tokenizer_assets(cached_dir)
        ):
            return cached_dir
        return local_dir

    def _availability(
        self,
        model_id: str,
        packages: tuple[str, ...],
        *,
        required_paths: tuple[str, ...] = (),
        required_path_alternatives: tuple[tuple[str, ...], ...] = (),
        transformer_weights: bool = False,
        tokenizer_assets: bool = False,
    ) -> dict:
        record = self.registry.get(model_id)
        license = self.gate.evaluate(record)
        model_path = self._model_directory(model_id)
        missing_paths = [
            name for name in required_paths if not (model_path / name).is_file()
        ]
        missing_paths.extend(
            " or ".join(names)
            for names in required_path_alternatives
            if not any((model_path / name).is_file() for name in names)
        )
        weights_present = (
            has_transformer_weights(model_path)
            if transformer_weights
            else model_path.is_dir()
            and all((model_path / name).is_file() for name in required_paths)
            and all(
                any((model_path / name).is_file() for name in names)
                for names in required_path_alternatives
            )
        )
        tokenizer_present = not tokenizer_assets or has_tokenizer_assets(model_path)
        package_state = {name: importlib.util.find_spec(name) is not None for name in packages}
        resource = None
        if license.allowed and "CPU" in record.device:
            resource = self.resources.evaluate_load(
                model_id=model_id,
                memory_est_mb=record.memory_est_mb,
                heavy=record.is_heavy(self.resources.settings.resources.heavy_model_threshold_mb),
                device=["CPU"],
            )
        if not license.allowed:
            reason = license.reason
        elif "CPU" not in record.device:
            reason = "RESOURCE_DEVICE_UNAVAILABLE: model is not registered for CPU"
        elif not model_path.is_dir():
            reason = "MODEL_UNAVAILABLE: local pretrained weights are missing"
        elif not weights_present:
            reason = "MODEL_UNAVAILABLE: complete local model weights are missing"
        elif missing_paths:
            reason = "MODEL_UNAVAILABLE: required local companion assets are missing"
        elif not tokenizer_present:
            reason = "MODEL_UNAVAILABLE: local tokenizer assets are missing"
        elif not all(package_state.values()):
            reason = "MODEL_UNAVAILABLE: required runtime packages are missing"
        elif resource is not None and not resource.allowed:
            reason = resource.reason
        else:
            reason = None
        return {"model_id": model_id, "available": bool(license.allowed and "CPU" in record.device and weights_present and not missing_paths and tokenizer_present and all(package_state.values()) and resource and resource.allowed), "weights_path": str(model_path), "weights_present": weights_present, "tokenizer_present": tokenizer_present, "missing_companion_paths": missing_paths, "packages": package_state, "license": license.to_public_dict(), "resource": resource.to_public_dict() if resource else None, "reason": reason, "loaded": self.loaded_id == model_id}

    def asr_availability(self) -> dict:
        return self._availability(
            self.ASR_ID,
            ("faster_whisper",),
            required_paths=("model.bin", "config.json", "tokenizer.json"),
            required_path_alternatives=(("vocabulary.json", "vocabulary.txt"),),
        )

    def mms_asr_availability(self) -> dict:
        model_id = self.MMS_ASR_ID
        record = self.registry.get(model_id)
        license = self.gate.evaluate(record)
        model_path = self.weights_dir / "mms-asr"
        weights_present = has_transformer_weights(model_path)
        processor_present = (model_path / "preprocessor_config.json").is_file() or (model_path / "config.json").is_file()
        packages = {
            name: importlib.util.find_spec(name) is not None
            for name in ("transformers", "torch")
        }
        adapters = {
            code: (model_path / f"adapter.{code}.safetensors").is_file()
            or (model_path / f"adapter.{code}.bin").is_file()
            for code in ("eng", "fra", "ara")
        }
        resource = None
        if license.allowed:
            resource = self.resources.evaluate_load(
                model_id=model_id,
                memory_est_mb=record.memory_est_mb,
                heavy=True,
                device=["CPU"],
            )
        available = bool(
            license.allowed
            and weights_present
            and processor_present
            and all(packages.values())
            and all(adapters.values())
            and resource
            and resource.allowed
        )
        if not license.allowed:
            reason = license.reason
        elif not weights_present:
            reason = "MODEL_UNAVAILABLE: MMS-ASR weights missing"
        elif not processor_present:
            reason = "MODEL_UNAVAILABLE: MMS-ASR processor config missing"
        elif not all(adapters.values()):
            reason = "MODEL_UNAVAILABLE: MMS-ASR adapters missing"
        elif not all(packages.values()):
            reason = "MODEL_UNAVAILABLE: MMS-ASR runtime packages missing"
        elif resource is not None and not resource.allowed:
            reason = resource.reason
        else:
            reason = None
        return {
            "model_id": model_id,
            "available": available,
            "weights_present": weights_present,
            "processor_present": processor_present,
            "adapters": adapters,
            "weights_path": str(model_path),
            "packages": packages,
            "license": license.to_public_dict(),
            "resource": resource.to_public_dict() if resource else None,
            "reason": reason,
            "loaded": self.loaded_id == model_id,
            "darija_supported": False,
        }

    def _tts_model_id(self, language: str) -> str:
        try:
            return self.TTS_MODEL_IDS[language]
        except KeyError as exc:
            raise ValueError(f"unsupported TTS language: {language}") from exc

    def tts_availability(self, language: str = "en") -> dict:
        model_id = self._tts_model_id(language)
        return self._availability(
            model_id,
            ("transformers", "torch"),
            transformer_weights=True,
            tokenizer_assets=True,
        )

    def tts_alias_availability(self) -> dict:
        record = self.registry.get("mms-tts")
        license = self.gate.evaluate(record)
        routes = {
            language: self.tts_availability(language)
            for language in self.TTS_MODEL_IDS
        }
        missing_routes = [
            status.get("reason") or f"{status['model_id']} unavailable"
            for status in routes.values()
            if not status["available"]
        ]
        reason = license.reason if not license.allowed else (missing_routes[0] if missing_routes else None)
        return {
            "model_id": "mms-tts",
            "available": license.allowed and all(status["available"] for status in routes.values()),
            "adapter_implemented": True,
            "languages": list(self.TTS_MODEL_IDS),
            "routes": {
                language: {
                    "model_id": status["model_id"],
                    "available": status["available"],
                    "reason": status["reason"],
                }
                for language, status in routes.items()
            },
            "license": license.to_public_dict(),
            "reason": reason,
        }

    def speecht5_availability(self) -> dict:
        model_id = "speecht5"
        record = self.registry.get(model_id)
        license = self.gate.evaluate(record)
        model_path = self.weights_dir / self.SPEECHT5_MODEL_DIR
        vocoder_path = self.weights_dir / self.SPEECHT5_VOCODER_DIR
        processor_present = all(
            (model_path / name).is_file()
            for name in ("config.json", "preprocessor_config.json", "spm_char.model", "tokenizer_config.json")
        )
        weights_present = (model_path / "pytorch_model.bin").is_file()
        vocoder_present = (vocoder_path / "pytorch_model.bin").is_file()
        packages = {
            name: importlib.util.find_spec(name) is not None
            for name in ("transformers", "torch", "numpy")
        }
        resource = None
        if license.allowed:
            resource = self.resources.evaluate_load(
                model_id=model_id,
                memory_est_mb=record.memory_est_mb,
                heavy=record.is_heavy(self.resources.settings.resources.heavy_model_threshold_mb),
                device=["CPU"],
            )
        available = bool(
            license.allowed
            and weights_present
            and vocoder_present
            and processor_present
            and all(packages.values())
            and resource
            and resource.allowed
        )
        if not license.allowed:
            reason = license.reason
        elif not weights_present:
            reason = "MODEL_UNAVAILABLE: SpeechT5 checkpoint missing"
        elif not vocoder_present:
            reason = "MODEL_UNAVAILABLE: SpeechT5 HiFi-GAN vocoder missing"
        elif not processor_present:
            reason = "MODEL_UNAVAILABLE: SpeechT5 processor/tokenizer assets missing"
        elif not all(packages.values()):
            reason = "MODEL_UNAVAILABLE: SpeechT5 runtime packages missing"
        elif resource is not None and not resource.allowed:
            reason = resource.reason
        else:
            reason = None
        return {
            "model_id": model_id,
            "available": available,
            "weights_present": weights_present,
            "vocoder_present": vocoder_present,
            "processor_present": processor_present,
            "weights_path": str(model_path),
            "vocoder_path": str(vocoder_path),
            "packages": packages,
            "license": license.to_public_dict(),
            "resource": resource.to_public_dict() if resource else None,
            "reason": reason,
            "loaded": self.loaded_id == model_id,
        }

    def tts_engines_availability(self) -> dict:
        alias = self.tts_alias_availability()
        extra = self.speecht5_availability()
        return {
            "alias": alias,
            "extra": extra,
            "available": bool(alias["available"] or extra["available"]),
        }

    def load_speecht5(self) -> None:
        status = self.speecht5_availability()
        model_id = "speecht5"
        self._start_load(model_id, status)
        if self.loaded_id == model_id and self.model is not None:
            return
        if self.loaded_id and self.loaded_id != model_id:
            self.unload()
        try:
            import torch  # noqa: F401 - fail early if missing
            from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor
            model_path = self.weights_dir / self.SPEECHT5_MODEL_DIR
            vocoder_path = self.weights_dir / self.SPEECHT5_VOCODER_DIR
            self.processor = SpeechT5Processor.from_pretrained(
                str(model_path), local_files_only=True
            )
            self.model = SpeechT5ForTextToSpeech.from_pretrained(
                str(model_path), local_files_only=True
            ).to("cpu").eval()
            self.vocoder = SpeechT5HifiGan.from_pretrained(
                str(vocoder_path), local_files_only=True
            ).to("cpu").eval()
            self.loaded_id = model_id
        except Exception as exc:
            self.resources.release(model_id)
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise ResourceUnavailableError(
                "MODEL_UNAVAILABLE: local SpeechT5 assets failed to load",
                details={"reason": "MODEL_UNAVAILABLE", "model_id": model_id, "error": self.last_error},
            ) from exc

    def synthesize_speecht5_wav(self, text: str) -> bytes:
        self.load_speecht5()
        import numpy as np
        import torch
        inputs = self.processor(text=text, return_tensors="pt")
        speaker_embeddings = torch.zeros((1, 512), dtype=torch.float32)
        with torch.inference_mode():
            waveform = self.model.generate_speech(
                **inputs,
                speaker_embeddings=speaker_embeddings,
                vocoder=self.vocoder,
            )
        samples = np.clip(
            np.rint(waveform.detach().cpu().float().numpy().reshape(-1) * 32767),
            -32768,
            32767,
        ).astype("<i2")
        output = BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(samples.tobytes())
        return output.getvalue()

    def _start_load(self, model_id: str, status: dict) -> None:
        if self.loaded_id and self.loaded_id != model_id:
            self.unload()
        if self.loaded_id == model_id and self.model is not None:
            return
        if not status["available"]:
            reason = status.get("reason") or "MODEL_UNAVAILABLE"
            code = "LICENSE_BLOCKED" if str(reason).startswith("LICENSE") else ("RESOURCE_BLOCKED" if str(reason).startswith("RESOURCE") else "MODEL_UNAVAILABLE")
            self.last_error = reason
            raise ResourceUnavailableError(f"{code}: {reason}", details={"reason": code, "model_id": model_id})
        record = self.registry.get(model_id)
        self.gate.ensure(record)
        self.resources.acquire(
            model_id,
            memory_est_mb=record.memory_est_mb,
            heavy=record.is_heavy(self.resources.settings.resources.heavy_model_threshold_mb),
            device=["CPU"],
        )

    def load_asr(self):
        status = self.asr_availability()
        self._start_load(self.ASR_ID, status)
        if self.model is None:
            try:
                from faster_whisper import WhisperModel
                self.model = WhisperModel(str(self.weights_dir / self.ASR_ID), device="cpu", compute_type="int8", cpu_threads=self.cpu_threads, num_workers=1)
                self.loaded_id = self.ASR_ID
            except Exception as exc:
                self.resources.release(self.ASR_ID)
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise ResourceUnavailableError("MODEL_UNAVAILABLE: local Whisper weights failed to load", details={"reason": "MODEL_UNAVAILABLE", "model_id": self.ASR_ID, "error": self.last_error}) from exc
        return self.model

    def load_mms_asr(self, language: str = "eng") -> None:
        status = self.mms_asr_availability()
        model_id = self.MMS_ASR_ID
        self._start_load(model_id, status)
        adapter = {"ar": "ara", "fr": "fra", "en": "eng"}.get(language, "eng")
        if adapter not in status["adapters"] or not status["adapters"][adapter]:
            raise ResourceUnavailableError(
                "MODEL_UNAVAILABLE: MMS-ASR language adapter missing",
                details={"reason": "MODEL_UNAVAILABLE", "model_id": model_id, "language": language},
            )
        if self.loaded_id == model_id and self.model is not None and self.processor is not None:
            try:
                self.processor.tokenizer.set_target_lang(adapter)
                self.model.load_adapter(adapter)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise ResourceUnavailableError(
                    "MODEL_UNAVAILABLE: MMS-ASR adapter failed to load",
                    details={"reason": "MODEL_UNAVAILABLE", "model_id": model_id, "language": language, "error": self.last_error},
                ) from exc
            return
        if self.loaded_id and self.loaded_id != model_id:
            self.unload()
        try:
            from transformers import AutoProcessor, Wav2Vec2ForCTC
            model_path = self.weights_dir / "mms-asr"
            self.processor = AutoProcessor.from_pretrained(
                str(model_path), local_files_only=True
            )
            self.model = Wav2Vec2ForCTC.from_pretrained(
                str(model_path), local_files_only=True
            ).to("cpu").eval()
            self.processor.tokenizer.set_target_lang(adapter)
            self.model.load_adapter(adapter)
            self.loaded_id = model_id
        except Exception as exc:
            self.resources.release(model_id)
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise ResourceUnavailableError(
                "MODEL_UNAVAILABLE: local MMS-ASR failed to load",
                details={"reason": "MODEL_UNAVAILABLE", "model_id": model_id, "language": language, "error": self.last_error},
            ) from exc

    def transcribe_mms_asr(
        self,
        path: Path,
        *,
        language: str | None = "eng",
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        language_code = language if language in {"ar", "fr", "en"} else "en"
        self.load_mms_asr(language_code)
        import numpy as np
        import torch
        import wave
        with wave.open(str(path), "rb") as wav:
            sample_rate = wav.getframerate()
            frames = wav.readframes(wav.getnframes())
        if sample_rate != 16000:
            raise ResourceUnavailableError(
                "MODEL_UNAVAILABLE: MMS-ASR requires 16 kHz mono WAV",
                details={"reason": "MODEL_UNAVAILABLE", "model_id": self.MMS_ASR_ID},
            )
        samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        inputs = self.processor(samples, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        ids = torch.argmax(logits, dim=-1)[0]
        text = self.processor.decode(ids)
        info = {
            "language": language_code,
            "language_probability": None,
        }
        return [{"start": 0.0, "end": float(len(samples) / 16000), "text": str(text).strip()}], info

    @staticmethod
    def _decode_audio_without_metadata_errors(path: Path):
        import av
        import numpy as np

        decoded_frames = []
        with av.open(str(path), mode="r") as container:
            stream = next(
                (item for item in container.streams if item.type == "audio"), None
            )
            if stream is None:
                raise ValueError("audio stream not found")
            resampler = av.AudioResampler(
                format="s16", layout="mono", rate=16000
            )
            for frame in container.decode(stream):
                frame.pts = None
                decoded_frames.extend(resampler.resample(frame))
            decoded_frames.extend(resampler.resample(None))
        if not decoded_frames:
            raise ValueError("audio stream contains no frames")
        samples = np.concatenate(
            [frame.to_ndarray() for frame in decoded_frames], axis=1
        )
        return samples.flatten().astype(np.float32) / 32768.0

    def transcribe(self, path: Path, *, language: str | None, beam_size: int = 5, vad_filter: bool = True):
        model = self.load_asr()
        options = {
            "language": language,
            "task": "transcribe",
            "beam_size": beam_size,
            "vad_filter": vad_filter,
            "word_timestamps": False,
        }
        try:
            segments, info = model.transcribe(str(path), **options)
        except TypeError as exc:
            if "metadata_errors" not in str(exc):
                raise
            samples = self._decode_audio_without_metadata_errors(Path(path))
            segments, info = model.transcribe(samples, **options)
        return [{"start": float(segment.start), "end": float(segment.end), "text": str(segment.text).strip()} for segment in segments], info

    def load_tts(self, language: str = "en") -> None:
        model_id = self._tts_model_id(language)
        status = self.tts_availability(language)
        self._start_load(model_id, status)
        if self.model is None:
            try:
                import torch  # noqa: F401 - fail early if missing
                from transformers import AutoTokenizer, VitsModel
                base = self._model_directory(model_id)
                self.processor = AutoTokenizer.from_pretrained(
                    str(base), local_files_only=True
                )
                self.model = VitsModel.from_pretrained(
                    str(base), local_files_only=True
                ).to("cpu").eval()
                self.loaded_id = model_id
            except Exception as exc:
                self.resources.release(model_id)
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise ResourceUnavailableError("MODEL_UNAVAILABLE: local MMS-TTS assets failed to load", details={"reason": "MODEL_UNAVAILABLE", "model_id": model_id, "error": self.last_error}) from exc

    def synthesize_wav(self, text: str, language: str = "en") -> bytes:
        model_id = self._tts_model_id(language)
        if self.loaded_id != model_id:
            self.load_tts(language)
        import numpy as np
        import torch
        inputs = self.processor(text=text, return_tensors="pt")
        with torch.inference_mode():
            waveform = self.model(**inputs).waveform
        samples = np.clip(np.rint(waveform.detach().cpu().float().numpy().reshape(-1) * 32767), -32768, 32767).astype("<i2")
        output = BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(16000); wav.writeframes(samples.tobytes())
        return output.getvalue()

    def unload(self) -> str | None:
        previous = self.loaded_id
        self.model = self.processor = None
        self.loaded_id = None
        if previous:
            self.resources.release(previous)
            gc.collect()
        return previous

    def info(self) -> dict:
        return {"loaded_model": self.loaded_id, "last_error": self.last_error}
