"""Audio-to-text and local-only English TTS business logic."""
from __future__ import annotations

import importlib.util
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any

from pdf_nlp_assistant.core.errors import ResourceUnavailableError
from pdf_nlp_assistant.modules.m10_speech.audio_store import AudioStore, SpeechInputError
from pdf_nlp_assistant.modules.m10_speech.runtime import LocalSpeechRuntime
from pdf_nlp_assistant.runtime.local_weights import has_transformer_weights


SUPPORTED_LANGUAGES = {"ar", "fr", "en"}
LANGUAGE_LABELS = {"ar": "Arabic (Whisper generic Arabic; FLEURS local set is Egyptian Arabic)", "fr": "French", "en": "English"}


def normalize_arabic_for_evaluation(text: str) -> str:
    """Optional evaluation normalization; raw ASR output is always preserved."""
    value = unicodedata.normalize("NFKC", text or "")
    value = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", value)
    value = value.translate(str.maketrans({"\u0623": "\u0627", "\u0625": "\u0627", "\u0622": "\u0627", "\u0671": "\u0627", "\u0649": "\u064a", "\u0629": "\u0647"}))
    value = re.sub(r"[^\w\s\u0600-\u06FF]", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def _edit_distance(left: list[str], right: list[str]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, token in enumerate(left, 1):
        current = [i]
        for j, other in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (token != other)))
        previous = current
    return previous[-1]


def word_error_rate(reference: str, hypothesis: str, *, arabic_normalize: bool = False) -> float:
    if arabic_normalize:
        reference, hypothesis = normalize_arabic_for_evaluation(reference), normalize_arabic_for_evaluation(hypothesis)
    ref, hyp = (reference or "").casefold().split(), (hypothesis or "").casefold().split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / len(ref)


def character_error_rate(reference: str, hypothesis: str, *, arabic_normalize: bool = False) -> float:
    if arabic_normalize:
        reference, hypothesis = normalize_arabic_for_evaluation(reference), normalize_arabic_for_evaluation(hypothesis)
    ref = list(re.sub(r"\s+", " ", (reference or "").casefold()).strip())
    hyp = list(re.sub(r"\s+", " ", (hypothesis or "").casefold()).strip())
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / len(ref)


class SpeechService:
    MAX_TEXT_CHARS = 5000

    def __init__(self, *, store: AudioStore, runtime: LocalSpeechRuntime, settings, registry, gate) -> None:
        self.store, self.runtime, self.settings = store, runtime, settings
        self.registry, self.gate = registry, gate

    def upload(self, stream, filename: str | None) -> dict[str, Any]:
        return self.store.save_upload(stream, filename)

    def transcribe(self, audio_id: str, *, language: str = "auto", beam_size: int = 5, vad_filter: bool = True, normalize_for_evaluation: bool = False, model_id: str = "whisper-small") -> dict[str, Any]:
        if language == "darija":
            raise SpeechInputError("DARIJA_ASR_UNAVAILABLE", "La darija marocaine est distincte de l'arabe égyptien ar_eg; aucun modèle Darija n'est disponible localement", 422)
        if language not in {"auto", *SUPPORTED_LANGUAGES}:
            raise SpeechInputError("ASR_LANGUAGE_UNSUPPORTED", "Langues prises en charge: auto, ar, fr, en")
        if not 1 <= beam_size <= 10:
            raise SpeechInputError("ASR_PARAMETER_INVALID", "beam_size doit être entre 1 et 10")
        metadata = self.store.metadata(audio_id)
        path = self.store.path(audio_id)
        try:
            if model_id == "mms-asr":
                if language in {"auto", "darija"}:
                    raise SpeechInputError("MMS_ASR_LANGUAGE_UNSUPPORTED", "MMS-ASR exige eng/fra/ara; Darija non supportee")
                segments, info = self.runtime.transcribe_mms_asr(
                    path,
                    language=language,
                )
                asr_model_id = self.runtime.MMS_ASR_ID
            else:
                segments, info = self.runtime.transcribe(path, language=None if language == "auto" else language, beam_size=beam_size, vad_filter=vad_filter)
                asr_model_id = self.runtime.ASR_ID
            transcript = " ".join(segment["text"] for segment in segments).strip()
            detected = getattr(info, "language", None) or (language if language != "auto" else None)
            result = {"audio_id": audio_id, "transcript": transcript, "segments": segments, "language": detected, "language_probability": getattr(info, "language_probability", None), "language_label": LANGUAGE_LABELS.get(detected, "unknown"), "model_id": asr_model_id, "compute_type": "int8 CPU", "audio_metadata": metadata, "arabic_normalized_for_evaluation": normalize_arabic_for_evaluation(transcript) if normalize_for_evaluation and detected == "ar" else None, "normalization_rules": ["Unicode NFKC", "remove Arabic diacritics and tatweel", "alef variants → ا", "ى → ي", "ة → ه (common Arabic scoring normalization)", "punctuation removed", "whitespace collapsed"] if normalize_for_evaluation and detected == "ar" else [], "real_inference": True}
            return result
        finally:
            self.runtime.unload()

    def synthesize(self, text: str, *, language: str = "en", voice: str = "default", model_id: str = "mms-tts") -> dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            raise SpeechInputError("TTS_TEXT_EMPTY", "Le texte à synthétiser est vide")
        if len(text) > self.MAX_TEXT_CHARS:
            raise SpeechInputError("TTS_TEXT_LIMIT", f"Le texte dépasse {self.MAX_TEXT_CHARS} caractères", 413)
        if language == "darija":
            raise SpeechInputError("DARIJA_TTS_UNAVAILABLE", "Aucun modèle TTS vérifié pour la darija marocaine", 422)
        if language not in SUPPORTED_LANGUAGES:
            raise SpeechInputError("TTS_LANGUAGE_UNSUPPORTED", "Langues prises en charge: ar, fr, en")
        if voice not in {"default", "speaker-0"}:
            raise SpeechInputError("TTS_VOICE_UNSUPPORTED", "La voix locale par défaut est sélectionnée")
        concrete_model_id = self.runtime.TTS_MODEL_IDS[language]
        if model_id not in {"mms-tts", "speecht5", *self.runtime.TTS_MODEL_IDS.values()}:
            raise SpeechInputError("TTS_MODEL_UNSUPPORTED", "Modèles pris en charge: mms-tts, speecht5 et ses trois routes linguistiques")
        if model_id == "speecht5" and language != "en":
            raise SpeechInputError("TTS_MODEL_LANGUAGE_MISMATCH", "SpeechT5 est limité à l'anglais")
        if model_id not in {"mms-tts", "speecht5"} and model_id != concrete_model_id:
            raise SpeechInputError("TTS_MODEL_LANGUAGE_MISMATCH", f"{model_id} ne correspond pas à la langue {language}")
        if model_id == "mms-tts":
            alias_license = self.gate.evaluate(self.registry.get(model_id))
            if not alias_license.allowed:
                raise ResourceUnavailableError(
                    f"LICENSE_BLOCKED: {alias_license.reason}",
                    details={"reason": "LICENSE_BLOCKED", "model_id": model_id},
                )
        try:
            if model_id == "speecht5":
                payload = self.runtime.synthesize_speecht5_wav(text.strip())
                concrete_model_id = "speecht5"
            else:
                payload = self.runtime.synthesize_wav(text.strip(), language=language)
            metadata = self.store.save_generated_wav(payload, display_name=f"speech-{language}.wav")
        finally:
            self.runtime.unload()
        return {"audio_id": metadata["audio_id"], "download_url": f"/api/speech/audio/{metadata['audio_id']}/download", "model_id": concrete_model_id, "requested_model_id": model_id, "language": language, "voice": voice, "format": metadata["format"], "sample_rate_hz": metadata["sample_rate_hz"], "channels": metadata["channels"], "duration_seconds": metadata["duration_seconds"], "method": "neural_tts", "real_inference": True}

    def _candidate_info(self, model_id: str, note: str, *, active_adapter: bool = False) -> dict:
        record = self.registry.get(model_id)
        decision = self.gate.evaluate(record)
        path = Path(self.settings.models.weights_dir) / model_id
        if not path.is_absolute():
            path = (self.settings.project_root / path).resolve()
        return {"model_id": model_id, "available": False, "weights_present": has_transformer_weights(path), "license": decision.to_public_dict(), "reason": note, "adapter_implemented": active_adapter}

    def model_info(self) -> dict[str, Any]:
        asr = self.runtime.asr_availability()
        try:
            tts = self.runtime.tts_availability("en")
        except Exception as exc:  # noqa: BLE001
            tts = {"model_id": self.runtime.TTS_ID, "available": False, "reason": f"MODEL_UNAVAILABLE: {exc}"}
        tts_languages = list(self.runtime.TTS_MODEL_IDS)
        tts_by_language = {
            language: self.runtime.tts_availability(language)
            for language in tts_languages
        }
        tts_alias = self.runtime.tts_alias_availability()
        speecht5 = self.runtime.speecht5_availability()
        mms_asr = self.runtime.mms_asr_availability()
        av_present = importlib.util.find_spec("av") is not None
        sf_present = importlib.util.find_spec("soundfile") is not None
        decoder = av_present or sf_present
        return {"asr": {**asr, "implementation": "faster-whisper CPU int8", "languages": ["ar", "fr", "en"], "darija_supported": False}, "mms_asr": mms_asr, "asr_candidates": {"mms-asr": mms_asr, "xls-r": {"model_id": None, "available": False, "reason": "No XLS-R record, runtime adapter or local weights"}}, "tts": {**tts, "languages": tts_languages, "voice": "VITS default", "darija_supported": False}, "tts_by_language": tts_by_language, "tts_alias": tts_alias, "speecht5": speecht5, "tts_candidates": {"mms-tts": tts_alias, "speecht5": speecht5, **{model_id: {**tts_by_language[language], "adapter_implemented": True} for language, model_id in self.runtime.TTS_MODEL_IDS.items()}}, "dependencies": {"faster_whisper": importlib.util.find_spec("faster_whisper") is not None, "transformers": importlib.util.find_spec("transformers") is not None, "torch": importlib.util.find_spec("torch") is not None, "pyav": av_present, "soundfile": sf_present, "ffmpeg": shutil.which("ffmpeg") is not None}, "upload_formats": {"wav": True, "mp3": decoder, "flac": decoder, "m4a": av_present}, "limits": {"max_upload_mb": self.settings.speech.max_audio_upload_mb, "max_duration_seconds": self.settings.speech.max_audio_duration_seconds, "max_channels": self.settings.speech.max_audio_channels}, "loaded": self.runtime.info()}
