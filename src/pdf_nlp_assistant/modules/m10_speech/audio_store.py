"""Safe audio upload persistence and format metadata validation."""
from __future__ import annotations

import importlib.util
import json
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from pdf_nlp_assistant.core.settings import AppSettings


class SpeechInputError(ValueError):
    def __init__(self, code: str, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.code, self.status_code = code, status_code


class AudioStore:
    MIME = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac", "m4a": "audio/mp4"}
    MAGIC = {"wav": lambda b: len(b) >= 12 and b[:4] == b"RIFF" and b[8:12] == b"WAVE", "flac": lambda b: b.startswith(b"fLaC"), "mp3": lambda b: b.startswith(b"ID3") or (len(b) > 1 and b[0] == 0xFF and (b[1] & 0xE0) == 0xE0), "m4a": lambda b: len(b) >= 12 and b[4:8] == b"ftyp"}

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.audio_dir = settings.storage_dir("uploads") / "audio"
        self.metadata_dir = settings.storage_dir("processed") / "audio"
        self.temp_dir = settings.storage_dir("temp")
        self.max_bytes = settings.speech.max_audio_upload_mb * 1024 * 1024

    @staticmethod
    def _safe_id(audio_id: str) -> str:
        try:
            parsed = uuid.UUID(str(audio_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise SpeechInputError("AUDIO_NOT_FOUND", "Identifiant audio invalide", 404) from exc
        return str(parsed)

    @staticmethod
    def _display_name(filename: str | None) -> str:
        raw = str(filename or "audio.wav").replace("\\", "/").split("/")[-1]
        clean = "".join(ch for ch in raw if ch >= " " and ch not in '<>:"|?*').strip(" .")
        return clean[:180] or "audio.wav"

    def _metadata(self, path: Path, extension: str, size: int, display_name: str) -> dict:
        config = self.settings.speech
        with path.open("rb") as handle:
            header = handle.read(64)
        if extension not in config.allowed_formats or extension not in self.MAGIC:
            raise SpeechInputError("AUDIO_FORMAT_UNSUPPORTED", f"Format non pris en charge: .{extension or 'unknown'}", 415)
        if not self.MAGIC[extension](header):
            raise SpeechInputError("AUDIO_INVALID", f"La signature du fichier ne correspond pas au format .{extension}")
        if extension == "wav":
            try:
                with wave.open(str(path), "rb") as audio:
                    channels, rate, frames = audio.getnchannels(), audio.getframerate(), audio.getnframes()
                    sample_width, compression = audio.getsampwidth(), audio.getcomptype()
                    if frames <= 0:
                        raise SpeechInputError("AUDIO_EMPTY", "WAV contains no audio frames")
                    pcm = audio.readframes(frames)
                    if len(pcm) != frames * channels * sample_width:
                        raise SpeechInputError("AUDIO_INVALID", "WAV PCM data is truncated")
                    if compression != "NONE" or sample_width not in {1, 2, 3, 4}:
                        raise SpeechInputError("AUDIO_FORMAT_UNSUPPORTED", "WAV doit être PCM non compressé", 415)
                    duration = frames / rate if rate else 0
            except SpeechInputError:
                raise
            except Exception as exc:
                raise SpeechInputError("AUDIO_INVALID", f"WAV corrompu ou illisible: {exc}") from exc
        else:
            channels = rate = sample_width = None
            duration = None
            if importlib.util.find_spec("av") is not None:
                try:
                    import av
                    with av.open(str(path)) as container:
                        streams = [stream for stream in container.streams if stream.type == "audio"]
                        if not streams:
                            raise SpeechInputError("AUDIO_INVALID", "Aucune piste audio décodable")
                        stream = streams[0]
                        rate = stream.codec_context.sample_rate
                        channels = stream.codec_context.channels
                        duration = float(stream.duration * stream.time_base) if stream.duration and stream.time_base else (float(container.duration / av.time_base) if container.duration else None)
                        first = next(container.decode(stream), None)
                        if first is None:
                            raise SpeechInputError("AUDIO_INVALID", "Piste audio vide")
                        sample_width = None
                except SpeechInputError:
                    raise
                except Exception as exc:
                    raise SpeechInputError("AUDIO_INVALID", f"Audio corrompu ou non décodable: {exc}") from exc
            elif importlib.util.find_spec("soundfile") is not None:
                try:
                    import soundfile as sf
                    info = sf.info(str(path))
                    channels, rate, duration = info.channels, info.samplerate, info.duration
                    sample_width = None
                except Exception as exc:
                    raise SpeechInputError("AUDIO_FORMAT_UNSUPPORTED", f"Décodeur absent pour .{extension}; installez FFmpeg/PyAV ou un backend audio compatible: {exc}", 415) from exc
            else:
                raise SpeechInputError("AUDIO_DECODER_UNAVAILABLE", f".{extension} nécessite FFmpeg/PyAV ou soundfile; aucun décodeur compatible n'est installé", 415)
        if not rate or not config.min_sample_rate_hz <= rate <= config.max_sample_rate_hz:
            raise SpeechInputError("AUDIO_SAMPLE_RATE_UNSUPPORTED", f"Fréquence d'échantillonnage invalide ou hors limites: {rate}")
        if not channels or channels > config.max_audio_channels:
            raise SpeechInputError("AUDIO_CHANNELS_UNSUPPORTED", f"Nombre de canaux invalide ou hors limites: {channels}")
        if duration is None or duration <= 0:
            raise SpeechInputError("AUDIO_DURATION_UNAVAILABLE", "La durée audio n'a pas pu être validée")
        if duration > config.max_audio_duration_seconds:
            raise SpeechInputError("AUDIO_DURATION_LIMIT", f"Durée supérieure à la limite de {config.max_audio_duration_seconds} secondes", 413)
        return {"original_filename": display_name, "format": extension, "mime_type": self.MIME[extension], "size_bytes": size, "duration_seconds": round(float(duration), 3), "sample_rate_hz": int(rate), "channels": int(channels), "sample_width_bytes": sample_width, "normalized": False, "created_at": datetime.now(timezone.utc).isoformat()}

    def _persist(self, source: Path, *, extension: str, display_name: str, size: int) -> dict:
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        info = self._metadata(source, extension, size, display_name)
        audio_id = str(uuid.uuid4())
        info["audio_id"] = audio_id
        destination = self.audio_dir / f"{audio_id}.{extension}"
        meta_path = self.metadata_dir / f"{audio_id}.json"
        source.replace(destination)
        stage = meta_path.with_suffix(".json.part")
        try:
            stage.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
            stage.replace(meta_path)
        except Exception:
            destination.unlink(missing_ok=True)
            stage.unlink(missing_ok=True)
            raise
        return info

    def save_upload(self, stream: BinaryIO, filename: str | None) -> dict:
        display = self._display_name(filename)
        extension = Path(display).suffix.lower().lstrip(".")
        if extension not in self.settings.speech.allowed_formats:
            raise SpeechInputError("AUDIO_FORMAT_UNSUPPORTED", f"Extensions autorisées: {', '.join(self.settings.speech.allowed_formats)}", 415)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.temp_dir / f"speech-{uuid.uuid4().hex}.part"
        size = 0
        try:
            with temporary.open("wb") as handle:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > self.max_bytes:
                        raise SpeechInputError("AUDIO_SIZE_LIMIT", f"Upload audio maximum: {self.settings.speech.max_audio_upload_mb} Mo", 413)
                    handle.write(chunk)
            if size == 0:
                raise SpeechInputError("AUDIO_EMPTY", "Le fichier audio est vide")
            return self._persist(temporary, extension=extension, display_name=display, size=size)
        finally:
            temporary.unlink(missing_ok=True)

    def save_generated_wav(self, payload: bytes, *, display_name: str = "generated.wav") -> dict:
        if not payload or len(payload) > self.max_bytes:
            raise SpeechInputError("AUDIO_OUTPUT_INVALID", "Audio généré vide ou trop volumineux")
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.temp_dir / f"speech-out-{uuid.uuid4().hex}.wav"
        try:
            temporary.write_bytes(payload)
            return self._persist(temporary, extension="wav", display_name=display_name, size=len(payload))
        finally:
            temporary.unlink(missing_ok=True)

    def metadata(self, audio_id: str) -> dict:
        safe_id = self._safe_id(audio_id)
        path = self.metadata_dir / f"{safe_id}.json"
        if not path.is_file():
            raise SpeechInputError("AUDIO_NOT_FOUND", "Fichier audio introuvable", 404)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SpeechInputError("AUDIO_METADATA_INVALID", "Métadonnées audio corrompues") from exc
        ext = data.get("format")
        if ext not in self.MIME:
            raise SpeechInputError("AUDIO_METADATA_INVALID", "Format audio enregistré invalide")
        audio_path = self.audio_dir / f"{safe_id}.{ext}"
        if audio_path.resolve().parent != self.audio_dir.resolve() or not audio_path.is_file():
            raise SpeechInputError("AUDIO_NOT_FOUND", "Fichier audio introuvable", 404)
        return data

    def path(self, audio_id: str) -> Path:
        info = self.metadata(audio_id)
        return self.audio_dir / f"{info['audio_id']}.{info['format']}"
