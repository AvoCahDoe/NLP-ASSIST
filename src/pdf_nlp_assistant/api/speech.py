"""Speech audio ingestion, ASR and TTS endpoints."""
from typing import Any, Literal

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.contracts.module_result import ModuleResult
from pdf_nlp_assistant.core.errors import ResourceUnavailableError
from pdf_nlp_assistant.modules.m10_speech.audio_store import SpeechInputError

router = APIRouter(prefix="/api/speech", tags=["speech"])
Language = Literal["auto", "ar", "fr", "en", "darija"]


class TranscribeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    audio_id: str = Field(min_length=1, max_length=64)
    language: Language = "auto"
    beam_size: int = Field(default=5, ge=1, le=10)
    vad_filter: bool = True
    normalize_for_evaluation: bool = False
    model_id: Literal["whisper-small", "mms-asr"] = "whisper-small"


class SynthesizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    language: Literal["ar", "fr", "en"] = "en"
    voice: str = "default"
    model_id: Literal["mms-tts", "speecht5", "mms-tts-ara", "mms-tts-fra", "mms-tts-eng"] = "mms-tts"


def _input_error(exc: SpeechInputError) -> HTTPException:
    return HTTPException(exc.status_code, detail={"code": exc.code, "message": str(exc)})


def _unavailable(task: str, exc: ResourceUnavailableError, *, reference: dict[str, Any] | None = None, data: dict[str, Any] | None = None) -> JSONResponse:
    details = exc.details or {}
    code = str(details.get("reason", "MODEL_UNAVAILABLE"))
    if code.startswith("LICENSE"):
        code = "LICENSE_BLOCKED"
        status = 403
    elif code.startswith("RESOURCE"):
        code = "RESOURCE_BLOCKED"
        status = 503
    else:
        code, status = "MODEL_UNAVAILABLE", 503
    envelope = ModuleResult.failure(task_id=task, module_name="M10", model_id=details.get("model_id"), input_reference=reference or {}, data=data or {}, errors=[f"{code}: {exc.message}"], execution_metadata={"real_inference": False}).model_dump(mode="json")
    return JSONResponse(status_code=status, content=envelope)


@router.get("/models", summary="Disponibilité réelle des modèles vocaux")
def models(request: Request) -> dict[str, Any]:
    return request.app.state.pdfnlp.speech.model_info()


@router.post("/audio", status_code=201, summary="Valider et conserver un fichier audio")
def upload_audio(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
    try:
        metadata = request.app.state.pdfnlp.speech.upload(file.file, file.filename)
    except SpeechInputError as exc:
        raise _input_error(exc) from exc
    finally:
        file.file.close()
    return ModuleResult.success(task_id="AUDIO_INGESTION", module_name="M10", input_reference={"audio_id": metadata["audio_id"]}, data=metadata, execution_metadata={"validated": True, "transcribed": False}).model_dump(mode="json")


@router.post("/transcribe", summary="Transcrire un audio local avec Whisper si disponible")
def transcribe(payload: TranscribeRequest, request: Request):
    service = request.app.state.pdfnlp.speech
    metadata = service.store.metadata(payload.audio_id)
    try:
        result = service.transcribe(payload.audio_id, language=payload.language, beam_size=payload.beam_size, vad_filter=payload.vad_filter, normalize_for_evaluation=payload.normalize_for_evaluation, model_id=payload.model_id)
    except SpeechInputError as exc:
        raise _input_error(exc) from exc
    except ResourceUnavailableError as exc:
        return _unavailable("SPEECH_TO_TEXT", exc, reference={"audio_id": payload.audio_id}, data={"audio_id": payload.audio_id, "audio_metadata": metadata})
    return ModuleResult.success(task_id="SPEECH_TO_TEXT", module_name="M10", language=result.get("language"), model_id=result.get("model_id"), input_reference={"audio_id": payload.audio_id}, data=result, execution_metadata={"real_inference": True, "engine": "faster-whisper", "compute_type": "int8"}).model_dump(mode="json")


@router.post("/synthesize", summary="Générer un audio TTS local si le modèle est disponible")
def synthesize(payload: SynthesizeRequest, request: Request):
    try:
        result = request.app.state.pdfnlp.speech.synthesize(payload.text, language=payload.language, voice=payload.voice, model_id=payload.model_id)
    except SpeechInputError as exc:
        raise _input_error(exc) from exc
    except ResourceUnavailableError as exc:
        return _unavailable("TEXT_TO_SPEECH", exc, data={"language": payload.language, "requested_model_id": payload.model_id})
    return ModuleResult.success(task_id="TEXT_TO_SPEECH", module_name="M10", language=payload.language, model_id=result.get("model_id"), input_reference={}, data=result, execution_metadata={"real_inference": True, "engine": "neural_tts_router"}).model_dump(mode="json")


@router.get("/audio/{audio_id}/download", summary="Télécharger le fichier audio conservé")
def download_audio(audio_id: str, request: Request) -> FileResponse:
    service = request.app.state.pdfnlp.speech
    try:
        metadata = service.store.metadata(audio_id)
        path = service.store.path(audio_id)
    except SpeechInputError as exc:
        raise _input_error(exc) from exc
    return FileResponse(path, media_type=metadata["mime_type"], filename=metadata["original_filename"])
