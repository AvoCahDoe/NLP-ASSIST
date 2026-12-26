"""FastAPI application factory for the foundation API."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant import __version__
from pdf_nlp_assistant.adapters.dummy import build_default_executors
from pdf_nlp_assistant.api.documents import router as documents_router
from pdf_nlp_assistant.api.classification import router as classification_router
from pdf_nlp_assistant.api.embeddings import router as embeddings_router
from pdf_nlp_assistant.api.summarization import router as summarization_router
from pdf_nlp_assistant.api.translation import router as translation_router
from pdf_nlp_assistant.api.speech import router as speech_router
from pdf_nlp_assistant.api.linguistic import router
from pdf_nlp_assistant.api.word2vec import router as word2vec_router
from pdf_nlp_assistant.api.sentiment import router as sentiment_router

from pdf_nlp_assistant.contracts.module_result import ModuleStatus
from pdf_nlp_assistant.contracts.module_result import ModuleResult
from pdf_nlp_assistant.core.errors import PdfNlpError
from pdf_nlp_assistant.core.logging_config import configure_logging, get_logger
from pdf_nlp_assistant.core.settings import AppSettings, load_settings
from pdf_nlp_assistant.core.test_assets import discover_test_pdfs
from pdf_nlp_assistant.orchestration.orchestrator import Orchestrator
from pdf_nlp_assistant.orchestration.task_graph import ExecutionPlan, TaskGraph
from pdf_nlp_assistant.processing.linguistic_pipeline import (
    LinguisticPipeline,
    build_linguistic_executors,
)
from pdf_nlp_assistant.processing.pipeline import PdfPipeline, build_pdf_executors
from pdf_nlp_assistant.modules.m06_classification import ClassificationService
from pdf_nlp_assistant.modules.m07_embeddings import EmbeddingService
from pdf_nlp_assistant.modules.m08_summarization import SummarizationService
from pdf_nlp_assistant.modules.m09_translation import TranslationService
from pdf_nlp_assistant.runtime.seq2seq import LocalSeq2SeqRuntime
from pdf_nlp_assistant.modules.m05_language.detector import LanguageDetector
from pdf_nlp_assistant.modules.m10_speech import SpeechService
from pdf_nlp_assistant.modules.m10_speech.audio_store import AudioStore
from pdf_nlp_assistant.modules.m10_speech.runtime import LocalSpeechRuntime
from pdf_nlp_assistant.registry.license_gate import LicenseGate, LicenseMode
from pdf_nlp_assistant.registry.model_registry import ModelRegistry
from pdf_nlp_assistant.runtime.dependencies import detect_native_dependencies, native_summary
from pdf_nlp_assistant.runtime.model_manager import ModelManager
from pdf_nlp_assistant.runtime.resources import ResourceManager
from pdf_nlp_assistant.storage.files import DocumentStore

logger = get_logger("api")

UNAVAILABLE_CAPABILITIES: dict[str, tuple[str, str]] = {
    "CONSTITUENCY_PARSING": (
        "CONSTITUENCY_UNAVAILABLE",
        "Analyse syntagmatique limitee a une demonstration anglaise non installee.",
    ),
}


class AppState:
    def __init__(
        self,
        settings: AppSettings,
        registry: ModelRegistry,
        graph: TaskGraph,
        gate: LicenseGate,
        resources: ResourceManager,
        model_manager: ModelManager,
        orchestrator: Orchestrator,
        store: DocumentStore,
        pipeline: PdfPipeline,
        linguistic: LinguisticPipeline,
        classification: ClassificationService,
        embeddings: EmbeddingService,
        summarization: SummarizationService,
        translation: TranslationService,
        seq2seq_runtime: LocalSeq2SeqRuntime,
        speech: SpeechService,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.graph = graph
        self.gate = gate
        self.resources = resources
        self.model_manager = model_manager
        self.orchestrator = orchestrator
        self.store = store
        self.pipeline = pipeline
        self.linguistic = linguistic
        self.classification = classification
        self.embeddings = embeddings
        self.summarization = summarization
        self.translation = translation
        self.seq2seq_runtime = seq2seq_runtime
        self.speech = speech
        self.started_at = time.monotonic()
        self.started_at_iso = datetime.now(timezone.utc).isoformat()

    @property
    def license_mode(self) -> LicenseMode:
        return self.gate.mode


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tasks: list[str] = Field(min_length=1)
    context: dict[str, Any] = Field(default_factory=dict)


class ExecuteRequest(PlanRequest):
    pass


def _source_aware_plan(graph: TaskGraph, requested: list[str], context: dict[str, Any]) -> ExecutionPlan:
    plan = graph.plan(requested)
    has_document = bool(context.get("document_id"))
    has_text = any(
        isinstance(context.get(key), str) and context[key].strip()
        for key in ("text", "input_text", "linguistic_text")
    )
    audio_workflow = bool(context.get("audio_id")) and "SPEECH_TO_TEXT" in plan.requested
    if has_document or not (has_text or audio_workflow) or "TEXT_PREPROCESSING" not in plan.order:
        return plan

    pdf_ancestors = {"PDF_UPLOAD", "PDF_VALIDATION", "PDF_METADATA", "PDF_PAGE_ANALYSIS", "PDF_EXTRACTION"}
    removed = {
        task.name
        for task in plan.tasks
        if task.name in pdf_ancestors and task.added_as_dependency
    }
    if not removed:
        return plan
    tasks = [
        task.model_copy(update={"dependencies": [name for name in task.dependencies if name not in removed]})
        for task in plan.tasks
        if task.name not in removed
    ]
    order = [name for name in plan.order if name not in removed]
    if audio_workflow and "SPEECH_TO_TEXT" in order and "TEXT_PREPROCESSING" in order:
        order.remove("SPEECH_TO_TEXT")
        order.insert(order.index("TEXT_PREPROCESSING"), "SPEECH_TO_TEXT")
        order_index = {name: index for index, name in enumerate(order)}
        tasks = [task.model_copy(update={"order": order_index[task.name]}) for task in tasks]
        tasks.sort(key=lambda task: task.order)
    return plan.model_copy(
        update={
            "tasks": tasks,
            "order": order,
            "edges": [(source, target) for source, target in plan.edges if source not in removed and target not in removed],
            "warnings": [*plan.warnings, "DIRECT_TEXT_SOURCE: PDF extraction ancestors omitted for this input."],
        }
    )


def build_state(
    settings: AppSettings | None = None,
    *,
    registry: ModelRegistry | None = None,
    graph: TaskGraph | None = None,
    resources: ResourceManager | None = None,
) -> AppState:
    settings = settings or load_settings()
    configure_logging(settings)
    settings.ensure_directories()
    registry = registry or ModelRegistry.from_yaml(settings.models_file())
    graph = graph or TaskGraph.from_yaml(settings.tasks_file())
    gate = LicenseGate(
        settings.licenses.mode, fail_closed=settings.licenses.fail_closed
    )
    resources = resources or ResourceManager(settings)
    model_manager = ModelManager(registry, gate, resources)
    store = DocumentStore(settings)
    pipeline = PdfPipeline(
        settings,
        store,
        registry=registry,
        gate=gate,
        resources=resources,
    )
    linguistic = LinguisticPipeline(settings, resources=resources)
    classification = ClassificationService(settings.project_root, settings.linguistic.max_text_chars)
    dense_record = next(
        (record for record in registry.by_task("EMBEDDINGS") if record.architecture == "MiniLM"),
        None,
    )
    dense_model_path = (
        settings.resolve_path(settings.models.weights_dir) / "embeddings" / dense_record.id
        if dense_record is not None
        else None
    )
    embeddings = EmbeddingService(
        settings.storage_dir("cache") / "embeddings",
        resources=resources,
        gate=gate,
        registry=registry,
        weights_dir=settings.resolve_path(settings.models.weights_dir),
    )
    generation_runtime = LocalSeq2SeqRuntime(
        registry, gate, resources, settings.resolve_path(settings.models.weights_dir)
    )
    language_detector = LanguageDetector(settings=settings)
    summarization = SummarizationService(
        language_detector=language_detector,
        runtime=generation_runtime,
        max_chars=settings.generation.max_summarization_chars,
        chunk_sentences=settings.generation.summary_chunk_sentences,
        max_sentences=settings.generation.summary_max_sentences,
    )
    translation = TranslationService(
        language_detector=language_detector,
        runtime=generation_runtime,
        max_chars=settings.generation.max_translation_chars,
        chunk_chars=settings.generation.translation_chunk_chars,
        batch_size=settings.generation.translation_batch_size,
        max_chunks=settings.generation.translation_max_chunks,
    )
    audio_store = AudioStore(settings)
    speech_runtime = LocalSpeechRuntime(
        registry,
        gate,
        resources,
        settings.resolve_path(settings.models.weights_dir),
        cpu_threads=settings.speech.cpu_threads,
    )
    speech = SpeechService(store=audio_store, runtime=speech_runtime, settings=settings, registry=registry, gate=gate)
    executors = build_default_executors(
        list(graph),
        model_manager,
        unavailable_tasks=UNAVAILABLE_CAPABILITIES,
    )
    # Real M01/M02/M03 executors override the foundation placeholders.
    executors.update(build_pdf_executors(pipeline))
    # Real Phase 06.3 linguistic executors override the remaining placeholders.
    executors.update(
        build_linguistic_executors(linguistic, text_provider=pipeline.extracted_text)
    )
    def phase064_executor(task, context):
        text = context.get("text") or context.get("input_text")
        if not text and context.get("document_id"):
            text = pipeline.extracted_text(str(context["document_id"]))
        if not text:
            return ModuleResult.skipped(task_id=task.name, module_name=task.module, warnings=["TEXT_CONTEXT_MISSING"])
        if task.name == "CLASSIFICATION":
            data = classification.predict(str(text), str(context.get("classification_task", "document_type")), "linear_svm", str(context.get("language", "auto")))
        elif task.name == "EMBEDDINGS":
            data = embeddings.embed([str(text)])
        else:
            data = embeddings.search(str(text), int(context.get("top_k", 5)))
        return ModuleResult.success(task_id=task.name, module_name=task.module, model_id=data.get("model_id"), data=data, execution_metadata={"real_inference": True})
    for task_name in ("CLASSIFICATION", "EMBEDDINGS", "SEMANTIC_SEARCH"):
        if graph.has(task_name): executors[task_name] = phase064_executor
    def phase065_executor(task, context):
        text = context.get("text") or context.get("input_text")
        if not text:
            preprocessing = context.get("results", {}).get("TEXT_PREPROCESSING")
            if preprocessing is not None:
                data = getattr(preprocessing, "data", {})
                text = data.get("original") if isinstance(data, dict) else None
        if not text and context.get("document_id"):
            text = pipeline.extracted_text(str(context["document_id"]))
        if not text:
            return ModuleResult.skipped(task_id=task.name, module_name=task.module, warnings=["TEXT_CONTEXT_MISSING"])
        if task.name == "SUMMARIZATION":
            data = summarization.summarize(str(text), language=str(context.get("language", "auto")), length=str(context.get("summary_length", "medium")))
        else:
            target_language = context.get("target_language")
            if target_language not in {"ar", "en", "fr"}:
                return ModuleResult.skipped(task_id=task.name, module_name=task.module, warnings=["TARGET_LANGUAGE_REQUIRED"])
            data = translation.translate(str(text), source_language=str(context.get("source_language", "auto")), target_language=str(target_language))
        return ModuleResult.success(task_id=task.name, module_name=task.module, language=data.get("language", data.get("source_language")), model_id=data.get("model_id"), data=data, execution_metadata={"real_inference": data.get("method") != "extractive_tfidf_sentence_ranking", "method": data.get("method")})
    for task_name in ("SUMMARIZATION", "TRANSLATION"):
        if graph.has(task_name): executors[task_name] = phase065_executor
    def speech_to_text_executor(task, context):
        prefetched = context.get("_speech_transcription")
        if isinstance(prefetched, dict):
            return ModuleResult.success(
                task_id=task.name,
                module_name=task.module,
                language=prefetched.get("language"),
                model_id=prefetched.get("model_id"),
                input_reference={"audio_id": str(context.get("audio_id"))},
                data=prefetched,
                execution_metadata={"real_inference": True, "engine": "faster-whisper-int8"},
            )
        preflight_error = context.get("_speech_transcription_error")
        if preflight_error:
            return ModuleResult.failure(
                task_id=task.name,
                module_name=task.module,
                input_reference={"audio_id": str(context.get("audio_id"))},
                errors=[str(preflight_error)],
                execution_metadata={"real_inference": False},
            )
        audio_id = context.get("audio_id")
        if not audio_id:
            return ModuleResult.skipped(task_id=task.name, module_name=task.module, warnings=["AUDIO_CONTEXT_MISSING"])
        result = speech.transcribe(str(audio_id), language=str(context.get("language", "auto")), beam_size=int(context.get("beam_size", 5)), vad_filter=bool(context.get("vad_filter", True)))
        return ModuleResult.success(task_id=task.name, module_name=task.module, language=result.get("language"), model_id=result.get("model_id"), input_reference={"audio_id": str(audio_id)}, data=result, execution_metadata={"real_inference": True, "engine": "faster-whisper-int8"})
    def text_to_speech_executor(task, context):
        text = context.get("text") or context.get("input_text")
        if not text:
            return ModuleResult.skipped(task_id=task.name, module_name=task.module, warnings=["TEXT_CONTEXT_MISSING"])
        alias_model_id = str(context.get("model_id") or speech.runtime.tts_alias_availability()["model_id"])
        result = speech.synthesize(str(text), language=str(context.get("language", "en")), voice=str(context.get("voice", "default")), model_id=alias_model_id)
        return ModuleResult.success(task_id=task.name, module_name=task.module, language=str(context.get("language", "en")), model_id=result.get("model_id"), data=result, execution_metadata={"real_inference": True, "engine": "tts-router"})
    if graph.has("SPEECH_TO_TEXT"): executors["SPEECH_TO_TEXT"] = speech_to_text_executor
    if graph.has("TEXT_TO_SPEECH"): executors["TEXT_TO_SPEECH"] = text_to_speech_executor
    orchestrator = Orchestrator(graph, executors)
    return AppState(
        settings,
        registry,
        graph,
        gate,
        resources,
        model_manager,
        orchestrator,
        store,
        pipeline,
        linguistic,
        classification,
        embeddings,
        summarization,
        translation,
        generation_runtime,
        speech,
    )


def _state(request: Request) -> AppState:
    return request.app.state.pdfnlp


def _license_payload(state: AppState, record) -> dict[str, Any]:
    decision = state.gate.evaluate(record)
    payload = record.to_public_dict()
    payload["license_decision"] = decision.to_public_dict()
    payload["licensed_for_mode"] = decision.allowed
    payload["loadable_now"] = record.availability in {"available", "installed"}
    return payload


def _feasibility(state: AppState, task_name: str) -> dict[str, Any]:
    models = state.registry.by_task(task_name)
    decisions = [(record, state.gate.evaluate(record)) for record in models]
    allowed = [record for record, decision in decisions if decision.allowed]
    blocked = [record for record, decision in decisions if not decision.allowed]
    production_allowed = [record for record in allowed if record.role == "PRODUCTION"]
    selected = (production_allowed or allowed or [None])[0]

    payload: dict[str, Any] = {
        "task": task_name,
        "models": [
            {
                "model_id": record.id,
                "role": record.role,
                "allowed": decision.allowed,
                "reason": decision.reason,
                "effective_license_status": decision.effective_status,
            }
            for record, decision in decisions
        ],
        "blocked_models": [record.id for record in blocked],
        "selected_model": selected.id if selected else None,
        "available": bool(allowed),
        "reason": None,
        "warnings": [
            warning for _, decision in decisions for warning in decision.warnings
        ],
    }

    definition = state.graph.get(task_name)
    if not definition.enabled:
        payload["available"] = False
        payload["reason"] = "TASK_DISABLED"
        return payload
    if not models:
        payload["available"] = False
        payload["reason"] = "NO_MODEL_REGISTERED"
        return payload
    if not allowed:
        payload["available"] = False
        payload["reason"] = decisions[0][1].reason if decisions else "LICENSE_BLOCKED"
        return payload
    if selected is not None:
        resource = state.resources.evaluate_load(
            model_id=selected.id,
            memory_est_mb=selected.memory_est_mb,
            heavy=state.model_manager.is_heavy(selected),
            device=selected.device,
        )
        payload["resource"] = resource.to_public_dict()
        if not resource.allowed:
            payload["available"] = False
            payload["reason"] = resource.reason
    if task_name == "TEXT_TO_SPEECH":
        speech_status = state.speech.runtime.tts_alias_availability()
        tts_engines = state.speech.runtime.tts_engines_availability()
        extra_status = tts_engines["extra"]
        payload["available"] = tts_engines["available"]
        payload["reason"] = (
            speech_status["reason"]
            if not speech_status["available"] and not extra_status["available"]
            else None
        )
        payload["speech_model"] = speech_status
        payload["tts_engines"] = tts_engines
    if task_name == "SPEECH_TO_TEXT":
        speech_status = state.speech.runtime.asr_availability()
        payload["available"] = speech_status["available"]
        payload["reason"] = speech_status["reason"]
        payload["speech_model"] = speech_status
    return payload


def _ready_checks(state: AppState) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    checks.append(
        {
            "name": "configuration",
            "ok": True,
            "required": True,
            "detail": f"{settings_label(state)} (mode {state.license_mode.value})",
        }
    )
    checks.append(
        {
            "name": "model_registry",
            "ok": len(state.registry) > 0,
            "required": True,
            "detail": f"{len(state.registry)} entrees",
        }
    )
    checks.append(
        {
            "name": "task_graph",
            "ok": len(state.graph) > 0,
            "required": True,
            "detail": f"{len(state.graph)} taches, {len(state.graph.names)} ordonnees",
        }
    )

    storage_dir = state.settings.storage_dir("root")
    probe = storage_dir / f".ready-probe-{uuid.uuid4().hex}"
    try:
        storage_dir.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        storage_ok, storage_detail = True, str(storage_dir)
    except OSError as exc:  # pragma: no cover - permission defence
        storage_ok, storage_detail = False, f"{storage_dir}: {exc}"
    checks.append(
        {
            "name": "storage",
            "ok": storage_ok,
            "required": True,
            "detail": storage_detail,
        }
    )

    native = detect_native_dependencies(
        tesseract_executable=state.settings.pdf.tesseract_executable
    )
    summary = native_summary(native)
    checks.append(
        {
            "name": "native_dependencies",
            "ok": True,  # never blocking for the foundation
            "required": False,
            "detail": "disponibles: "
            + (", ".join(summary["available"]) or "aucun")
            + " | manquants: "
            + (", ".join(summary["missing"]) or "aucun"),
            "dependencies": summary["dependencies"],
        }
    )
    assets = discover_test_pdfs(state.settings.project_root)
    checks.append(
        {
            "name": "test_pdfs",
            "ok": True,
            "required": False,
            "detail": assets.message,
            "missing_categories": assets.missing_categories,
        }
    )
    native_pdf = state.pipeline.native_dependencies()
    ocr_status = native_pdf["tesseract"]
    docling_status = native_pdf["docling"]
    checks.append(
        {
            "name": "pdf_processing",
            "ok": True,
            "required": False,
            "detail": (
                f"extraction native=pdfplumber; OCR="
                f"{'disponible' if ocr_status.get('available') else 'indisponible'}; "
                f"Docling={'disponible' if docling_status.get('available') else 'indisponible'}"
            ),
            "tesseract": ocr_status,
            "docling": docling_status,
            "table_transformer": native_pdf["table_transformer"],
        }
    )
    ner_caps = state.linguistic.ner.production_status()
    checks.append(
        {
            "name": "linguistic_analysis",
            "ok": True,
            "required": False,
            "detail": (
                "preprocessing=disponible; langue=heuristique; "
                f"NER production={'disponible' if ner_caps['available'] else 'indisponible'} "
                "(repli regles/HMM); POS=HMM local; dependances=heuristique; "
                "constituants=indisponible"
            ),
            "ner_production": ner_caps,
        }
    )
    return checks


def settings_label(state: AppState) -> str:
    return f"{state.settings.app_name} {state.settings.version}"


def create_app(
    settings: AppSettings | None = None,
    *,
    registry: ModelRegistry | None = None,
    graph: TaskGraph | None = None,
    resources: ResourceManager | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    state = build_state(settings, registry=registry, graph=graph, resources=resources)

    application = FastAPI(
        title="PDF NLP Assistant - Integrated NLP Services API",
        version=__version__,
        description=(
            "API int\u00e9gr\u00e9e pour le traitement PDF, l'analyse linguistique, la classification, "
            "la recherche, le r\u00e9sum\u00e9, la traduction et la parole. Les mod\u00e8les ou d\u00e9pendances "
            "indisponibles localement sont rapport\u00e9s explicitement."
        ),
    )
    application.state.pdfnlp = state
    application.include_router(documents_router)
    application.include_router(router)
    application.include_router(classification_router)
    application.include_router(embeddings_router)
    from pdf_nlp_assistant.api.linguistic import router as linguistic
    application.include_router(summarization_router)
    application.include_router(translation_router)
    application.include_router(speech_router)
    application.include_router(word2vec_router)
    application.include_router(sentiment_router)
    application.include_router(linguistic)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    @application.exception_handler(PdfNlpError)
    async def _pdfnlp_error_handler(_: Request, exc: PdfNlpError) -> JSONResponse:
        return JSONResponse(status_code=exc.http_status, content=exc.to_dict())

    @application.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Requete invalide",
                    "details": {"errors": exc.errors()},
                }
            },
        )

    @application.get("/health", tags=["system"])
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "pdf-nlp-assistant-foundation",
            "version": __version__,
            "app_version": state.settings.version,
            "environment": state.settings.environment,
            "license_mode": state.license_mode.value,
            "started_at": state.started_at_iso,
            "uptime_seconds": round(time.monotonic() - state.started_at, 3),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    @application.get("/ready", tags=["system"])
    def ready() -> JSONResponse:
        checks = _ready_checks(state)
        required_ok = all(check["ok"] for check in checks if check["required"])
        body = {
            "status": "ready" if required_ok else "not_ready",
            "checks": checks,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        return JSONResponse(status_code=200 if required_ok else 503, content=body)

    @application.get("/models", tags=["models"])
    def models(
        role: Literal["PRODUCTION", "ACADEMIC"] | None = Query(default=None),
        task: str | None = Query(default=None),
        allowed_only: bool = Query(default=False),
    ) -> dict[str, Any]:
        records = state.registry.all(role=role)
        if task:
            records = [record for record in records if task in record.tasks]
        payloads = [_license_payload(state, record) for record in records]
        if allowed_only:
            payloads = [item for item in payloads if item["licensed_for_mode"]]
        blocked = [item["id"] for item in payloads if not item["licensed_for_mode"]]
        counts = state.registry.counts()
        return {
            "schema_version": "1.0",
            "license_mode": state.license_mode.value,
            "counts": {
                **counts,
                "returned": len(payloads),
                "blocked_in_mode": len(blocked),
                "loadable_now": sum(1 for item in payloads if item["loadable_now"]),
            },
            "blocked_models": blocked,
            "models": sorted(payloads, key=lambda item: (item["role"], item["id"])),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    @application.get("/resources", tags=["system"])
    def resources_state() -> dict[str, Any]:
        return state.resources.state()

    @application.get("/tasks", tags=["tasks"])
    def tasks() -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "order": state.graph.names,
            "tasks": [
                {
                    "name": definition.name,
                    "module": definition.module,
                    "description": definition.description,
                    "dependencies": definition.dependencies,
                    "outputs": definition.outputs,
                    "enabled": definition.enabled,
                }
                for definition in state.graph.all()
            ],
        }

    @application.post("/tasks/plan", tags=["tasks"])
    def plan_tasks(payload: PlanRequest) -> dict[str, Any]:
        plan = _source_aware_plan(state.graph, payload.tasks, payload.context)
        feasibility = {name: _feasibility(state, name) for name in plan.order}
        warnings = list(plan.warnings)
        for item in feasibility.values():
            warnings.extend(item.get("warnings", []))
        return {
            "schema_version": "1.0",
            "license_mode": state.license_mode.value,
            "plan": plan.to_public_dict(),
            "feasibility": feasibility,
            "warnings": sorted(set(warnings)),
            "resource_snapshot": state.resources.snapshot().model_dump(mode="json"),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    @application.post("/tasks/execute", tags=["tasks"])
    def execute_tasks(payload: ExecuteRequest) -> dict[str, Any]:
        context = dict(payload.context)
        plan = _source_aware_plan(state.graph, payload.tasks, context)
        if "SPEECH_TO_TEXT" in plan.requested and context.get("audio_id"):
            try:
                transcription = state.speech.transcribe(
                    str(context["audio_id"]),
                    language=str(context.get("language", "auto")),
                    beam_size=int(context.get("beam_size", 5)),
                    vad_filter=bool(context.get("vad_filter", True)),
                )
                context["_speech_transcription"] = transcription
                context["text"] = transcription.get("transcript", "")
            except Exception as exc:  # isolated into the requested speech task result below
                context["_speech_transcription_error"] = (
                    f"SPEECH_TO_TEXT_FAILED: {type(exc).__name__}: {exc}"
                )
        report = state.orchestrator.execute(plan, context=context)
        return {
            "schema_version": "1.0",
            "requested_tasks": plan.requested,
            "plan": plan.to_public_dict(),
            "report": report.model_dump(mode="json"),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    @application.get("/", tags=["system"])
    def root() -> dict[str, Any]:
        return {
            "service": "PDF NLP Assistant - Integrated NLP Services",
            "version": __version__,
            "docs": "/docs",
            "endpoints": [
                "/health",
                "/ready",
                "/models",
                "/tasks",
                "/tasks/plan",
                "/tasks/execute",
                "/resources",
                "/documents",
                "/documents/upload",
                "/documents/{document_id}/extract",
                "/documents/{document_id}/ocr",
                "/documents/{document_id}/layout",
                "/documents/{document_id}/process",
                "/documents/{document_id}/pages/{page_number}",
                "/api/summarization/text",
                "/api/summarization/document/{document_id}",
                "/api/summarization/models",
                "/api/translation/text",
                "/api/translation/document/{document_id}",
                "/api/translation/models",
                "/api/speech/audio",
                "/api/speech/transcribe",
                "/api/speech/synthesize",
                "/api/speech/models",
                "/api/speech/audio/{audio_id}/download",
            ],
        }

    return application


app = create_app()
