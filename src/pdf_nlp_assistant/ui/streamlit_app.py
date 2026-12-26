#!/usr/bin/env python
r"""Streamlit-only UI (French, LIGHT MODE, 10 tabs, direct Python services).

Run with::
    .venv\Scripts\python.exe -m streamlit run src/pdf_nlp_assistant/ui/streamlit_app.py --server.port 8501

Architecture:
    STREAMLIT UI -> DIRECT PYTHON SERVICES -> EXISTING NLP/ML MODELS

No FastAPI, Uvicorn, or internal HTTP API server is required.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from pdf_nlp_assistant import __version__
from pdf_nlp_assistant.adapters.dummy import build_default_executors
from pdf_nlp_assistant.contracts.module_result import ModuleResult
from pdf_nlp_assistant.core.errors import PdfNlpError
from pdf_nlp_assistant.core.settings import AppSettings, load_settings
from pdf_nlp_assistant.core.test_assets import discover_test_pdfs
from pdf_nlp_assistant.modules.m05_language.detector import LanguageDetector
from pdf_nlp_assistant.modules.m06_classification.classifier import ClassificationService
from pdf_nlp_assistant.modules.m07_embeddings.service import (
    EmbeddingService,
)
from pdf_nlp_assistant.modules.m08_summarization.service import SummarizationService
from pdf_nlp_assistant.modules.m09_translation.service import TranslationService
from pdf_nlp_assistant.modules.m10_speech.audio_store import AudioStore
from pdf_nlp_assistant.modules.m10_speech.runtime import LocalSpeechRuntime
from pdf_nlp_assistant.modules.m10_speech.service import SpeechService
from pdf_nlp_assistant.orchestration.orchestrator import Orchestrator
from pdf_nlp_assistant.orchestration.task_graph import TaskGraph
from pdf_nlp_assistant.processing.linguistic_pipeline import (
    LinguisticPipeline,
    build_linguistic_executors,
)
from pdf_nlp_assistant.processing.pipeline import PdfPipeline, build_pdf_executors
from pdf_nlp_assistant.registry.license_gate import LicenseGate
from pdf_nlp_assistant.registry.model_registry import ModelRegistry
from pdf_nlp_assistant.runtime.dependencies import detect_native_dependencies
from pdf_nlp_assistant.runtime.model_manager import ModelManager
from pdf_nlp_assistant.runtime.resources import ResourceManager
from pdf_nlp_assistant.runtime.seq2seq import LocalSeq2SeqRuntime
from pdf_nlp_assistant.services import rnn_sentiment_service, word2vec_service
from pdf_nlp_assistant.storage.files import DocumentStore

APP_TITLE = "PDF NLP Assistant — Fondation (Streamlit-only)"

UNAVAILABLE_CAPABILITIES: dict[str, tuple[str, str]] = {
    "CONSTITUENCY_PARSING": (
        "CONSTITUENCY_UNAVAILABLE",
        "Analyse syntagmatique limitée à une démonstration anglaise non installée.",
    ),
}


# ---------------------------------------------------------------------------
# Local context & direct service wiring (no HTTP / FastAPI)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def _local_context() -> tuple[AppSettings, ModelRegistry, TaskGraph, LicenseGate, ResourceManager]:
    settings = load_settings()
    settings.ensure_directories()
    registry = ModelRegistry.from_yaml(settings.models_file())
    graph = TaskGraph.from_yaml(settings.tasks_file())
    gate = LicenseGate(settings.licenses.mode, fail_closed=settings.licenses.fail_closed)
    resources = ResourceManager(settings)
    return settings, registry, graph, gate, resources


@st.cache_resource(show_spinner=False)
def _local_services() -> dict[str, Any]:
    settings, registry, graph, gate, resources = _local_context()
    model_manager = ModelManager(registry, gate, resources)
    store = DocumentStore(settings)
    pdf_pipeline = PdfPipeline(
        settings, store, registry=registry, gate=gate, resources=resources
    )
    linguistic = LinguisticPipeline(settings, resources=resources)
    classification = ClassificationService(
        settings.project_root, max_chars=settings.linguistic.max_text_chars
    )

    # Prefer the existing persisted sparse index in cache/ if present;
    # otherwise use storage/cache/embeddings.
    legacy_cache = settings.project_root / "cache"
    embed_cache = (
        legacy_cache
        if (legacy_cache / "sparse_index.joblib").is_file()
        else settings.storage_dir("cache") / "embeddings"
    )
    embeddings = EmbeddingService(
        embed_cache,
        resources=resources,
        gate=gate,
        registry=registry,
        weights_dir=settings.resolve_path(settings.models.weights_dir),
    )

    weights_dir = settings.resolve_path(settings.models.weights_dir)
    seq2seq_runtime = LocalSeq2SeqRuntime(registry, gate, resources, weights_dir)
    language_detector = LanguageDetector(settings=settings)
    summarization = SummarizationService(
        language_detector=language_detector,
        runtime=seq2seq_runtime,
        max_chars=settings.generation.max_summarization_chars,
        chunk_sentences=settings.generation.summary_chunk_sentences,
        max_sentences=settings.generation.summary_max_sentences,
    )
    translation = TranslationService(
        language_detector=language_detector,
        runtime=seq2seq_runtime,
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
        weights_dir,
        cpu_threads=settings.speech.cpu_threads,
    )
    speech = SpeechService(
        store=audio_store,
        runtime=speech_runtime,
        settings=settings,
        registry=registry,
        gate=gate,
    )

    executors = build_default_executors(
        list(graph),
        model_manager,
        unavailable_tasks=UNAVAILABLE_CAPABILITIES,
    )
    executors.update(build_pdf_executors(pdf_pipeline))
    executors.update(
        build_linguistic_executors(linguistic, text_provider=pdf_pipeline.extracted_text)
    )

    def _ml_executor(task, context):
        text = context.get("text") or context.get("input_text")
        if not text and context.get("document_id"):
            text = pdf_pipeline.extracted_text(str(context["document_id"]))
        if not text:
            return ModuleResult.skipped(
                task_id=task.name,
                module_name=task.module,
                warnings=["TEXT_CONTEXT_MISSING"],
            )
        if task.name == "CLASSIFICATION":
            data = classification.predict(
                str(text),
                str(context.get("classification_task", "document_type")),
                str(context.get("classifier_model", "linear_svm")),
                str(context.get("language", "auto")),
            )
        elif task.name == "EMBEDDINGS":
            data = embeddings.embed([str(text)])
        else:
            data = embeddings.search(str(text), int(context.get("top_k", 5)))
        return ModuleResult.success(
            task_id=task.name,
            module_name=task.module,
            model_id=data.get("model_id"),
            data=data,
            execution_metadata={"real_inference": True},
        )

    for task_name in ("CLASSIFICATION", "EMBEDDINGS", "SEMANTIC_SEARCH"):
        if graph.has(task_name):
            executors[task_name] = _ml_executor

    def _gen_executor(task, context):
        text = context.get("text") or context.get("input_text")
        if not text and context.get("document_id"):
            text = pdf_pipeline.extracted_text(str(context["document_id"]))
        if not text:
            return ModuleResult.skipped(
                task_id=task.name,
                module_name=task.module,
                warnings=["TEXT_CONTEXT_MISSING"],
            )
        if task.name == "SUMMARIZATION":
            data = summarization.summarize(
                str(text),
                language=str(context.get("language", "auto")),
                length=str(context.get("summary_length", "medium")),
            )
        else:
            target = context.get("target_language")
            if target not in {"ar", "en", "fr"}:
                return ModuleResult.skipped(
                    task_id=task.name,
                    module_name=task.module,
                    warnings=["TARGET_LANGUAGE_REQUIRED"],
                )
            data = translation.translate(
                str(text),
                source_language=str(context.get("language", "auto")),
                target_language=str(target),
            )
        return ModuleResult.success(
            task_id=task.name,
            module_name=task.module,
            language=data.get("language", data.get("source_language")),
            model_id=data.get("model_id"),
            data=data,
            execution_metadata={"method": data.get("method")},
        )

    for task_name in ("SUMMARIZATION", "TRANSLATION"):
        if graph.has(task_name):
            executors[task_name] = _gen_executor

    def _speech_to_text_executor(task, context):
        audio_id = context.get("audio_id")
        if not audio_id:
            return ModuleResult.skipped(
                task_id=task.name,
                module_name=task.module,
                warnings=["AUDIO_CONTEXT_MISSING"],
            )
        data = speech.transcribe(
            str(audio_id),
            language=str(context.get("language", "auto")),
        )
        return ModuleResult.success(
            task_id=task.name,
            module_name=task.module,
            language=data.get("language"),
            model_id=data.get("model_id"),
            input_reference={"audio_id": str(audio_id)},
            data=data,
            execution_metadata={"real_inference": True},
        )

    if graph.has("SPEECH_TO_TEXT"):
        executors["SPEECH_TO_TEXT"] = _speech_to_text_executor

    orchestrator = Orchestrator(graph, executors)

    return {
        "model_manager": model_manager,
        "store": store,
        "pdf_pipeline": pdf_pipeline,
        "linguistic": linguistic,
        "classification": classification,
        "embeddings": embeddings,
        "seq2seq_runtime": seq2seq_runtime,
        "summarization": summarization,
        "translation": translation,
        "audio_store": audio_store,
        "speech": speech,
        "orchestrator": orchestrator,
    }


def _get_service(key: str) -> Any:
    return _local_services()[key]


# ---------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------


def _inject_light_theme() -> None:
    st.markdown(
        """
        <style>
          .stApp { background-color: #ffffff; color: #1a1a1a; }
          [data-testid="stSidebar"] { background-color: #f4f6f8; }
          [data-testid="stHeader"] { background-color: #ffffff; }
          h1, h2, h3 { color: #1f4e79; }
          .pdfnlp-banner {
              border-left: 4px solid #1f4e79;
              background: #eef4fa;
              padding: 0.75rem 1rem;
              border-radius: 4px;
              margin-bottom: 1rem;
          }
          .pdfnlp-warning {
              border-left: 4px solid #b26a00;
              background: #fff4e5;
              padding: 0.75rem 1rem;
              border-radius: 4px;
              margin-bottom: 1rem;
          }
          .stButton > button {
              background-color: #1f4e79;
              color: #ffffff;
              border-radius: 4px;
              border: none;
              padding: 0.45rem 1rem;
              font-weight: 500;
          }
          .stButton > button:hover {
              background-color: #2c5f8a;
              color: #ffffff;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _status_icon(value: bool) -> str:
    return "✅" if value else "❌"


def _models_rows(
    payload: dict[str, Any] | None,
    registry: ModelRegistry,
    gate: LicenseGate,
) -> list[dict[str, Any]]:
    if payload is not None:
        rows = []
        for model in payload.get("models", []):
            decision = model.get("license_decision", {})
            rows.append(
                {
                    "ID": model["id"],
                    "Rôle": model["role"],
                    "Tâches": ", ".join(model["tasks"]),
                    "Licence": model.get("license") or "—",
                    "Statut licence": decision.get("effective_status", model["license_status"]),
                    "Commercial": {True: "oui", False: "non", None: "?"}.get(
                        model.get("commercial_use"), "?"
                    ),
                    "Mémoire (Mo)": model.get("memory_est_mb"),
                    "Disponibilité": model.get("availability"),
                    "Autorisé": decision.get("allowed", False),
                    "Raison": decision.get("reason", ""),
                    "Avertissements": " | ".join(decision.get("warnings", [])),
                }
            )
        return rows

    rows = []
    for record in registry:
        decision = gate.evaluate(record)
        rows.append(
            {
                "ID": record.id,
                "Rôle": record.role,
                "Tâches": ", ".join(record.tasks),
                "Licence": record.license or "—",
                "Statut licence": decision.effective_status,
                "Commercial": {True: "oui", False: "non", None: "?"}.get(
                    record.commercial_use, "?"
                ),
                "Mémoire (Mo)": record.memory_est_mb,
                "Disponibilité": record.availability,
                "Autorisé": decision.allowed,
                "Raison": decision.reason,
                "Avertissements": " | ".join(decision.warnings),
            }
        )
    return rows


def _plan_rows(plan: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "Ordre": task["order"],
            "Tâche": task["name"],
            "Module": task["module"],
            "Dépendances": ", ".join(task["dependencies"]) or "—",
            "Ajoutée": "dépendance" if task["added_as_dependency"] else "demandée",
            "Active": task["enabled"],
        }
        for task in plan.get("tasks", [])
    ]


def _mermaid(edges: list[tuple[str, str]]) -> str:
    if not edges:
        return 'graph LR\n  EMPTY["Aucune arête"]'
    lines = ["graph LR"]
    for source, target in edges:
        lines.append(f'  {source}["{source}"] --> {target}["{target}"]')
    return "\n".join(lines)


def _word2vec_disclaimer() -> None:
    """Show the Arabic-only disclaimer for Word2Vec."""
    st.markdown(
        '<div class="pdfnlp-warning">'
        "⚠️ Attention : les modèles Word2Vec (CBOW / Skip-Gram) sont entraînés sur "
        "des documents arabes uniquement (1 000 articles d'actualité, vocabulaire de 19 733 mots arabes). "
        "Les mots anglais ou français ne produiront pas de résultats significatifs."
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Foundation sections (Dashboard)
# ---------------------------------------------------------------------------


def _section_dashboard(
    health: dict[str, Any] | None,
    rows: list[dict[str, Any]],
    settings: AppSettings,
    gate: LicenseGate,
    snapshot,
) -> None:
    st.subheader("Tableau de bord")
    st.markdown(
        '<div class="pdfnlp-banner"><strong>Mode Streamlit direct</strong> : '
        "PDF, analyse linguistique, classification, recherche sémantique, résumé, traduction, "
        "traitement vocal, Word2Vec et sentiment passent directement par les services Python locaux. "
        "Aucun serveur HTTP/FastAPI n'est requis. Les modèles ou poids absents restent signalés explicitement.</div>",
        unsafe_allow_html=True,
    )
    total = len(rows)
    production = sum(1 for row in rows if row["Rôle"] == "PRODUCTION")
    allowed = sum(1 for row in rows if row["Autorisé"])
    blocked = total - allowed
    verified = sum(1 for row in rows if row["Statut licence"] == "VERIFIED")
    columns = st.columns(5)
    columns[0].metric("Modèles / outils", total)
    columns[1].metric("Production", production)
    columns[2].metric("Licences vérifiées", verified)
    columns[3].metric("Autorisés (mode)", allowed)
    columns[4].metric("Bloqués (mode)", blocked)
    st.caption(
        f"Mode licence actif : **{gate.mode.value}** — "
        f"environnement : {settings.environment} — version : {settings.version}"
    )
    st.write(
        f"RAM disponible : **{snapshot.ram_available_gb} Go / {snapshot.ram_total_gb} Go** — "
        f"GPU réel : **{'détecté' if snapshot.gpu_available else 'aucun'}** — "
        f"disque libre : **{snapshot.disk_free_gb} Go**"
    )
    if not snapshot.gpu_available:
        st.info(
            "Aucun GPU NVIDIA réel n'est détecté : toutes les exécutions restent sur CPU. "
            "Aucun GPU n'est simulé."
        )


def _section_system(
    health: dict[str, Any],
    ready: dict[str, Any],
    tesseract_executable: str | None = None,
) -> None:
    st.subheader("Statut système")
    st.success(
        f"{health.get('service', 'local')} v{health.get('version', __version__)} — "
        f"mode licence {health.get('license_mode', 'ACADEMIC')} — "
        f"état : {ready.get('status', 'ready')}"
    )
    st.json({"health": health, "readiness": ready}, expanded=False)
    st.markdown("#### Dépendances natives")
    dependencies = detect_native_dependencies(tesseract_executable=tesseract_executable)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Outil": dep.name,
                    "Type": dep.kind,
                    "Présent": _status_icon(dep.available),
                    "Version / chemin": dep.version or dep.path or "—",
                    "Message": dep.message,
                }
                for dep in dependencies
            ]
        ),
        width="stretch",
        hide_index=True,
    )
    st.markdown("#### PDF de test attendus")
    assets = discover_test_pdfs()
    st.write(assets.message)
    asset_rows = [
        {
            "Catégorie": category,
            "Présent": _status_icon(bool(paths)),
            "Fichiers": ", ".join(paths) or "—",
        }
        for category, paths in assets.by_category.items()
    ]
    st.dataframe(pd.DataFrame(asset_rows), width="stretch", hide_index=True)


def _section_resources(
    resources_payload: dict[str, Any] | None,
    snapshot,
    settings: AppSettings,
) -> None:
    st.subheader("Ressources matérielles")
    limits = settings.resources
    st.caption(
        f"Limites : {limits.max_heavy_models} modèle(s) lourd(s), "
        f"{limits.max_light_models} léger(s), marge RAM {limits.ram_safety_margin_gb} Go, "
        f"seuil lourd {limits.heavy_model_threshold_mb:.0f} Mo, "
        f"déchargement inactif après {limits.idle_unload_seconds} s."
    )
    st.write(
        f"Processeur : **{snapshot.cpu_count_logical} cœurs logiques** — "
        f"utilisation instantanée : **{snapshot.cpu_percent:.1f} %**"
    )
    used_ratio = (
        1.0 - (snapshot.ram_available_mb / snapshot.ram_total_mb)
        if snapshot.ram_total_mb
        else 0.0
    )
    st.progress(min(max(used_ratio, 0.0), 1.0), text=f"RAM utilisée : {used_ratio * 100:.1f} %")
    st.write(
        f"RAM : **{snapshot.ram_available_gb} Go disponibles** sur **{snapshot.ram_total_gb} Go**."
    )
    st.write(f"Disque libre : **{snapshot.disk_free_gb} Go**.")
    if snapshot.gpu_available:
        st.write(f"GPU : **{snapshot.gpu_name}** ({snapshot.gpu_memory_mb} Mo).")
    else:
        st.warning(
            "Aucun GPU CUDA réel détecté (source : nvidia-smi absent ou en échec). "
            "Les modèles CUDA-only sont refusés."
        )
    loaded = (resources_payload or {}).get("loaded_models", [])
    st.markdown("#### Modèles chargés en mémoire")
    if loaded:
        st.dataframe(pd.DataFrame(loaded), width="stretch", hide_index=True)
    else:
        st.caption("Aucun modèle chargé (politique lazy).")


def _section_models(rows: list[dict[str, Any]], gate: LicenseGate) -> None:
    st.subheader("Modèles disponibles")
    st.caption(
        f"Mode licence : **{gate.mode.value}**. Un modèle bloqué n'est jamais chargé "
        "silencieusement. Les statuts `LICENSE_UNKNOWN` couvrent les licences non vérifiées."
    )
    roles = ["Tous"] + sorted({row["Rôle"] for row in rows})
    tasks = sorted(
        {task.strip() for row in rows for task in row["Tâches"].split(",") if task.strip()}
    )
    col_filters = st.columns(3)
    role_filter = col_filters[0].selectbox("Rôle", roles, key="models_role_filter")
    task_filter = col_filters[1].selectbox("Tâche", ["Toutes"] + tasks, key="models_task_filter")
    blocked_only = col_filters[2].checkbox(
        "Afficher uniquement les modèles bloqués", key="models_blocked_only"
    )
    filtered = rows
    if role_filter != "Tous":
        filtered = [row for row in filtered if row["Rôle"] == role_filter]
    if task_filter != "Toutes":
        filtered = [row for row in filtered if task_filter in row["Tâches"]]
    if blocked_only:
        filtered = [row for row in filtered if not row["Autorisé"]]
    st.write(f"{len(filtered)} modèle(s) affiché(s).")
    dataframe = pd.DataFrame(filtered)
    if not dataframe.empty:
        st.dataframe(
            dataframe[
                [
                    "ID",
                    "Rôle",
                    "Tâches",
                    "Licence",
                    "Statut licence",
                    "Commercial",
                    "Mémoire (Mo)",
                    "Disponibilité",
                    "Autorisé",
                    "Raison",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Aucun modèle ne correspond aux filtres.")
    blocked = [row for row in rows if not row["Autorisé"]]
    if blocked:
        with st.expander(f"Modèles bloqués en mode {gate.mode.value} ({len(blocked)})"):
            for row in blocked:
                st.write(f"**{row['ID']}** — {row['Raison']}")
                if row["Avertissements"]:
                    st.caption(row["Avertissements"])
    st.markdown("#### Licences à surveiller (non vérifiées ou non commerciales)")
    watched = [
        row
        for row in rows
        if row["Statut licence"] != "VERIFIED" or row["Commercial"] == "non"
    ]
    for row in watched[:12]:
        st.write(
            f"- **{row['ID']}** : licence `{row['Licence']}` — statut "
            f"`{row['Statut licence']}` — autorisé : **{row['Autorisé']}**"
        )


def _local_plan(graph: TaskGraph, selected: list[str]) -> tuple[dict[str, Any] | None, str | None]:
    try:
        plan = graph.plan(selected)
    except PdfNlpError as exc:
        return None, exc.message
    return plan.to_public_dict(), None


def _section_selection(graph: TaskGraph, gate: LicenseGate) -> None:
    st.subheader("Sélection des fonctionnalités")
    st.caption(
        "Les dépendances sont ajoutées automatiquement, le graphe est élagué aux seules "
        "tâches nécessaires et un cycle est refusé avant toute exécution."
    )
    options = graph.names
    default = ["PDF_EXTRACTION"] if "PDF_EXTRACTION" in options else options[:1]
    selected = st.multiselect("Tâches demandées", options, default=default, key="sel_tasks")
    if not selected:
        st.info("Sélectionnez au moins une tâche.")
        return

    local_plan, local_error = _local_plan(graph, selected)
    if local_error:
        st.error(local_error)
        return

    st.write(f"Ordre prévu : **{' → '.join(local_plan['order'])}**")
    added_deps = [t["name"] for t in local_plan["tasks"] if t["added_as_dependency"]]
    if added_deps:
        st.caption("Ajoutées par dépendance : " + ", ".join(added_deps))
    disabled = [task["name"] for task in local_plan["tasks"] if not task["enabled"]]
    if disabled:
        st.warning("Tâches désactivées (refus explicite) : " + ", ".join(disabled))

    if st.button("Calculer le plan d'exécution", type="primary", key="sel_compute_plan"):
        st.session_state["plan_payload"] = {
            "plan": local_plan,
            "selected": selected,
            "local": True,
        }

    payload = st.session_state.get("plan_payload")
    if not payload or not payload.get("plan"):
        return

    plan = payload["plan"]
    st.markdown("#### Plan d'exécution")
    st.dataframe(pd.DataFrame(_plan_rows(plan)), width="stretch", hide_index=True)
    st.code(_mermaid([tuple(edge) for edge in plan.get("edges", [])]), language="mermaid")

    st.markdown("#### Exécuter le workflow (local, via Orchestrator)")
    st.caption(
        f"Mode licence actif : **{gate.mode.value}**. "
        "L'orchestrateur exécute directement les tâches sélectionnées et leurs dépendances."
    )
    col_a, col_b = st.columns(2)
    workflow_text = col_a.text_area("Texte d'entrée (facultatif)", key="workflow_text", height=100)
    default_doc_id = (st.session_state.get("pdf_document", {}) or {}).get("id", "")
    document_id = col_b.text_input(
        "ID du document PDF", value=default_doc_id, key="workflow_document_id"
    )
    col_c, col_d = st.columns(2)
    audio_id = col_c.text_input(
        "ID audio", value=st.session_state.get("speech_audio_id", ""), key="workflow_audio_id"
    )
    language = col_d.selectbox(
        "Langue source", ["auto", "ar", "fr", "en", "darija"], key="workflow_language"
    )
    col_e, col_f = st.columns(2)
    target_language = col_e.selectbox(
        "Langue cible", ["fr", "ar", "en"], key="workflow_target_language"
    )
    summary_length = col_f.selectbox(
        "Longueur du résumé",
        ["short", "medium", "detailed"],
        index=1,
        key="workflow_summary_length",
    )
    if st.button("Exécuter les tâches sélectionnées", type="primary", key="workflow_execute"):
        context = {
            "text": workflow_text.strip() or None,
            "document_id": document_id.strip() or None,
            "audio_id": audio_id.strip() or None,
            "language": language,
            "target_language": target_language,
            "summary_length": summary_length,
        }
        try:
            orchestrator: Orchestrator = _get_service("orchestrator")
            exec_plan = orchestrator.plan(payload["selected"])
            report = orchestrator.execute(exec_plan, context=context)
            st.session_state["workflow_result"] = report.model_dump(mode="json")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Erreur d'exécution du workflow : {exc}")

    execution = st.session_state.get("workflow_result")
    if execution:
        st.write(execution.get("summary", {}))
        res_rows = [
            {
                "Tâche": item.get("task_id"),
                "Module": item.get("module_name"),
                "Statut": item.get("status"),
                "Modèle": item.get("model_id") or "—",
                "Avertissements": "; ".join(item.get("warnings", [])),
                "Erreurs": "; ".join(item.get("errors", [])),
            }
            for item in execution.get("results", [])
        ]
        st.dataframe(pd.DataFrame(res_rows), width="stretch", hide_index=True)


def _section_graph(graph: TaskGraph) -> None:
    st.subheader("Graphe d'exécution")
    st.caption(
        f"{len(graph)} tâches déclarées. L'ordre topologique est déterministe "
        "(ordre de déclaration comme tie-break)."
    )
    edges: list[tuple[str, str]] = []
    for definition in graph.all():
        for dependency in definition.dependencies:
            edges.append((dependency, definition.name))
    st.code(_mermaid(edges), language="mermaid")
    st.markdown("#### Ordre topologique complet")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Ordre": index,
                    "Tâche": definition.name,
                    "Module": definition.module,
                    "Dépendances": ", ".join(definition.dependencies) or "—",
                    "Active": definition.enabled,
                }
                for index, definition in enumerate(graph.all())
            ]
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "L’analyse syntagmatique reste refusée explicitement "
        "(`CONSTITUENCY_UNAVAILABLE`) : aucune omission silencieuse."
    )


# ---------------------------------------------------------------------------
# Tab 2: PDF Processing (direct DocumentStore + PdfPipeline)
# ---------------------------------------------------------------------------


def _section_pdf_processing(
    settings: AppSettings,
    resources: ResourceManager,
    snapshot,
) -> None:
    """PDF Processing — ingestion, native extraction, OCR status, layout."""
    st.subheader("Traitement PDF")
    store: DocumentStore = _get_service("store")
    pipeline: PdfPipeline = _get_service("pdf_pipeline")

    st.markdown("### Télécharger et extraire un PDF")
    uploaded_file = st.file_uploader("Choisir un fichier PDF", type=["pdf"], key="pdf_upload")
    if uploaded_file is not None:
        st.info(f"Fichier sélectionné : **{uploaded_file.name}** ({uploaded_file.size:,} octets)")
        if st.button("Ingérer et extraire le texte", type="primary", key="pdf_extract_btn"):
            temp_path = store.temporary_path(".pdf")
            try:
                temp_path.write_bytes(uploaded_file.getvalue())
                record, duplicate, inspection = pipeline.ingest(
                    temp_path, original_filename=uploaded_file.name
                )
                artifact = pipeline.extract(record.id)
                extracted = pipeline.extracted_text(record.id)
                st.session_state["pdf_document"] = record.to_public_dict()
                st.session_state["pdf_text"] = extracted
                st.session_state["pdf_artifact"] = artifact
                st.success(
                    f"Extraction terminée ({'doublon réutilisé' if duplicate else 'nouveau document'}) : "
                    f"**{record.page_count} page(s)**, ID `{record.id}`"
                )
                if inspection.warnings:
                    for w in inspection.warnings:
                        st.warning(w)
            except PdfNlpError as exc:
                st.error(f"{exc.code} : {exc.message}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Erreur lors du traitement PDF : {exc}")
            finally:
                temp_path.unlink(missing_ok=True)

    st.markdown("### Documents déjà enregistrés")
    try:
        docs = store.list_documents(limit=50)
    except Exception as exc:  # noqa: BLE001
        docs = []
        st.warning(f"Impossible de lire le catalogue SQLite : {exc}")

    if docs:
        doc_options = {f"{d.original_filename} ({d.page_count}p) — {d.id[:8]}": d for d in docs}
        chosen_label = st.selectbox(
            "Charger un document existant", list(doc_options.keys()), key="pdf_existing_select"
        )
        layout_engine = st.selectbox(
            "Moteur de layout",
            ["native", "pymupdf", "table-transformer"],
            format_func=lambda value: (
                {
                    "native": "Extraction native (pdfplumber)",
                    "pymupdf": "PyMuPDF (blocs et géométrie)",
                    "table-transformer": "Table Transformer (zones de tableaux)",
                }[value]
            ),
            key="pdf_layout_engine",
        )
        col_load, col_layout, col_ocr = st.columns(3)
        if col_load.button("Charger le texte extrait", key="pdf_load_existing"):
            doc = doc_options[chosen_label]
            try:
                extracted = pipeline.extracted_text(doc.id)
                st.session_state["pdf_document"] = doc.to_public_dict()
                st.session_state["pdf_text"] = extracted
                st.success(f"Document chargé : `{doc.id}` ({len(extracted):,} caractères)")
            except Exception as exc:  # noqa: BLE001
                st.warning(f"Texte extrait indisponible pour ce document : {exc}")
        if col_layout.button("Analyser la mise en page (layout)", key="pdf_layout_btn"):
            doc = doc_options[chosen_label]
            try:
                layout = pipeline.layout_pages(doc.id, engine=layout_engine)
                st.success(
                    f"Layout extrait : {len(layout.get('pages', []))} page(s)."
                )
                st.json(layout.get("summary", {}), expanded=False)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Erreur d'analyse layout : {exc}")
        ocr_language = col_ocr.selectbox(
            "Langue OCR",
            ["eng", "fra", "ara"],
            index=0,
            key="pdf_ocr_language",
        )
        ocr_engine = col_ocr.selectbox(
            "Moteur OCR",
            ["tesseract", "paddleocr"],
            index=0,
            key="pdf_ocr_engine",
        )
        if col_ocr.button("Exécuter l'OCR", key="pdf_ocr_btn"):
            doc = doc_options[chosen_label]
            try:
                artifact = pipeline.ocr_pages(
                    doc.id,
                    languages=[ocr_language],
                    pages=None,
                    engine=ocr_engine,
                )
                pages = artifact.get("pages", [])
                char_count = sum(
                    int(page.get("char_count", 0))
                    for page in pages
                )
                st.success(
                    f"OCR terminé : `{len(pages)} page(s)`, "
                    f"{char_count:,} caractères via {artifact.get('engine', 'Tesseract')}."
                )
                st.json(artifact.get("summary", {}), expanded=False)
            except Exception as exc:  # noqa: BLE001
                st.error(f"OCR indisponible : {exc}")
    else:
        st.caption("Aucun document enregistré dans storage/documents.db.")

    pdf_text = st.session_state.get("pdf_text", "")
    if pdf_text:
        st.markdown("### Aperçu du texte extrait")
        st.write(f"Longueur totale : **{len(pdf_text):,} caractères**")
        st.text_area("Texte extrait", pdf_text[:10_000], height=220, key="pdf_extracted_preview")

    st.markdown("### Statut des moteurs OCR / Layout")
    deps = pipeline.native_dependencies()
    tess = deps.get("tesseract", {})
    paddle = deps.get("paddleocr", {})
    docl = deps.get("docling", {})
    tbl = deps.get("table_transformer", {})
    layoutlm = next(
        (
            value
            for key, value in deps.items()
            if "layout" in str(key).lower() and "lm" in str(key).lower()
        ),
        {},
    )
    col1, col2, col3, col4 = st.columns(4)
    col1.info(
        f"Tesseract OCR : {_status_icon(bool(tess.get('available')))} "
        f"{'disponible' if tess.get('available') else 'indisponible'}\n\n"
        f"{tess.get('message', '')}"
    )
    col2.info(
        f"Docling : {_status_icon(bool(docl.get('available')))} "
        f"{'disponible' if docl.get('available') else 'indisponible'}\n\n"
        f"{docl.get('message', '')}"
    )
    col3.info(
        f"Table Transformer : {_status_icon(bool(tbl.get('available')))} "
        f"{'disponible' if tbl.get('available') else 'indisponible'}\n\n"
        f"{tbl.get('message', '')}"
    )
    col4.info(
        f"PaddleOCR : {_status_icon(bool(paddle.get('available')))} "
        f"{'disponible' if paddle.get('available') else 'indisponible'}\n\n"
        f"{paddle.get('message', '')}"
    )
    st.info(
        f"Layout document FUNSD : {_status_icon(bool(layoutlm.get('available')))} "
        f"{'disponible' if layoutlm.get('available') else 'indisponible'}\n\n"
        f"{layoutlm.get('message', '')}"
    )


# ---------------------------------------------------------------------------
# Tab 3: Linguistic Analysis (direct LinguisticPipeline)
# ---------------------------------------------------------------------------


def _section_linguistic(
    settings: AppSettings,
    resources: ResourceManager,
    snapshot,
) -> None:
    """Linguistic Analysis — language detection, preprocessing, NER, POS, dependency."""
    st.subheader("Analyse Linguistique")
    pipeline: LinguisticPipeline = _get_service("linguistic")
    default_text = st.session_state.get("pdf_text", "")[:2000]

    st.markdown(
        "Modules locaux : **préprocessing**, **détection de langue**, **NER** (règles / HMM / transformers locaux), "
        "**POS tagging** (Stanza / HMM / règles), **analyse des dépendances** (Stanza / heuristique), "
        "et **statut des constituants**."
    )

    tab_lang, tab_ner, tab_pos, tab_dep = st.tabs(
        ["Langue & Préprocessing", "Entités Nommées (NER)", "POS Tagging", "Dépendances & Constituants"]
    )

    with tab_lang:
        text_for_lang = st.text_area(
            "Texte à analyser",
            value=default_text,
            height=140,
            key="ling_lang_text",
        )
        if st.button("Détecter la langue et prétraiter", type="primary", key="detect_lang_btn"):
            if not text_for_lang.strip():
                st.warning("Veuillez saisir un texte.")
            else:
                try:
                    det = pipeline.detect_language(text_for_lang)
                    prep = pipeline.preprocess(text_for_lang, language=det.get("language") or "auto")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Langue détectée", det.get("language") or "inconnue")
                    c2.metric("Tokens", prep["statistics"]["token_count"])
                    c3.metric("Mots", prep["statistics"]["word_count"])
                    c4.metric("Phrases", prep["statistics"]["sentence_count"])
                    with st.expander("Détails détection de langue"):
                        st.json(det)
                    with st.expander("Détails préprocessing"):
                        st.json(prep.get("statistics", {}))
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Erreur d'analyse linguistique : {exc}")

    with tab_ner:
        ner_text = st.text_area("Texte pour analyse NER", value=default_text, height=140, key="ling_ner_text")
        col_n1, col_n2 = st.columns(2)
        ner_engine_label = col_n1.selectbox(
            "Moteur NER", ["auto", "rules", "hmm", "production"], index=0, key="ling_ner_engine"
        )
        ner_lang = col_n2.selectbox("Langue", ["auto", "ar", "fr", "en"], index=0, key="ling_ner_lang")
        if st.button("Analyser les entités", type="primary", key="analyze_ner_btn"):
            if not ner_text.strip():
                st.warning("Veuillez saisir un texte.")
            else:
                try:
                    lang_hint = None if ner_lang == "auto" else ner_lang
                    result = pipeline.ner_analyze(ner_text, language=lang_hint, engine=ner_engine_label)
                    entities = result.get("entities", [])
                    st.success(
                        f"**{len(entities)}** entité(s) trouvée(s) — moteur : `{result.get('engine')}`"
                    )
                    if result.get("warnings"):
                        for w in result["warnings"]:
                            st.warning(w)
                    if entities:
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        "Entité": ent.get("text", ""),
                                        "Label": ent.get("label", "—"),
                                        "Début": ent.get("start", "—"),
                                        "Fin": ent.get("end", "—"),
                                        "Source": ent.get("source", ent.get("engine", "—")),
                                    }
                                    for ent in entities
                                ]
                            ),
                            width="stretch",
                            hide_index=True,
                        )
                    else:
                        st.info("Aucune entité détectée.")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Erreur NER : {exc}")

    with tab_pos:
        pos_text = st.text_area("Texte pour étiquetage POS", value=default_text, height=140, key="ling_pos_text")
        col_p1, col_p2 = st.columns(2)
        pos_engine = col_p1.selectbox(
            "Moteur POS", ["auto", "stanza", "hmm", "rules"], index=0, key="ling_pos_engine"
        )
        pos_lang = col_p2.selectbox("Langue", ["auto", "ar", "fr", "en"], index=0, key="ling_pos_lang")
        if st.button("Effectuer l'étiquetage POS", type="primary", key="pos_tag_btn"):
            if not pos_text.strip():
                st.warning("Veuillez saisir un texte.")
            else:
                try:
                    lang_hint = None if pos_lang == "auto" else pos_lang
                    if lang_hint is None:
                        lang_hint = pipeline.detect_language(pos_text).get("language")
                        if lang_hint not in {"ar", "fr", "en"}:
                            lang_hint = "fr"
                    result = pipeline.pos_analyze(pos_text, language=lang_hint, engine=pos_engine)
                    tokens = result.get("tokens", [])
                    st.success(
                        f"**{len(tokens)}** jeton(s) — moteur : `{result.get('engine')}` — langue : `{result.get('language')}`"
                    )
                    if result.get("warnings"):
                        for w in result["warnings"]:
                            st.warning(w)
                    if tokens:
                        rows = [
                            {
                                "Mot": t.get("text") or t.get("word", ""),
                                "Lemme": t.get("lemma", "—"),
                                "UPOS": t.get("upos", "—"),
                                "XPOS": t.get("xpos", "—"),
                            }
                            for t in tokens[:200]
                        ]
                        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Erreur POS : {exc}")

    with tab_dep:
        dep_text = st.text_area(
            "Texte pour analyse des dépendances", value=default_text, height=140, key="ling_dep_text"
        )
        col_d1, col_d2 = st.columns(2)
        dep_engine = col_d1.selectbox(
            "Moteur dépendances", ["auto", "stanza", "academic_heuristic"], index=0, key="ling_dep_engine"
        )
        dep_lang = col_d2.selectbox("Langue", ["auto", "ar", "fr", "en"], index=0, key="ling_dep_lang")
        if st.button("Analyser les dépendances", type="primary", key="dep_analyze_btn"):
            if not dep_text.strip():
                st.warning("Veuillez saisir un texte.")
            else:
                try:
                    lang_hint = None if dep_lang == "auto" else dep_lang
                    if lang_hint is None:
                        lang_hint = pipeline.detect_language(dep_text).get("language")
                        if lang_hint not in {"ar", "fr", "en"}:
                            lang_hint = "fr"
                    result = pipeline.dependency_analyze(
                        dep_text, language=lang_hint, engine=dep_engine
                    )
                    arcs = result.get("arcs", [])
                    st.success(
                        f"**{len(arcs)}** arc(s) — moteur : `{result.get('engine')}` — "
                        f"arbre valide : `{result.get('validation', {}).get('valid')}`"
                    )
                    if result.get("warnings"):
                        for w in result["warnings"]:
                            st.warning(w)
                    if arcs:
                        st.dataframe(pd.DataFrame(arcs[:200]), width="stretch", hide_index=True)
                    else:
                        st.info("Aucune relation de dépendance détectée.")
                    const = pipeline.constituency_analyze(dep_text, language=lang_hint)
                    if not const.get("available"):
                        st.caption(
                            f"Analyse syntagmatique (constituants) indisponible : "
                            f"{const.get('reason') or ', '.join(const.get('warnings', []))}"
                        )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Erreur d'analyse des dépendances : {exc}")


# ---------------------------------------------------------------------------
# Tab 4: Classification (direct ClassificationService)
# ---------------------------------------------------------------------------


def _section_phase064_classification(
    settings: AppSettings,
    resources: ResourceManager,
    snapshot,
) -> None:
    """Classification — document_type, domain, topic (TF-IDF + LinearSVM / LR / NB)."""
    st.subheader("Classification de Documents")
    service: ClassificationService = _get_service("classification")
    st.markdown(
        "- **document_type** : type de document (multilingue)\n"
        "- **domain** : domaine métier (multilingue)\n"
        "- **topic** : sujet d'actualité (**arabe uniquement**)"
    )
    col_m, col_t, col_l = st.columns(3)
    classifier_model = col_m.selectbox(
        "Modèle",
        ["linear_svm", "logistic_regression", "naive_bayes"],
        index=0,
        key="class_model_select",
    )
    class_task = col_t.selectbox(
        "Tâche",
        ["document_type", "domain", "topic"],
        index=0,
        key="class_task_select",
    )
    class_lang = col_l.selectbox(
        "Langue",
        ["auto", "ar", "fr", "en"],
        index=0,
        key="class_lang_select",
    )
    default_text = st.session_state.get("pdf_text", "")[:2000]
    class_text = st.text_area(
        "Texte à classifier", value=default_text, height=160, key="class_text_input"
    )
    col_b1, col_b2 = st.columns(2)
    if col_b1.button("Classer", type="primary", key="classify_btn"):
        if not class_text.strip():
            st.warning("Veuillez saisir un texte.")
        else:
            try:
                result = service.predict(
                    class_text, task=class_task, model=classifier_model, language=class_lang
                )
                st.success(f"Classe prédite : **{result.get('predicted_label', '—')}**")
                c1, c2, c3 = st.columns(3)
                c1.metric("Tâche", result.get("task", class_task))
                c2.metric("Modèle", result.get("model_id", classifier_model))
                ev = result.get("evaluation") or {}
                acc = ev.get("accuracy")
                c3.metric("Accuracy (val. locale)", f"{acc:.4f}" if isinstance(acc, float) else "—")
                st.caption(f"Représentation : {result.get('representation')} — {result.get('language_support')}")
                if ev:
                    with st.expander("Métriques d'évaluation du modèle chargé"):
                        st.json(
                            {
                                k: ev[k]
                                for k in (
                                    "accuracy",
                                    "precision_macro",
                                    "recall_macro",
                                    "f1_macro",
                                    "f1_weighted",
                                    "train_rows",
                                    "test_rows",
                                )
                                if k in ev
                            }
                        )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Erreur de classification : {exc}")

    if col_b2.button("Comparer les 3 modèles", key="classify_compare_btn"):
        try:
            cmp = service.compare(class_task)
            rows = []
            for model_name, metrics in cmp.get("baselines", {}).items():
                rows.append(
                    {
                        "Modèle": model_name,
                        "Accuracy": round(float(metrics.get("accuracy", 0.0)), 4),
                        "Precision (macro)": round(float(metrics.get("precision_macro", 0.0)), 4),
                        "Recall (macro)": round(float(metrics.get("recall_macro", 0.0)), 4),
                        "F1 (macro)": round(float(metrics.get("f1_macro", 0.0)), 4),
                        "F1 (weighted)": round(float(metrics.get("f1_weighted", 0.0)), 4),
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Erreur de comparaison : {exc}")


# ---------------------------------------------------------------------------
# Tab 5: Search / Similarity (direct EmbeddingService)
# ---------------------------------------------------------------------------


def _display_search_results(results: list[dict[str, Any]], mode: str) -> None:
    if not results:
        st.info("Aucun résultat trouvé.")
        return
    for i, r in enumerate(results, 1):
        doc_id = r.get("id", "N/A")
        raw_text = r.get("text", "")
        text = raw_text[:300] + ("..." if len(raw_text) > 300 else "")
        score = float(r.get("score", r.get("similarity", 0.0)))
        with st.expander(f"Résultat #{i} — Score : {score:.4f} (mode : {mode})"):
            st.write(f"**Document ID** : `{doc_id}`")
            st.write(f"**Texte** : {text}")


def _section_embeddings(settings: AppSettings) -> None:
    """Search & semantic similarity (TF-IDF sparse, selectable dense, hybrid)."""
    st.subheader("Recherche et Similarité Sémantique")
    service: EmbeddingService = _get_service("embeddings")
    dense_options = service.dense_model_options()
    dense_labels = {
        item["model_id"]: (
            f"{item['label']} — "
            f"{'disponible' if item['available'] else item.get('reason') or 'indisponible'}"
        )
        for item in dense_options
    }
    dense_model_id = st.selectbox(
        "Modèle dense",
        options=list(dense_labels),
        format_func=lambda model_id: dense_labels[model_id],
        key="embedding_dense_model_id",
    )
    service.select_dense_model(dense_model_id)

    st.caption(
        f"Index local actuel : **{len(service.documents)} document(s)** "
        f"(fichier : `{service.artifact}`)."
    )

    with st.expander("Ajouter / ré-indexer des documents", expanded=False):
        pdf_text = st.session_state.get("pdf_text", "")
        new_doc_id = st.text_input("ID du document", value="doc_pdf", key="embed_new_doc_id")
        new_doc_text = st.text_area(
            "Texte à indexer (pré-rempli depuis le PDF si disponible)",
            value=pdf_text[:5000],
            height=120,
            key="embed_new_doc_text",
        )
        if st.button("Indexer dans la base locale (remplace l'index en cours)", key="embed_index_btn"):
            if not new_doc_id.strip() or not new_doc_text.strip():
                st.warning("Veuillez fournir un ID et un texte non vides.")
            else:
                try:
                    existing = [d for d in service.documents if d.get("id") != new_doc_id.strip()]
                    existing.append({"id": new_doc_id.strip(), "text": new_doc_text.strip()})
                    res = service.index(existing)
                    st.success(
                        f"Index mis à jour : {res['indexed_documents']} document(s), "
                        f"{res['dimensions']} dimensions TF-IDF."
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Erreur d'indexation : {exc}")

    search_mode = st.radio(
        "Mode de recherche",
        ["Recherche TF-IDF", "Recherche sémantique dense", "Recherche hybride (TF-IDF + dense)"],
        index=0,
        key="embed_search_mode",
    )
    col_q, col_k = st.columns([4, 1])
    query = col_q.text_input("Requête de recherche", key="embed_query")
    top_k = col_k.number_input("Top K", min_value=1, max_value=50, value=5, key="embed_top_k")

    if st.button("Lancer la recherche", type="primary", key="embed_search_btn"):
        if not query.strip():
            st.warning("Veuillez saisir une requête.")
        else:
            try:
                if search_mode == "Recherche TF-IDF":
                    data = service.search(query, top_k=int(top_k))
                    st.success(f"Recherche TF-IDF : {len(data.get('results', []))} résultat(s)")
                    if data.get("warning"):
                        st.warning(data["warning"])
                    _display_search_results(data.get("results", []), "tfidf")
                elif search_mode == "Recherche sémantique dense":
                    data = service.dense_search(
                        query, top_k=int(top_k), model_id=dense_model_id
                    )
                    st.success(f"Recherche dense : {len(data.get('results', []))} résultat(s)")
                    if data.get("warning"):
                        st.warning(data["warning"])
                    _display_search_results(data.get("results", []), "dense")
                else:
                    data = service.hybrid_search(
                        query,
                        top_k=int(top_k),
                        dense_weight=0.5,
                        model_id=dense_model_id,
                    )
                    st.success(f"Recherche hybride : {len(data.get('results', []))} résultat(s)")
                    _display_search_results(data.get("results", []), "hybrid")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Erreur de recherche : {exc}")

    st.markdown("---")
    st.subheader("Similarité entre deux textes")
    col_a, col_b = st.columns(2)
    left_text = col_a.text_area("Premier texte", height=100, key="embed_left2")
    right_text = col_b.text_area("Deuxième texte", height=100, key="embed_right2")
    sim_method = st.radio(
        "Méthode de similarité", ["auto", "sparse", "dense"], horizontal=True, key="embed_sim_method"
    )
    if st.button("Calculer la similarité", key="embed_sim2"):
        if not left_text.strip() or not right_text.strip():
            st.warning("Veuillez saisir les deux textes.")
        else:
            try:
                sim = service.similarity(
                    left_text,
                    right_text,
                    method=sim_method,
                    model_id=dense_model_id,
                )
                c1, c2, c3 = st.columns(3)
                c1.metric("Similarité", f"{sim.get('similarity', 0.0):.4f}")
                c2.metric("Modèle", sim.get("model_id", "N/A"))
                c3.metric("Dimensions", sim.get("dimensions", "N/A"))
                st.caption(f"Représentation : {sim.get('representation', 'N/A')}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Erreur de calcul de similarité : {exc}")


# ---------------------------------------------------------------------------
# Tabs 6 & 7: Summarization & Translation (direct services)
# ---------------------------------------------------------------------------


def _section_phase065_summary_translation(
    settings: AppSettings,
    section: str = "summary",
) -> None:
    """Summary or Translation based on the ``section`` parameter."""
    if section == "summary":
        st.subheader("Résumé de Documents")
        service: SummarizationService = _get_service("summarization")
        info = service.model_info()
        abs_info = info.get("abstractive_model", {})
        if not abs_info.get("available"):
            st.info(
                f"Résumé **extractif TF-IDF** disponible sur CPU. "
                f"Résumé abstractif indisponible : `{abs_info.get('reason') or 'poids absents'}`."
            )
        default_text = st.session_state.get("pdf_text", "")[:5000]
        text = st.text_area(
            "Texte à résumer", height=200, value=default_text, key="sum_text"
        )
        col_1, col_2, col_3 = st.columns(3)
        summary_length = col_1.selectbox(
            "Longueur du résumé", ["short", "medium", "detailed"], index=1, key="sum_length"
        )
        summary_method = col_2.selectbox(
            "Méthode", ["extractive", "abstractive"], index=0, key="sum_method"
        )
        summary_lang = col_3.selectbox(
            "Langue", ["auto", "ar", "fr", "en"], index=0, key="sum_lang"
        )
        abstractive_models = info.get("abstractive_models", {})
        summary_model_ids = list(abstractive_models)
        summary_model_labels = {
            model_id: (
                f"{model_id} — "
                f"{'disponible' if abstractive_models.get(model_id, {}).get('available') else abstractive_models.get(model_id, {}).get('reason') or 'indisponible'}"
            )
            for model_id in summary_model_ids
        }
        summary_model_id = st.selectbox(
            "Modèle abstractif",
            options=summary_model_ids,
            format_func=lambda model_id: summary_model_labels[model_id],
            key="sum_model_id",
        )
        if st.button("Générer le résumé", type="primary", key="summarize_btn"):
            if not text.strip():
                st.warning("Veuillez saisir un texte.")
            else:
                try:
                    res = service.summarize(
                        text,
                        language=summary_lang,
                        length=summary_length,
                        method=summary_method,
                        abstractive_model_id=summary_model_id,
                    )
                    st.success(
                        f"Résumé généré — méthode : `{res.get('method')}` — "
                        f"langue : `{res.get('language')}` "
                        f"({res.get('summary_sentence_count', 0)}/{res.get('source_sentence_count', 0)} phrases)"
                    )
                    st.text_area(
                        "Résumé", value=res.get("summary", ""), height=200, key="sum_output"
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Impossible de générer le résumé : {exc}")
    else:
        st.subheader("Traduction (ar ↔ fr ↔ en)")
        service_tr: TranslationService = _get_service("translation")
        tr_info = service_tr.model_info()
        primary = tr_info.get("primary_model", {})
        if not primary.get("available"):
            st.warning(
                f"Modèle neuronal local non disponible : `{primary.get('reason') or 'poids absents'}`. "
                f"Chemin attendu : `{primary.get('weights_path', '')}`."
            )
        translation_models = tr_info.get("alternatives", {})
        translation_model_ids = list(translation_models)
        translation_model_labels = {
            model_id: (
                f"{model_id} — "
                f"{'disponible' if translation_models.get(model_id, {}).get('available') else translation_models.get(model_id, {}).get('reason') or 'indisponible'}"
            )
            for model_id in translation_model_ids
        }
        translation_model_id = st.selectbox(
            "Modèle de traduction",
            options=translation_model_ids,
            format_func=lambda model_id: translation_model_labels[model_id],
            key="translation_model_id",
        )
        text = st.text_area("Texte à traduire", height=200, key="trans_text")
        col_a, col_b = st.columns(2)
        source_lang = col_a.selectbox(
            "Langue source", ["auto", "ar", "en", "fr"], index=0, key="trans_src"
        )
        target_lang = col_b.selectbox(
            "Langue cible", ["fr", "ar", "en"], index=0, key="trans_tgt"
        )
        if st.button("Traduire", type="primary", key="translate_btn"):
            if not text.strip():
                st.warning("Veuillez saisir un texte.")
            else:
                try:
                    res = service_tr.translate(
                        text,
                        source_language=source_lang,
                        target_language=target_lang,
                        model_id=translation_model_id,
                    )
                    st.success(
                        f"Traduction terminée ({res.get('source_language')} → {res.get('target_language')})"
                    )
                    st.text_area(
                        "Traduction",
                        value=res.get("translation", ""),
                        height=200,
                        key="trans_output",
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Traduction impossible : {exc}")


# ---------------------------------------------------------------------------
# Tab 8: Speech (direct SpeechService)
# ---------------------------------------------------------------------------


def _section_speech(settings: AppSettings, resources: ResourceManager) -> None:
    """Speech Processing — speech-to-text (ASR) and text-to-speech (TTS)."""
    st.subheader("Traitement Vocal (ASR / TTS)")
    service: SpeechService = _get_service("speech")
    info = service.model_info()
    asr_info = info.get("asr", {})
    tts_info = info.get("tts_alias", info.get("tts", {}))
    deps = info.get("dependencies", {})

    col1, col2 = st.columns(2)
    col1.info(
        f"ASR (Speech-to-Text) : {_status_icon(bool(asr_info.get('available')))} "
        f"{'disponible' if asr_info.get('available') else 'indisponible'}\n\n"
        f"Raison : `{asr_info.get('reason') or 'prêt'}`"
    )
    col2.info(
        f"TTS (Text-to-Speech) : {_status_icon(bool(tts_info.get('available')))} "
        f"{'disponible' if tts_info.get('available') else 'indisponible'}\n\n"
        f"Routeur `{tts_info.get('model_id', 'TTS')}` : `{tts_info.get('reason') or 'prêt'}`"
    )
    with st.expander("Dépendances audio détectées"):
        st.json(deps)

    st.markdown("### Speech-to-Text (transcription)")
    audio_file = st.file_uploader(
        "Téléverser un fichier audio",
        type=["wav", "mp3", "flac", "m4a"],
        key="speech_audio_upload",
    )
    asr_lang = st.selectbox(
        "Langue audio", ["auto", "ar", "fr", "en"], index=0, key="speech_asr_lang"
    )
    asr_model_ids = [
        str(asr_info.get("model_id") or "ASR")
    ] + [
        str(value.get("model_id"))
        for key, value in info.get("asr_candidates", {}).items()
        if isinstance(value, dict)
        and value.get("model_id")
        and str(value.get("model_id")) != str(asr_info.get("model_id"))
    ]
    asr_model = st.selectbox(
        "Moteur ASR",
        asr_model_ids,
        index=0,
        key="speech_asr_model",
    )
    if audio_file is not None:
        st.info(f"Fichier audio : **{audio_file.name}** ({audio_file.size:,} octets)")
    if st.button("Transcrire", key="speech_transcribe_btn"):
        if audio_file is None:
            st.warning("Veuillez téléverser un fichier audio.")
        else:
            try:
                meta = service.upload(audio_file, audio_file.name)
                st.session_state["speech_audio_id"] = meta["audio_id"]
                res = service.transcribe(meta["audio_id"], language=asr_lang, model_id=asr_model)
                st.success(f"Transcription terminée (langue : {res.get('language')})")
                st.text_area("Transcription", value=res.get("transcript", ""), height=140)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Transcription indisponible : {exc}")

    st.markdown("### Text-to-Speech (synthèse vocale)")
    tts_text = st.text_area("Texte à synthétiser", height=100, key="tts_text")
    col_tl, col_tv = st.columns(2)
    tts_lang = col_tl.selectbox("Langue TTS", ["en", "fr", "ar"], index=0, key="tts_lang")
    tts_voice = col_tv.selectbox("Voix", ["default"], index=0, key="tts_voice")
    tts_candidates = info.get("tts_candidates", {})
    alias_model_id = str(info.get("tts_alias", {}).get("model_id") or "")
    tts_model_ids = (
        [alias_model_id]
        if alias_model_id
        else []
    ) + [
        str(model_id)
        for model_id in tts_candidates
        if str(model_id) != alias_model_id
    ]
    tts_model = st.selectbox(
        "Moteur TTS",
        tts_model_ids or [tts_info.get("model_id", "TTS")],
        index=0,
        key="tts_model",
    )
    if st.button("Synthétiser", key="speech_synthesize_btn"):
        if not tts_text.strip():
            st.warning("Veuillez saisir un texte.")
        else:
            try:
                res = service.synthesize(
                    tts_text,
                    language=tts_lang,
                    voice=tts_voice,
                    model_id=tts_model,
                )
                st.success(f"Audio généré : `{res.get('audio_id')}` avec `{res.get('model_id')}`")
                audio_path = service.store.path(res["audio_id"])
                st.audio(audio_path.read_bytes(), format="audio/wav")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Synthèse vocale indisponible : {exc}")


# ---------------------------------------------------------------------------
# Tab 9: Word2Vec Arabic (direct word2vec_service)
# ---------------------------------------------------------------------------


def _word2vec_section(settings: AppSettings) -> None:
    """Word2Vec CBOW/Skip-Gram UI section (Arabic checkpoints)."""
    st.subheader("Word2Vec — Embeddings Arabes (CBOW & Skip-Gram)")
    _word2vec_disclaimer()

    col_a, col_b = st.columns(2)
    with col_a:
        w2v_model_label = st.radio(
            "Modèle Word2Vec",
            ["CBOW", "Skip-Gram"],
            index=0,
            key="w2v_model_radio",
        )
    with col_b:
        w2v_task = st.radio(
            "Tâche",
            [
                "Vecteur mot",
                "Similarité cosinus",
                "Plus proches voisins",
                "Comparer les modèles",
            ],
            index=0,
            key="w2v_task_radio",
        )
    model_key = "cbow" if w2v_model_label == "CBOW" else "skipgram"

    if w2v_task == "Vecteur mot":
        word = st.text_input("Mot arabe", placeholder="Ex. : مصر", key="w2v_word_vec")
        if st.button("Obtenir le vecteur", type="primary", key="w2v_vector_btn"):
            if not word.strip():
                st.warning("Saisissez un mot arabe.")
            else:
                try:
                    emb = word2vec_service.get_embedding(word.strip(), model=model_key)
                    if emb is None:
                        st.warning(f"Le mot « {word} » n'est pas dans le vocabulaire ({w2v_model_label}).")
                    else:
                        arr = np.array(emb, dtype=float)
                        st.success(f"Vecteur trouvé pour « {word} » ({w2v_model_label})")
                        st.code(
                            f"dimension: {len(arr)} · ‖v‖₂: {np.linalg.norm(arr):.4f}",
                            language="text",
                        )
                        st.write(f"10 premières composantes : {[round(float(x), 5) for x in arr[:10]]}")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Erreur Word2Vec : {exc}")

    elif w2v_task == "Similarité cosinus":
        col1, col2 = st.columns(2)
        word_a = col1.text_input("Premier mot arabe", placeholder="Ex. : مصر", key="w2v_word_a")
        word_b = col2.text_input("Deuxième mot arabe", placeholder="Ex. : القاهرة", key="w2v_word_b")
        if st.button("Calculer la similarité", type="primary", key="w2v_cos_btn"):
            if not word_a.strip() or not word_b.strip():
                st.warning("Saisissez deux mots arabes.")
            else:
                try:
                    va = word2vec_service.get_embedding(word_a.strip(), model=model_key)
                    vb = word2vec_service.get_embedding(word_b.strip(), model=model_key)
                    if va is None or vb is None:
                        missing = [
                            w
                            for w, v in ((word_a.strip(), va), (word_b.strip(), vb))
                            if v is None
                        ]
                        st.warning(f"Mot(s) hors vocabulaire ({w2v_model_label}) : {', '.join(missing)}")
                    else:
                        sim = word2vec_service.cosine_similarity(va, vb)
                        st.metric(f"Similarité cosinus ({w2v_model_label})", f"{sim:.4f}")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Erreur Word2Vec : {exc}")

    elif w2v_task == "Plus proches voisins":
        col1, col2 = st.columns([3, 1])
        word = col1.text_input("Mot arabe", placeholder="Ex. : مصر", key="w2v_word_nn")
        k = col2.number_input("k", min_value=1, max_value=50, value=5, key="w2v_k_input")
        if st.button("Trouver les voisins", type="primary", key="w2v_neighbors_btn"):
            if not word.strip():
                st.warning("Saisissez un mot arabe.")
            else:
                try:
                    neighbors = word2vec_service.nearest_neighbors(
                        word.strip(), model=model_key, k=int(k)
                    )
                    if not neighbors:
                        st.warning(f"Aucun voisin trouvé : « {word} » est probablement hors vocabulaire.")
                    else:
                        st.success(f"{len(neighbors)} plus proche(s) voisin(s) de « {word} » ({w2v_model_label})")
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {"Rang": i + 1, "Mot": w, "Similarité cosinus": round(s, 4)}
                                    for i, (w, s) in enumerate(neighbors)
                                ]
                            ),
                            width="stretch",
                            hide_index=True,
                        )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Erreur Word2Vec : {exc}")

    else:
        if st.button("Comparer CBOW et Skip-Gram", type="primary", key="w2v_compare_btn"):
            try:
                cmp = word2vec_service.compare_models()
                col1, col2 = st.columns(2)
                for col, label, key in ((col1, "CBOW", "cbow"), (col2, "Skip-Gram", "skipgram")):
                    meta = cmp.get(key, {})
                    with col:
                        st.markdown(f"#### {label}")
                        st.write(f"- Vocabulaire : **{meta.get('vocab_size')}**")
                        st.write(f"- Dimension : **{meta.get('embed_dim')}**")
                        st.write(f"- Seed : `{meta.get('seed')}`")
                        st.write(f"- Clés state_dict : `{len(meta.get('state_dict_keys', []))}`")
                        st.caption(f"Dataset : {meta.get('dataset_file')} ({meta.get('text_column')})")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Erreur de comparaison Word2Vec : {exc}")


# ---------------------------------------------------------------------------
# Tab 10: Sentiment Analysis — IMDB English (direct rnn_sentiment_service)
# ---------------------------------------------------------------------------


def _section_sentiment(settings: AppSettings, pdf_text: str | None = None) -> None:
    """Sentiment Analysis UI (LSTM / GRU / SimpleRNN trained on English IMDB)."""
    st.subheader("Analyse de Sentiment — IMDB (Anglais)")
    st.markdown(
        '<div class="pdfnlp-warning">'
        "⚠️ Attention : ces modèles (LSTM, GRU, SimpleRNN) sont entraînés sur le dataset **IMDB (anglais uniquement)**. "
        "Les textes arabes ou français ne produiront pas de résultats significatifs."
        "</div>",
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    sentiment_model = col_a.radio(
        "Modèle",
        ["LSTM", "GRU", "SimpleRNN"],
        index=0,
        key="sentiment_model_radio",
        help="Précisions de référence : LSTM 85.74 %, GRU 85.12 %, SimpleRNN 71.56 %.",
    )
    sentiment_task = col_b.radio(
        "Tâche",
        ["Prédire le sentiment", "Comparer tous les modèles"],
        index=0,
        key="sentiment_task_radio",
    )

    default_text = (
        pdf_text[:3000]
        if pdf_text and not st.session_state.get("sentiment_manual_text", False)
        else ""
    )
    text = st.text_area(
        "Critique / texte en anglais à analyser",
        height=150,
        value=default_text,
        key="sentiment_text_input",
        placeholder="Ex. : This movie was excellent! I really enjoyed the acting and plot.",
    )
    col_t1, col_t2 = st.columns(2)
    if col_t1.button("Utiliser le texte PDF", key="sentiment_use_pdf_btn"):
        st.session_state["sentiment_manual_text"] = False
        st.rerun()
    if col_t2.button("Saisie manuelle", key="sentiment_manual_toggle_btn"):
        st.session_state["sentiment_manual_text"] = True
        st.rerun()

    if st.button("Analyser", type="primary", key="sentiment_analyze_btn"):
        if not text.strip():
            st.warning("Veuillez saisir un texte en anglais.")
            return
        try:
            if sentiment_task == "Prédire le sentiment":
                result = rnn_sentiment_service.predict_sentiment(
                    text, model_name=sentiment_model.lower()
                )
                sentiment = result.get("sentiment", "—")
                probability = float(result.get("probability", 0.0))
                confidence = float(result.get("confidence", 0.0))
                model_name = result.get("model_name", sentiment_model.lower())
                if sentiment == "positive":
                    st.success("✅ Sentiment prédit : **Positif**")
                else:
                    st.error("❌ Sentiment prédit : **Négatif**")
                c1, c2, c3 = st.columns(3)
                c1.metric("Probabilité (positif)", f"{probability:.4f}")
                c2.metric("Marge de confiance", f"{confidence:.4f}")
                c3.metric("Modèle", model_name.upper())
                st.progress(min(max(probability, 0.0), 1.0), text=f"Probabilité positive : {probability:.1%}")
            else:
                results = rnn_sentiment_service.predict_all_models(text)
                rows = [
                    {
                        "Modèle": name.upper(),
                        "Sentiment": r.get("sentiment"),
                        "Probabilité": round(float(r.get("probability", 0.0)), 4),
                        "Confiance": round(float(r.get("confidence", 0.0)), 4),
                    }
                    for name, r in results.items()
                ]
                pos = sum(1 for r in results.values() if r.get("sentiment") == "positive")
                neg = len(results) - pos
                vote = "Positif" if pos > neg else "Négatif"
                st.info(f"Vote majoritaire : **{vote}** ({pos} positif(s) / {neg} négatif(s))")
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        except FileNotFoundError as exc:
            st.warning(
                f"Poids du modèle Keras non présents localement : {exc}\n\n"
                "Conformément à la politique de préservation des données, aucun modèle n'est "
                "réentraîné ni simulé automatiquement."
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Erreur d'analyse de sentiment : {exc}")


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="PDF NLP Assistant",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_light_theme()

    settings, registry, graph, effective_gate, resources = _local_context()
    snapshot = resources.snapshot()

    health = {
        "status": "ok",
        "mode": "streamlit-only",
        "service": "pdf-nlp-assistant-local",
        "version": __version__,
        "environment": settings.environment,
        "license_mode": effective_gate.mode.value,
    }
    ready = {
        "status": "ready",
        "checks": [
            {
                "name": "configuration",
                "ok": True,
                "required": True,
                "detail": f"{settings.app_name} {settings.version}",
            },
            {
                "name": "model_registry",
                "ok": len(registry) > 0,
                "required": True,
                "detail": f"{len(registry)} entrées",
            },
            {
                "name": "task_graph",
                "ok": len(graph) > 0,
                "required": True,
                "detail": f"{len(graph)} tâches",
            },
        ],
    }
    models_rows = _models_rows(None, registry, effective_gate)

    st.title(APP_TITLE)
    st.caption("Architecture : Streamlit UI → Services Python directs → Modèles NLP/ML locaux")

    (
        tab_dashboard,
        tab_pdf,
        tab_linguistic,
        tab_classification,
        tab_search,
        tab_summary,
        tab_translation,
        tab_speech,
        tab_word2vec,
        tab_sentiment,
    ) = st.tabs(
        [
            "Accueil / Dashboard",
            "Traitement PDF",
            "Analyse Linguistique",
            "Classification",
            "Recherche et Similarité",
            "Résumé de Documents",
            "Traduction",
            "Traitement Vocal",
            "Word2Vec — Arabic",
            "Analyse de Sentiment — IMDB",
        ]
    )

    with tab_dashboard:
        _section_dashboard(health, models_rows, settings, effective_gate, snapshot)
        with st.expander("Statut système et modules", expanded=False):
            _section_system(health, ready, settings.pdf.tesseract_executable)
        with st.expander("Ressources matérielles", expanded=False):
            _section_resources(resources.state(), snapshot, settings)
        with st.expander("Modèles et licences", expanded=False):
            _section_models(models_rows, effective_gate)
        with st.expander("Sélection et exécution des fonctionnalités", expanded=False):
            _section_selection(graph, effective_gate)
        with st.expander("Graphe d'exécution", expanded=False):
            _section_graph(graph)

    with tab_pdf:
        _section_pdf_processing(settings, resources, snapshot)

    with tab_linguistic:
        _section_linguistic(settings, resources, snapshot)

    with tab_classification:
        _section_phase064_classification(settings, resources, snapshot)

    with tab_search:
        _section_embeddings(settings)

    with tab_summary:
        _section_phase065_summary_translation(settings, section="summary")

    with tab_translation:
        _section_phase065_summary_translation(settings, section="translation")

    with tab_speech:
        _section_speech(settings, resources)

    with tab_word2vec:
        _word2vec_section(settings)

    with tab_sentiment:
        _section_sentiment(settings, pdf_text=st.session_state.get("pdf_text"))


if __name__ == "__main__":
    main()
