# SYSTEM_ARCHITECTURE
## PDF NLP Assistant — architecture globale du système

**Date :** 12/12/2026 — **Phase :** 06 (conception uniquement)
**Entrées :** `ANALYSIS/MASTER/` (10 livrables) + `ANALYSIS/MODEL_SELECTION/` (11 livrables) + inspection du dépôt.
**Règle :** aucun code applicatif, aucun entraînement, aucun poids téléchargé, aucun dataset modifié.

---

## 1. État du dépôt constaté (avant conception)

Inspection du répertoire `C:\Users\USER\Desktop\PDF_NLP_ASSISTANT` :

| Élément | Constat |
|---|---|
| Code applicatif existant | **Aucun** (pas de `src/`, `app/`, `package.json`, `pyproject.toml`, `requirements.txt`) |
| Dossiers présents | `ANALYSIS/` (rapports), `DATASETS/` (27,620 Go), 3 scripts jetables à la racine |
| Framework imposé | Aucun |
| Conséquence | L'architecture est **conçue de zéro** ; aucune réécriture, aucune contrainte d'héritage. Le choix de stack est donc ouvert et doit être justifié (voir `TECHNOLOGY_STACK_DECISIONS.md`). |

Remarque : `analysis/` et `ANALYSIS/` désignent le **même** dossier physique (système de fichiers Windows insensible à la casse). Il n'y a pas de duplication de rapports.

---

## 2. Principes d'architecture (et ce qu'ils interdisent)

| # | Principe | Conséquence concrète |
|---|---|---|
| P1 | **Traitement local par défaut** | Aucun PDF utilisateur n'est envoyé à un service externe sans consentement explicite (`settings.allow_external_processing = false` par défaut). |
| P2 | **Sélection des tâches** | L'utilisateur choisit les modules ; l'orchestrateur ne calcule que le nécessaire + les prérequis manquants. |
| P3 | **Contrat unique entre modules** | Tout module expose `analyze(request) -> ModuleResult` et renvoie le même schéma JSON versionné. |
| P4 | **Modèle remplaçable** | Aucun nom de modèle n'est codé en dur dans la logique métier : tout passe par le registre (`models.yaml`) et un adaptateur. |
| P5 | **Un seul gros modèle en mémoire** | Verrou global d'inférence lourde + déchargement explicite (contrainte 15,81 Go RAM, 0 GPU). |
| P6 | **Traçabilité** | Chaque résultat stocke `model.id`, `model.version`, `licence`, `params_hash`, `run_id`, horodatage. |
| P7 | **Académique ≠ Production** | Deux implémentations par module au minimum, activables par configuration ; le mode académique **conserve toutes les techniques** du cours. |
| P8 | **Ne jamais inventer une métrique** | Une métrique sans vérité terrain est renvoyée `null` avec `metric_status = "not_measurable"` (ex. CER OCR sans annotations). |
| P9 | **Dégradation contrôlée** | Modèle absent / OOM / langue non supportée ⇒ le module renvoie un avertissement typé, jamais un résultat fabriqué. |
| P10 | **Fichier original immuable** | L'original uploadé n'est jamais modifié ; toutes les transformations produisent des artefacts dérivés. |

---

## 3. Vue globale en couches

```
┌──────────────────────────────────────────────────────────────────────┐
│ L0  PRÉSENTATION           Streamlit (UI)  ·  OpenAPI/Swagger (dev)  │
├──────────────────────────────────────────────────────────────────────┤
│ L1  API / CONTRATS         FastAPI · Pydantic v2 · SSE progress      │
├──────────────────────────────────────────────────────────────────────┤
│ L2  ORCHESTRATION          Task Orchestrator · Job Queue · Cache     │
├──────────────────────────────────────────────────────────────────────┤
│ L3  SERVICES IA            M01 … M11 (adaptateurs par tâche)         │
├──────────────────────────────────────────────────────────────────────┤
│ L4  RUNTIME MODÈLES        Model Registry · Lazy Loader · Device     │
├──────────────────────────────────────────────────────────────────────┤
│ L5  DONNÉES                SQLite · Filesystem · ChromaDB            │
├──────────────────────────────────────────────────────────────────────┤
│ L6  OBSERVABILITÉ          Logs structurés · Métriques · Audit trail │
└──────────────────────────────────────────────────────────────────────┘
```

Chaque couche ne parle qu'à la couche immédiatement inférieure. Remplacer Streamlit par React ne touche que L0 ; remplacer ChromaDB par FAISS ne touche que L5 ; remplacer un modèle ne touche que L3/L4.

---

## 4. Diagramme 1 — Architecture globale du système

```mermaid
flowchart TD
    U["Utilisateur"] --> UI["UI Streamlit<br/>18 sections"]
    UI -->|"HTTP/JSON + multipart"| API["FastAPI<br/>validation Pydantic"]

    API --> SEC["Garde-fous<br/>taille, MIME, magic bytes,<br/>PDF actif, quota"]
    SEC --> ORCH["Task Orchestrator<br/>graphe de dependances"]

    ORCH --> Q["File de jobs<br/>1 job lourd a la fois"]
    Q --> M01["M01 Ingestion"]
    Q --> M02["M02 Extraction / OCR"]
    Q --> M03["M03 Layout"]
    Q --> M04["M04 Preprocessing"]
    Q --> M05["M05 Linguistique<br/>POS / NER / Parsing"]
    Q --> M06["M06 Classification"]
    Q --> M07["M07 Embeddings / Search"]
    Q --> M08["M08 Summarization"]
    Q --> M09["M09 Translation"]
    Q --> M10["M10 Speech<br/>ASR / TTS"]
    Q --> M11["M11 Export PDF"]

    M02 --> REG
    M03 --> REG
    M05 --> REG
    M06 --> REG
    M07 --> REG
    M08 --> REG
    M09 --> REG
    M10 --> REG
    REG["Model Registry<br/>lazy load / unload<br/>device policy / licences"]

    M01 --> FS["Filesystem<br/>originaux + artefacts"]
    ORCH --> DB["SQLite<br/>documents, jobs, resultats"]
    M07 --> VDB["ChromaDB<br/>vecteurs + metadonnees"]
    M11 --> FS
    ORCH --> LOG["Logs + audit trail"]
```

---

## 5. Diagramme 2 — Pipeline de traitement PDF

```mermaid
flowchart LR
    A["Upload PDF"] --> B{"Validation<br/>MIME + magic bytes<br/>taille + pages"}
    B -->|"refus"| E1["Erreur typee<br/>PDF_TOO_LARGE / PDF_CORRUPT"]
    B -->|"accepte"| C["Hash SHA-256<br/>doc_id"]
    C --> D["Analyse par page<br/>pypdf : pages, chiffrement"]
    D --> F{"Page chiffree ?"}
    F -->|"oui"| E2["Page marquee ENCRYPTED<br/>contenu non extrait"]
    F -->|"non"| G{"Couche texte<br/>suffisante ?"}
    G -->|"oui"| H["pdfplumber<br/>mots + bbox + tables"]
    G -->|"non - page scannee"| I["Rendu image<br/>puis OCR Tesseract"]
    I --> J["Texte + bbox OCR<br/>+ confiance"]
    H --> K["Blocs structures<br/>texte, tables, images"]
    J --> K
    K --> L["M03 Layout<br/>titres, paragraphes,<br/>tables, figures"]
    L --> M["Ordre de lecture<br/>+ normalisation"]
    M --> N["M04 Preprocessing<br/>texte original conserve"]
    N --> O["Detection de langue<br/>script + modele"]
    O --> P["Orchestrateur de taches"]
```

---

## 6. Correspondance des 18 fonctionnalités demandées → modules

Aucune fonctionnalité ne doit être perdue. Vérification explicite :

| # | Fonctionnalité demandée | Module | Type de sortie |
|---:|---|---|---|
| 1 | PDF Upload | M01 | `document` + métadonnées |
| 2 | PDF Text Extraction | M02 | texte + coordonnées par page |
| 3 | OCR | M02 | texte OCR + confiance par mot |
| 4 | Document Layout Analysis | M03 | blocs typés + ordre de lecture |
| 5 | Text Preprocessing | M04 | texte normalisé + trace des transformations |
| 6 | Language Detection | M04 (sous-étape) | `{lang, script, confidence}` |
| 7 | Named Entity Recognition | M05 | spans + labels |
| 8 | POS Tagging | M05 | tokens + UPOS/XPOS/FEATS |
| 9 | Dependency Parsing | M05 | arcs `head/deprel` |
| 10 | Constituency Parsing | M05 (démo) | arbre syntagmatique ou `not_available` |
| 11 | Document Classification | M06 | classe + score + top-k |
| 12 | Text Embeddings | M07 | vecteurs + chunks |
| 13 | Semantic Search | M07 | passages classés + pages |
| 14 | Text Summarization | M08 | résumé extractif/abstractif |
| 15 | Machine Translation | M09 | texte traduit + alignement pages |
| 16 | Speech-to-Text | M10.A | transcription + segments |
| 17 | Text-to-Speech | M10.B | audio (démo, licence restreinte) |
| 18 | PDF Export | M11 | PDF/DOCX/MD/JSON |

---

## 7. Cycle de vie d'une requête (exemple : « résume ce PDF en arabe »)

1. `POST /documents` (multipart) → validation → `doc_id`, `202` si l'extraction est asynchrone.
2. L'UI appelle `POST /documents/{id}/jobs` avec `tasks=["summarize"]`, `options={lang:"ar"}`.
3. L'orchestrateur résout les prérequis : `extract` → `preprocess` → `language` → `summarize`.
4. Chaque étape écrit un artefact et un enregistrement `job_step` ; l'UI suit via SSE.
5. `summarize` sélectionne le modèle du registre selon `language=ar` → `mT5-base` (mode académique/démo) ; si les poids sont absents → `MODEL_NOT_AVAILABLE`, pas de sortie inventée.
6. Résultat stocké avec `run_id`, `model.version`, `params_hash` ; mis en cache pour réutilisation.
7. `GET /documents/{id}/export?format=pdf` génère le rapport.

**Règle de cache :** la clé est `(doc_hash, task, params_hash, model_id, model_version)`. Un second appel identique ne recalcule rien.

---

## 8. Graphe de dépendances des tâches

```mermaid
flowchart TD
    ING["M01 ingestion"] --> EXT["M02 extraction"]
    EXT --> LAY["M03 layout"]
    EXT --> PRE["M04 preprocess"]
    PRE --> LANG["M04 language"]
    PRE --> NER["M05 NER"]
    PRE --> POS["M05 POS"]
    POS --> DEP["M05 dependency"]
    DEP --> CON["M05 constituency<br/>demo"]
    PRE --> CLS["M06 classification"]
    PRE --> EMB["M07 embeddings"]
    EMB --> SRCH["M07 search"]
    PRE --> SUM["M08 summarization"]
    PRE --> MT["M09 translation"]
    ASR["M10.A ASR"] --> PRE
    PRE --> TTS["M10.B TTS"]
    NER --> EXP["M11 export"]
    POS --> EXP
    DEP --> EXP
    CLS --> EXP
    SUM --> EXP
    MT --> EXP
    SRCH --> EXP
    TTS --> EXP
```

L'orchestrateur ne lance **que** les nœuds demandés et leurs ancêtres. Exemple : demander `search` déclenche `extract → preprocess → embeddings → search`, jamais `summarize` ni `translation`.

---

## 9. Exigences non fonctionnelles (mesurables, non mesurées)

| Exigence | Cible de conception | Statut |
|---|---|---|
| Taille maximale d'un PDF | 50 Mo et 500 pages (configurable) | Choix de conception |
| Temps de réponse API (hors inférence) | < 200 ms | **Non mesuré** |
| Progression | Événement SSE par étape | Conception |
| Reprise après crash | Job `running` orphelin remis en `queued` au démarrage | Conception |
| Idempotence | `Idempotency-Key` + hash de requête | Conception |
| Traçabilité | 100 % des résultats liés à un `model.version` | Conception |
| Suppression | `DELETE /documents/{id}` efface fichiers + lignes + vecteurs | Conception |
| Rétention par défaut | 24 h (configurable), purge au démarrage | Conception |
| Concurrence | 1 job lourd, 4 jobs légers | Contrainte RAM |
| Fonctionnement hors-ligne | Oui, sauf téléchargement initial des poids | Conception |

---

## 10. Ce que le système ne fera pas (périmètre assumé)

| Non-fonctionnalité | Raison mesurée |
|---|---|
| Entraîner un OCR sur nos données | Aucune paire image→texte annotée sur disque (`MASTER_ISSUES_AND_GAPS.md` §9.1) |
| Entraîner un modèle de layout | DocLayNet local sans catégories de layout (81 471 JSON = cellules texte) |
| Entraîner un TTS | Aucun corpus TTS ; ASR ≠ TTS |
| Entraîner un constituency parser | Aucun treebank syntagmatique |
| Résumer en français de façon supervisée | Aucun dataset français de summarization |
| Classifier en anglais natif de façon supervisée | Aucune colonne `eng_*` dans le dataset Multilingual |
| Promettre la Darija en ASR | Support Whisper/MMS **Non vérifié** ; seul DVOICE existe |
| QA documentaire (RAG avec réponses extractives) | Aucun dataset QA sur PDF — **hors périmètre de cette phase** |

---

## 11. Risques d'architecture et parades

| Risque | Probabilité | Impact | Parade |
|---|---|---|---|
| OOM sur PDF de plusieurs centaines de pages (GovDocs1 max observé : 2 075 pages) | Élevée | Élevé | Traitement page par page, jamais de document complet en mémoire, plafond de pages |
| Modèle lourd + UI + SQLite > RAM | Moyenne | Élevé | Verrou d'inférence, déchargement, refus explicite si RAM libre < seuil |
| OCR arabe de qualité insuffisante | Moyenne | Moyen | Mesure CER impossible sans ground truth → revue humaine ; PaddleOCR en second recours |
| RTL cassé à l'export PDF | Moyenne | Moyen | Rendu HTML `dir="rtl"` + Pango (WeasyPrint) ; test visuel obligatoire |
| Licence non commerciale utilisée par erreur | Moyenne | Élevé | `LICENSE_MODE` bloque NLLB/MMS/XTTS/LayoutLMv3 hors mode académique |
| Dépendance native Windows (GTK, Tesseract, ffmpeg) | Élevée | Moyen | Détection au démarrage + message d'installation, pas de crash silencieux |
| Fuite de données personnelles via logs | Faible | Élevé | Logs sans contenu, hash seul, purge TTL |

---

## 12. Livrables liés

`MODULE_ARCHITECTURE.md` (détail des 11 modules) · `TECHNOLOGY_STACK_DECISIONS.md` (comparaisons) · `MODEL_INTEGRATION_DESIGN.md` (registre, chargement) · `DATA_FLOW_DESIGN.md` · `API_DESIGN.md` · `DATABASE_AND_STORAGE_DESIGN.md` · `UI_UX_STRUCTURE.md` · `RESOURCE_AND_DEPLOYMENT_ARCHITECTURE.md` · `ACADEMIC_EXPERIMENTS_MAPPING.md` · `IMPLEMENTATION_ROADMAP.md` · `ARCHITECTURE_VALIDATION_REPORT.md`.
