# IMPLEMENTATION_ROADMAP
## PDF NLP Assistant — plan de développement progressif

**Date :** 12/12/2026 — **Phase :** 06 (planification ; aucune ligne de code écrite)
**Complexité relative :** S (petit) · M (moyen) · L (grand) · XL (très grand). **Aucune date n'est promise** : la durée dépend de la disponibilité et des blocages matériels.

---

## 0. Arborescence cible

```
pdfnlp/
├── app/
│   ├── main.py                     point d'entrée FastAPI
│   ├── config.py                   settings, LICENSE_MODE, seuils
│   ├── api/v1/
│   │   ├── documents.py            upload, get, delete, pages
│   │   ├── jobs.py                 submit, status, events SSE, cancel
│   │   ├── models.py               registre, load/unload
│   │   ├── speech.py               asr, tts
│   │   ├── export.py               export
│   │   └── system.py               health, stats, settings
│   ├── orchestrator/
│   │   ├── planner.py              graphe de dépendances, cache
│   │   ├── queue.py                pools heavy/light, sémaphores
│   │   └── workers.py              exécution des étapes
│   ├── modules/
│   │   ├── m01_ingestion/          validation, hash, stockage
│   │   ├── m02_extraction/         pypdf, pdfplumber, tesseract
│   │   ├── m03_layout/             docling, heuristiques, table transformer
│   │   ├── m04_preprocess/         normalisation, tokenisation, langue
│   │   ├── m05_linguistic/         stanza, spacy, transformers NER
│   │   ├── m06_classification/     sklearn, transformers
│   │   ├── m07_embeddings/         sentence-transformers, chroma, bm25
│   │   ├── m08_summarization/      extractif, abstractif, hiérarchique
│   │   ├── m09_translation/        seq2seq, segmentation, reconstruction
│   │   ├── m10_speech/             asr, tts, audio
│   │   └── m11_export/             html, weasyprint, reportlab
│   ├── registry/
│   │   ├── models.yaml             registre déclaratif
│   │   ├── loader.py               lazy load, LRU, device
│   │   └── licences.py             gating LICENSE_MODE
│   ├── storage/
│   │   ├── db.py                   SQLite, migrations
│   │   ├── files.py                arborescence, écriture atomique
│   │   └── vectors.py              Chroma
│   └── schemas/
│       ├── document.py             StructuredDocument
│       ├── result.py               ModuleResult
│       ├── job.py
│       └── errors.py               catalogue de codes
├── ui/
│   ├── app.py                      navigation
│   ├── pages/                      18 sections
│   └── components/                 badges, viewers, progress
├── experiments/
│   ├── pos/ ner/ classification/ embeddings/
│   ├── summarization/ translation/ asr/
│   ├── tts_demo/ constituency/
│   └── common/                     splits figés, métriques, seeds
├── tests/
│   ├── unit/ integration/ fixtures/
│   └── pdf_samples/                3 PDF de test (natifs, scannés, RTL)
├── scripts/
│   ├── fetch_models.py             téléchargement explicite
│   ├── reindex.py                  réindexation vectorielle
│   ├── purge.py                    TTL
│   └── benchmark.py                latence et RAM (runtime, pas modèle)
├── DATA/                           gitignore : app.db, documents, vectors, models
├── requirements.lock
└── README.md
```

---

## Phase 06.1 — Architecture Foundation

| | |
|---|---|
| **Objectif** | Poser les contrats avant toute fonctionnalité : schémas, erreurs, config, base, health. |
| **Modules** | noyau (aucun module métier) |
| **Fichiers** | `main.py`, `config.py`, `schemas/*.py`, `storage/db.py`, `api/v1/system.py`, `orchestrator/planner.py` (squelette), `registry/models.yaml` (vide de poids) |
| **Dépendances** | aucune |
| **Critères d'acceptation** | `/health` et `/health/ready` répondent ; migration SQLite rejouable ; `ModuleResult` validé par Pydantic ; catalogue d'erreurs exposé ; `LICENSE_MODE` bloque un modèle NC en mode commercial (test unitaire) |
| **Tests** | schémas (validation/rejet), migration idempotente, gating de licence, démarrage à froid |
| **Résultat attendu** | API vide mais **cohérente**, base créée, OpenAPI lisible |
| **Risques** | sur-ingénierie des schémas ; parade : n'ajouter un champ qu'avec un consommateur réel |
| **Complexité** | **M** |

---

## Phase 06.2 — Core PDF Processing

| | |
|---|---|
| **Objectif** | Uploader, valider, extraire, OCRiser, structurer — le socle dont tout dépend. |
| **Modules** | M01, M02, M03 |
| **Fichiers** | `modules/m01_ingestion/*`, `m02_extraction/*`, `m03_layout/*`, `api/v1/documents.py`, `storage/files.py`, `tests/fixtures/pdf_samples/*` |
| **Dépendances** | 06.1 |
| **Critères d'acceptation** | 3 PDF de test (natif, scanné, arabe RTL) produisent un `StructuredDocument` valide ; une page sur 500 reste < 300 Mo de RAM (mesuré) ; PDF chiffré → `PDF_ENCRYPTED` sans crash ; contenu actif bloqué ; bbox cohérentes avec le viewer |
| **Tests** | unités sur les heuristiques ; intégration upload→extraction ; régression sur fixture ; test de pic mémoire page par page ; test RTL (caractères arabes présents, non réordonnés) |
| **Résultat attendu** | pipeline d'ingestion fiable, artefacts JSON, page HTML de prévisualisation |
| **Risques** | **pic mémoire pdfplumber** sur pages denses ; OCR arabe de qualité inconnue ; dépendance native Tesseract absente → détection au démarrage |
| **Complexité** | **XL** (le module le plus risqué du projet) |

---

## Phase 06.3 — Linguistic Processing

| | |
|---|---|
| **Objectif** | Annoter : normalisation, langue, POS, NER, dépendances, matchers. |
| **Modules** | M04, M05 |
| **Fichiers** | `modules/m04_preprocess/*`, `m05_linguistic/*`, `registry/loader.py`, `api/v1/documents.py` (endpoints), `experiments/pos/`, `experiments/ner/` |
| **Dépendances** | 06.2 (texte + offsets de page) |
| **Critères d'acceptation** | Stanza couvre ar/fr/en sur une phrase de test ; NER renvoie des offsets alignés sur le texte **original** (surlignage correct) ; `xpos_available=false` en français ; DependencyMatcher fonctionne en fr/en et échoue **proprement** en ar ; aucune annotation sans `model.version` |
| **Tests** | alignement sous-token → token ; offset → bbox ; conversion Stanza→Doc (marquée expérimentale) ; non-régression sur 20 phrases annotées à la main |
| **Résultat attendu** | annotations JSON + surlignage fiable |
| **Risques** | désalignement d'offsets après normalisation ; poids Stanza/spaCy à télécharger ; DependencyMatcher arabe non fonctionnel |
| **Complexité** | **L** |

---

## Phase 06.4 — Intelligent Analysis

| | |
|---|---|
| **Objectif** | Classifier, indexer, rechercher. |
| **Modules** | M06, M07 |
| **Fichiers** | `modules/m06_classification/*`, `m07_embeddings/*`, `storage/vectors.py`, `scripts/reindex.py`, `experiments/classification/`, `experiments/embeddings/` |
| **Dépendances** | 06.3 (texte normalisé), 06.1 (stockage) |
| **Critères d'acceptation** | un PDF de 100 pages s'indexe sans dépasser la RAM disponible ; une requête renvoie top-k avec `page_no` correct ; changer de modèle d'embedding **refuse** la requête sans réindexation (409) ; le SVM baseline s'entraîne en < 60 s sur Arabic News |
| **Tests** | recall@k sur un jeu de 20 requêtes manuelles ; cohérence chunk↔page↔bbox ; test de dimension mismatch ; test d'index vide |
| **Résultat attendu** | recherche sémantique utilisable avec citation de page |
| **Risques** | Chroma lent sur CPU au-delà de ~50 k chunks ; dimensions incompatibles ; splits maison non figés |
| **Complexité** | **L** |

---

## Phase 06.5 — Text Generation

| | |
|---|---|
| **Objectif** | Résumer et traduire, y compris documents longs. |
| **Modules** | M08, M09 |
| **Fichiers** | `modules/m08_summarization/*`, `m09_translation/*`, `experiments/summarization/`, `experiments/translation/` |
| **Dépendances** | 06.3 (langue), 06.2 (structure de pages) |
| **Critères d'acceptation** | un document de 50 pages produit un résumé hiérarchique avec pages sources ; aucune séquence > limite modèle ; la traduction conserve l'ordre des blocs et le nombre de pages ; `LICENCE_BLOCKED` en mode commercial pour NLLB ; détection d'anomalie de longueur |
| **Tests** | chunking (pas de perte de texte), reconstruction (nb de blocs identique), longueur des sorties, cache hit |
| **Résultat attendu** | résumé et traduction avec traçabilité des pages |
| **Risques** | hallucinations abstractives ; lenteur CPU (BART/mT5/NLLB) ; fr↔en non validé ; mémoire |
| **Complexité** | **L** |

---

## Phase 06.6 — Speech

| | |
|---|---|
| **Objectif** | ASR utilisable et TTS de démonstration clairement séparés. |
| **Modules** | M10.A, M10.B |
| **Fichiers** | `modules/m10_speech/asr.py`, `tts.py`, `audio.py`, `api/v1/speech.py`, `ui/pages/speech.py`, `experiments/asr/` |
| **Dépendances** | 06.3 (pour envoyer la transcription au NLP) |
| **Critères d'acceptation** | un WAV de 10 s est transcrit avec timestamps ; un WebM est décodé (ffmpeg) ou refusé proprement ; `ENABLE_TTS=false` renvoie 423 ; le mode académique active XTTS avec bandeau de licence ; aucun mélange ASR/TTS dans l'UI |
| **Tests** | décodage formats, VAD, fusion de segments, refus de licence, audio vide |
| **Résultat attendu** | commande vocale fonctionnelle ; TTS démontrable |
| **Risques** | **lenteur CPU** (RTF > 1 attendu) ; ffmpeg absent ; qualité darija inconnue ; XTTS lourd |
| **Complexité** | **M** (mais **L** si l'on veut un temps de réponse interactif) |

---

## Phase 06.7 — Integration

| | |
|---|---|
| **Objectif** | Assembler : UI 18 sections, export, jobs SSE, orchestrateur complet. |
| **Modules** | M11 + toutes les interfaces |
| **Fichiers** | `ui/app.py`, `ui/pages/*` (18), `ui/components/*`, `modules/m11_export/*`, `orchestrator/queue.py`, `api/v1/jobs.py`, `api/v1/export.py` |
| **Dépendances** | 06.2 → 06.6 |
| **Critères d'acceptation** | parcours complet upload → extraction → résumé → traduction → export PDF en une session ; progression visible ; export arabe avec caractères arabes vérifiés après ré-extraction ; sélection de tâches respectée (pas de calcul superflu) ; annulation fonctionnelle |
| **Tests** | parcours de bout en bout ; test RTL d'export ; test de sélection partielle ; test SSE ; test de suppression (cascade) |
| **Résultat attendu** | **application démontrable** |
| **Risques** | GTK/WeasyPrint sous Windows ; état Streamlit ; lenteur perçue ; incohérence UI↔API |
| **Complexité** | **L** |

---

## Phase 06.8 — Evaluation and Optimization

| | |
|---|---|
| **Objectif** | Mesurer réellement, documenter, optimiser sans casser la reproductibilité. |
| **Modules** | tous (mesure, pas de nouvelle fonctionnalité) |
| **Fichiers** | `experiments/*/run.py`, `scripts/benchmark.py`, `ANALYSIS/EVALUATION/` (à créer plus tard), `README.md` |
| **Dépendances** | 06.7 |
| **Critères d'acceptation** | chaque métrique publiée est reproductible (graine + split hash + version) ; latence et RAM mesurées sur la machine réelle ; tableau final académique vs production ; aucune métrique `null` présentée comme un score |
| **Tests** | rejouabilité (même résultat à graine égale), non-régression des splits, contrôle des tailles mémoire |
| **Résultat attendu** | rapport d'évaluation honnête + recommandations |
| **Risques** | temps de calcul CPU prohibitif ; tentation de publier des scores partiels ; oubli du re-split DVOICE |
| **Complexité** | **M** (mais long en temps machine) |

---

## 1. Ordre, dépendances et chemin critique

```mermaid
flowchart LR
    P1["06.1 Foundation<br/>M"] --> P2["06.2 Core PDF<br/>XL"]
    P2 --> P3["06.3 Linguistic<br/>L"]
    P3 --> P4["06.4 Analysis<br/>L"]
    P3 --> P5["06.5 Generation<br/>L"]
    P4 --> P7["06.7 Integration<br/>L"]
    P5 --> P7
    P6["06.6 Speech<br/>M"] --> P7
    P3 --> P6
    P7 --> P8["06.8 Evaluation<br/>M"]
```

**Chemin critique : 06.1 → 06.2 → 06.3 → 06.4/06.5 → 06.7 → 06.8.**
06.6 (Speech) est parallélisable après 06.3 : il ne bloque rien d'autre que l'onglet Speech.

---

## 2. Jalons de démonstration

| Jalon | Après | Ce qui est montrable |
|---|---|---|
| D1 | 06.2 | upload + extraction + OCR + aperçu |
| D2 | 06.3 | POS, NER, parsing surlignés |
| D3 | 06.4 | classification + recherche sémantique avec pages |
| D4 | 06.5 | résumé et traduction |
| D5 | 06.6 | dictée vocale |
| D6 | 06.7 | parcours complet + export PDF trilingue |
| D7 | 06.8 | tableau de métriques mesurées |

---

## 3. Definition of Done (par phase)

Une phase n'est « terminée » que si :
1. les endpoints répondent et sont documentés dans OpenAPI ;
2. les erreurs sont typées et testées ;
3. chaque résultat porte `model.id@version` ;
4. les tests unitaires et d'intégration passent ;
5. la RAM mesurée reste sous le budget ;
6. aucune métrique non mesurée n'est affichée ;
7. le mode `commercial` reste bloquant pour les modèles NC.

---

## 4. Risques transverses et parades

| Risque | Phase la plus exposée | Parade |
|---|---|---|
| Pic mémoire sur PDF dense | 06.2 | page par page, plafond, mesure systématique |
| Dépendances natives Windows | 06.2, 06.6, 06.7 | détection au démarrage + repli documenté |
| Lenteur CPU | 06.5, 06.6 | batch nocturne, cache, messages de progression |
| Licence NC utilisée par erreur | 06.1, 06.5, 06.6 | gating centralisé + tests |
| Désalignement d'offsets | 06.3 | double ancrage caractères/tokens |
| Hallucination de résumé | 06.5 | extractif par défaut, avertissement, pages sources |
| Index vectoriel incohérent | 06.4 | collection liée au modèle + refus 409 |
| Scores non reproductibles | 06.8 | splits hashés + graines + versions |
| Dérive du périmètre | toutes | DoD + refus des fonctionnalités hors périmètre |

---

## 5. Ce que le roadmap n'inclut pas

- L'entraînement des modèles (hors application, dans `experiments/`).
- Le déploiement multi-utilisateur ou cloud.
- L'authentification avancée.
- Le QA documentaire (RAG extractif), faute de dataset.
- Toute promesse de date.

---

## 6. Effort relatif (sans dates)

| Phase | Complexité | Poids relatif |
|---|---|---:|
| 06.1 | M | 10 % |
| 06.2 | XL | 30 % |
| 06.3 | L | 15 % |
| 06.4 | L | 12 % |
| 06.5 | L | 12 % |
| 06.6 | M | 6 % |
| 06.7 | L | 10 % |
| 06.8 | M | 5 % |

**Lecture :** la phase 06.2 (PDF) concentre le risque ; toute sous-estimation se répercute sur 06.3–06.7.
