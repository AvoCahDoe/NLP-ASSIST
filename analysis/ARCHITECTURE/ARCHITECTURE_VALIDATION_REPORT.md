# ARCHITECTURE_VALIDATION_REPORT
## PDF NLP Assistant — contrôle de cohérence de la conception

**Date :** 12/12/2026 — **Phase :** 06 (conception)
**Objet :** vérifier que l'architecture livrée est complète, cohérente avec les phases 04 et 05, réalisable sur le matériel mesuré, et exempte d'affirmations non prouvées.

---

## 1. Contrôle des 12 livrables

| # | Fichier | Présent | Contenu vérifié |
|---:|---|---|---|
| 1 | `SYSTEM_ARCHITECTURE.md` | ✅ | couches, 18 fonctionnalités → 11 modules, 2 diagrammes |
| 2 | `MODULE_ARCHITECTURE.md` | ✅ | 11 modules × 9 rubriques, 2 diagrammes |
| 3 | `TECHNOLOGY_STACK_DECISIONS.md` | ✅ | 11 comparaisons pondérées + rejets motivés |
| 4 | `MODEL_INTEGRATION_DESIGN.md` | ✅ | registre, adaptateurs, gating licence, 1 diagramme |
| 5 | `DATA_FLOW_DESIGN.md` | ✅ | 11 artefacts, contrats, rétention, 2 diagrammes |
| 6 | `API_DESIGN.md` | ✅ | 39 endpoints, 25 codes d'erreur, schémas JSON |
| 7 | `DATABASE_AND_STORAGE_DESIGN.md` | ✅ | 11 tables, DDL, arborescence, 1 diagramme |
| 8 | `UI_UX_STRUCTURE.md` | ✅ | 19 sections (18 + paramètres), états, RTL |
| 9 | `RESOURCE_AND_DEPLOYMENT_ARCHITECTURE.md` | ✅ | 3 environnements, budget RAM, 1 diagramme |
| 10 | `ACADEMIC_EXPERIMENTS_MAPPING.md` | ✅ | **86 techniques**, protocoles |
| 11 | `IMPLEMENTATION_ROADMAP.md` | ✅ | 8 phases, DoD, 1 diagramme |
| 12 | `ARCHITECTURE_VALIDATION_REPORT.md` | ✅ | ce document |
| + | `ACADEMIC_EXPERIMENTS_MAPPING.csv` | ✅ | 86 lignes, 8 colonnes (livrable de support) |

**Fichiers créés hors `ANALYSIS/ARCHITECTURE/` : aucun.**
**Fichiers modifiés ou supprimés : aucun.**
**Aucun poids téléchargé, aucun entraînement, aucun dataset touché.**

---

## 2. Contrôle des diagrammes Mermaid

| # | Diagramme | Fichier | Type | Statut syntaxe |
|---:|---|---|---|---|
| 1 | Architecture globale | `SYSTEM_ARCHITECTURE.md` §4 | `flowchart TD` | conforme |
| 2 | Pipeline PDF | `SYSTEM_ARCHITECTURE.md` §5 | `flowchart LR` | conforme |
| 3 | Graphe de dépendances des tâches | `SYSTEM_ARCHITECTURE.md` §8 | `flowchart TD` | conforme |
| 4 | Modules NLP | `MODULE_ARCHITECTURE.md` | `flowchart TD` | conforme |
| 5 | Pipeline Speech | `MODULE_ARCHITECTURE.md` M10 | `flowchart LR` + sous-graphes | conforme |
| 6 | Orchestrateur de modèles | `MODEL_INTEGRATION_DESIGN.md` §1 | `flowchart TD` | conforme |
| 7 | Flux de données | `DATA_FLOW_DESIGN.md` §1 | `flowchart TD` | conforme |
| 8 | Déploiement | `RESOURCE_AND_DEPLOYMENT_ARCHITECTURE.md` §5 | `flowchart TB` | conforme |
| 9 | Séquence recherche | `DATA_FLOW_DESIGN.md` §4 | `sequenceDiagram` | conforme |
| 10 | ER base de données | `DATABASE_AND_STORAGE_DESIGN.md` §2 | `erDiagram` | conforme |
| 11 | Ordre des phases | `IMPLEMENTATION_ROADMAP.md` §1 | `flowchart LR` | conforme |

**Règles de syntaxe appliquées** : identifiants sans espaces ni accents, libellés systématiquement entre guillemets, pas de parenthèses non quotées, pas de `%` dans les libellés, flèches étiquetées avec `|"…"|`.

**Limite honnête** : les diagrammes n'ont **pas été rendus** (aucun `mermaid-cli`, aucun Node.js installé). La conformité est vérifiée par **relecture des règles de grammaire**, pas par compilation. Statut de rendu : **Non vérifié**.

---

## 3. Contrôle de couverture fonctionnelle (18 fonctionnalités)

| # | Fonctionnalité | Module | Endpoint | Section UI | Statut |
|---:|---|---|---|---|---|
| 1 | PDF Upload | M01 | `POST /documents` | 2 | ✅ |
| 2 | Text Extraction | M02 | `POST /{id}/extract` | 4 | ✅ |
| 3 | OCR | M02 | `POST /{id}/ocr` | 5 | ✅ |
| 4 | Layout Analysis | M03 | `POST /{id}/layout` | 6 | ✅ |
| 5 | Preprocessing | M04 | `POST /{id}/preprocess` | 7 | ✅ |
| 6 | Language Detection | M04 | `POST /{id}/language` | 7 (badge) | ✅ |
| 7 | NER | M05 | `POST /{id}/ner` | 8 | ✅ |
| 8 | POS | M05 | `POST /{id}/pos` | 9 | ✅ |
| 9 | Dependency Parsing | M05 | `POST /{id}/parse` | 10 | ✅ |
| 10 | Constituency Parsing | M05 | `POST /{id}/constituency` | 10 | ✅ (démo / refus explicite) |
| 11 | Classification | M06 | `POST /{id}/classify` | 11 | ✅ |
| 12 | Embeddings | M07 | `POST /{id}/embeddings` | 12 | ✅ |
| 13 | Semantic Search | M07 | `POST /{id}/search` | 13 | ✅ |
| 14 | Summarization | M08 | `POST /{id}/summarize` | 14 | ✅ |
| 15 | Translation | M09 | `POST /{id}/translate` | 15 | ✅ |
| 16 | Speech-to-Text | M10.A | `POST /{id}/speech/asr` | 16 | ✅ |
| 17 | Text-to-Speech | M10.B | `POST /{id}/speech/tts` | 16 | ✅ (désactivé par défaut) |
| 18 | PDF Export | M11 | `GET /{id}/export` | 17 | ✅ |

**18/18 couvertes**, chacune avec module + endpoint + écran. Aucune fonctionnalité orpheline.

---

## 4. Contrôle de conservation des techniques académiques

| Vérification | Résultat |
|---|---|
| Techniques listées dans `MASTER_COURSE_COVERAGE_MATRIX.csv` | 86 |
| Lignes dans `ACADEMIC_EXPERIMENTS_MAPPING.csv` | **86** |
| Techniques supprimées | **0** |
| Techniques sans module cible | **0** |
| Techniques sans dataset (assumé et documenté) | 2 (Speech Synthesis, Constituency) |
| Techniques sans dataset requis par nature | 9 (regex, matchers, one-hot, dropout, dense, stopwords…) |
| Techniques « partielles » | 11 (NLG, phonétique, phonologie, discours, Transformers, BERT, GPT, T5, sigmoid, emoji, abréviations) |
| Écart 74 (phase 05) vs 86 (cours) | expliqué : regroupements de variantes (`Unigram/Bigram/Trigram/N-Grams`) ; le mapping phase 06 rétablit 86 lignes |
| Techniques présentées comme « production » alors qu'elles sont académiques | 0 |

**Conclusion : aucun abandon de technique.** Les deux lacunes (TTS, constituency) restent présentes **dans l'architecture** sous forme de modules avec refus explicite — elles ne sont pas silencieusement retirées.

---

## 5. Contrôle de cohérence avec la phase 05 (Model Selection)

| Décision phase 05 | Traduction en architecture | Cohérent ? |
|---|---|---|
| BART-CNN pour le résumé EN | `bart-large-cnn` dans le registre, tâche `summarize`, langue `en` | ✅ |
| mT5-base pour le résumé AR | `mt5-base`, langue `ar` | ✅ |
| mBART-50 production / NLLB alternatif | registre + `LICENSE_MODE` (NLLB = NC vérifié) | ⚠️ résolu, voir C1 |
| XLM-R multilingue + CAMeLBERT/CamemBERT | 4 entrées distinctes, sélection par langue | ✅ |
| bge-m3 (GPU) / MiniLM (CPU) | sélection par `device`, index lié au modèle | ✅ |
| Stanza pour POS/parsing | adaptateur dédié, 3 langues | ✅ |
| Whisper-small ASR | `faster-whisper` sur les mêmes poids | ✅ (runtime ≠ modèle) |
| Docling + Table Transformer + Tesseract | M02/M03, avec repli heuristique | ✅ |
| XTTS-v2 démo non commerciale | `ENABLE_TTS=false` + `LICENSE_MODE` | ✅ |
| TTS et constituency en démonstration théorique | modules présents, endpoints qui refusent proprement | ✅ |
| Aucune performance mesurée | `metrics` à `null` + `metric_status` | ✅ |

---

## 6. Incohérences détectées dans les phases précédentes

> Les fichiers des phases 04 et 05 **n'ont pas été modifiés**. Chaque écart est signalé et **résolu au niveau de l'architecture**.

| # | Incohérence | Source | Gravité | Résolution architecturale |
|---|---|---|---|---|
| **C1** | mBART-50 est justifié « pour la licence » alors que sa licence est **Non vérifiée**, tandis que NLLB est explicitement **CC-BY-NC** (vérifié). On préfère donc un modèle à licence inconnue à un modèle à licence restrictive connue — ce n'est pas un argument de licence. | `MODEL_SELECTION_MASTER_REPORT.md` §9.1 ; `FINAL_MODEL_DECISION_MATRIX.csv` | **Élevée** | `LICENSE_MODE` : NLLB autorisé en académique (non commercial), interdit en commercial ; mBART **inutilisable** tant que sa licence n'est pas vérifiée ; aucun modèle NC en mode commercial. La décision devient explicite au lieu d'être implicite. |
| **C2** | `PRODUCTION_MODELS_MATRIX.csv` (16 entrées) **omet** mT5-base (pourtant production AR dans `FINAL_MODEL_DECISION_MATRIX.csv`), opus-mt (traduction CPU), le SVM linéaire (classification CPU) et Benepar (constituency). | phase 05, deux CSV contradictoires | **Élevée** | L'architecture retient **`FINAL_MODEL_DECISION_MATRIX.csv`** comme autorité et inscrit les 4 entrées manquantes au registre. Le CSV de phase 05 est signalé comme incomplet (à corriger en phase 05, pas ici). |
| **C3** | « Tesseract : arabe, français, anglais **vérifiés** » suggère une validation de qualité, alors que seule l'**existence des packs** a été constatée et que la qualité est explicitement « à mesurer ». | `PRODUCTION_MODELS_MATRIX.csv` vs `MASTER_PROJECT_AUDIT.md` §9 | Moyenne | M02 distingue « pack présent » de « qualité mesurée » ; **CER/WER OCR marqués `not_measurable`** faute de vérité terrain. |
| **C4** | La règle « modèles ≤ 600 M en inférence CPU » est contredite par mBART-50 (~611 M) et MMS (~1 B) présents dans la sélection. | `MODEL_ARCHITECTURE_DESIGN.md` §7 vs registre | Moyenne | Plafond explicite : **≤ 700 M** autorisé avec marge RAM ; MMS (1 B) **exclu du CPU par défaut** ; refus avant chargement si RAM libre < 3 Go. |
| **C5** | Les estimations RAM de la phase 05 ne suivent pas exactement la formule annoncée (« +30 % d'overhead ») : BART 1,62 Go × 1,3 = 2,1 Go, mais le tableau indique ~3 Go. | `MODEL_RESOURCE_REQUIREMENTS.md` §3 | Faible | L'architecture applique **+30 % de façon constante** (BART ≈ 2,1 Go) **et** ajoute une marge de sécurité de 3 Go ; les deux documents restent des **estimations**, jamais des mesures. |
| **C6** | Licence de Whisper-small : **Apache-2.0** (carte HF) vs **MIT** (dépôt GitHub) — contradiction non levée. | `MODEL_LICENSES_AND_PROVENANCE.md` | Moyenne | Aucune revendication commerciale sur Whisper ; statut « contradiction non résolue » conservé dans la fiche modèle ; à trancher avant toute diffusion. |
| **C7** | « 156,491 h d'audio » additionne FLEURS + LibriSpeech + DVOICE, mais DVOICE (13,504 h) contient **6 variantes augmentées** pour seulement **2,274 h originales**. | `MASTER_PROJECT_AUDIT.md` §4.8 | Moyenne | L'architecture ne parle jamais de « 156 h uniques » : budget d'entraînement exprimé en **heures originales** (≈ 145 h) et DVOICE re-splitté par clip de base. |
| **C8** | « Aucune classification anglaise native » (audit) vs présence d'une ligne « NER (anglais) » (phase 05) : ce sont deux tâches différentes, mais la formulation peut prêter à confusion. | audit §4.4 vs `FINAL_MODEL_DECISION_MATRIX.csv` | Faible | Précision : l'**anglais NER** dispose de 229 676 tokens (OpenNER), l'**anglais en classification** n'a **aucune** colonne `eng_*`. Les deux sont désormais distingués dans `MODULE_ARCHITECTURE.md`. |
| **C9** | « Docling : arabe support précoce » est présenté sans corpus PDF arabe vérifié. | `PRODUCTION_MODELS_MATRIX.csv` | Moyenne | Aucune validation arabe revendiquée ; le support arabe de Docling/Tesseract est **Non vérifié en qualité** et testé sur documents utilisateur. |
| **C10** | Le nombre de fichiers diffère entre la matrice de sélection (74) et la couverture du cours (86). | phases 04/05 | Faible | Écart **explicable** (regroupements), documenté dans `ACADEMIC_EXPERIMENTS_MAPPING.md` §6, et corrigé par un mapping à 86 lignes. |
| **C11** | `pypdf` est décrit « BSD-3 probable » alors qu'aucune vérification n'a été faite ; la même prudence n'est pas appliquée partout. | `MODEL_LICENSES_AND_PROVENANCE.md` | Faible | Statut conservé **Non vérifié** ; aucune affirmation de licence dans l'architecture. |
| **C12** | La phase 05 annonce « 22 datasets réels » ; le lecteur peut compter 23 en incluant PubLayNet (vide). | `MODEL_SELECTION_MASTER_REPORT.md` §1 | Faible | Formulation reprise : **22 avec données réelles, 23 en comptant PubLayNet vide** ; aucune donnée n'est inventée pour PubLayNet. |

**Bilan : 2 incohérences de gravité élevée (C1, C2), 5 moyennes, 5 faibles.** Aucune n'invalide l'architecture ; toutes sont résolues par une règle explicite ou un signalement.

---

## 7. Contrôle des besoins matériels

| Contrainte mesurée | Respectée ? | Preuve de conception |
|---|---|---|
| 15,81 Go RAM | ✅ | 1 modèle lourd à la fois, marge 3 Go, refus avant chargement |
| 8 processeurs logiques | ✅ | 1 worker lourd + 4 légers, pas de parallélisme massif |
| **Aucun GPU** | ✅ | `device=cpu` par défaut, fp32, int8 optionnel ; aucun modèle fp16 CPU |
| 106,69 Go libres | ✅ | 75-100 Go estimés au pire ; téléchargement des poids à la demande |
| Windows 11 | ✅ | dépendances natives détectées (Tesseract, ffmpeg, GTK) + replis |
| Python 3.12.10 / torch 2.15.0+cpu | ✅ | stack compatible en principe ; versions à figer |
| Aucun accès Colab garanti | ✅ | scénario B marqué **Non vérifié** ; rien n'en dépend pour l'application |

**Point le plus serré : la RAM.** Un seul modèle de 600 M + UI + Chroma reste sous la limite, mais toute exécution parallèle est interdite par conception.

---

## 8. Contrôle des dépendances

| Dépendance | Type | Risque | Parade |
|---|---|---|---|
| Tesseract 5 | binaire natif Windows | installation hors pip | détection `/health/ready` + message |
| ffmpeg | binaire natif | idem | repli WAV uniquement |
| GTK / Pango | bibliothèque native | WeasyPrint peut échouer | repli ReportLab + bidi |
| `pypdfium2` ou poppler | rendu de page | licence à vérifier | fallback pdf2image si poppler présent |
| `chromadb` | wheel + dépendances | tire `onnxruntime`, numpy strict | test d'installation en 06.1 ; FAISS en repli |
| **NumPy 2.5.5 déjà installé** | conflit possible | certaines bibliothèques exigent `numpy<2` | environnement virtuel dédié + `requirements.lock` |
| `transformers` / `sentence-transformers` | Python | versions imbriquées (torch) | venv isolé |
| Stanza / spaCy | Python + modèles | téléchargement séparé | `scripts/fetch_models.py` explicite |
| NLTK data (WordNet) | ressource | absente par défaut | téléchargement explicite, mode dégradé |
| `rank_bm25` | Python pur | faible | — |
| `python-docx` | Python | faible | option |
| `arabic-reshaper`, `python-bidi` | Python | faible | repli export |

**Risque de version le plus sérieux : NumPy 2.x.** L'environnement mesuré a NumPy 2.5.5 ; plusieurs bibliothèques scientifiques n'ont pas encore stabilisé leur support. La phase 06.1 doit créer un **venv dédié** et geler les versions, sinon les échecs d'installation seront attribués à tort aux modèles.

---

## 9. Contrôle des interfaces entre modules

| Interface | Producteur → Consommateur | Vérification |
|---|---|---|
| `StructuredDocument` | M02/M03 → M04, M07, M08, M09, M11 | champs `pages/blocks/bbox/words` consommés par tous |
| `PreprocessedText` | M04 → M05, M06, M07, M08, M09 | triple couche + `span_map` |
| `Annotations` | M05 → M06 (features), M11 | double ancrage caractères/tokens |
| `Chunks` | M07 → recherche, M11 | `page_no` + `bbox` pour citation |
| `ModuleResult` | tous → orchestrateur, UI, export | schéma unique versionné |
| Jobs / SSE | orchestrateur → UI | progression par étape |
| `model@version` | registre → tous | traçabilité obligatoire |

**Point de friction identifié** : la `DependencyMatcher` de spaCy exige un `Doc` spaCy, alors que Stanza produit des arcs. Deux implémentations sont prévues (spaCy natif fr/en ; conversion Stanza marquée **Non vérifié**). L'architecture ne prétend pas que cela fonctionne en arabe.

---

## 10. Contrôle de réalisme du roadmap

| Question | Réponse |
|---|---|
| Les phases sont-elles ordonnées par dépendance réelle ? | Oui : contrats → PDF → linguistique → analyse → génération → speech → intégration → évaluation |
| Une phase peut-elle être menée sans GPU ? | Oui pour 06.1-06.4 et 06.6-06.8 (inférence) ; l'entraînement Transformer reste en 06.8/Colab |
| Le chemin critique est-il identifié ? | Oui : 06.1 → 06.2 → 06.3 → 06.4/06.5 → 06.7 → 06.8 |
| Les critères d'acceptation sont-ils testables ? | Oui (chacun est un test observable) |
| Les risques sont-ils localisés ? | Oui, 06.2 concentre le risque mémoire/PDF |
| Le périmètre est-il borné ? | Oui : ni entraînement dans l'app, ni QA documentaire, ni cloud |
| Des dates sont-elles promises ? | **Non**, conformément à la consigne |

**Verdict : roadmap réalisable**, avec un avertissement : la phase 06.2 (PDF/OCR) est la plus susceptible de dépasser les estimations, car elle dépend de dépendances natives et de PDF réels imprévisibles.

---

## 11. Ce qui reste « Non vérifié » et ne doit pas être présenté comme acquis

| Élément | Statut |
|---|---|
| Rendu réel des 11 diagrammes Mermaid | **Non vérifié** (pas de moteur de rendu installé) |
| Qualité OCR arabe (Tesseract/PaddleOCR) | **Non vérifié** — aucune mesure possible sans vérité terrain |
| Licence des poids Docling (layout) | **Non vérifié** |
| Licence de mBART-50, opus-mt, XLM-R, mBERT, AraBERT, UDPipe, Trankit, Benepar, pypdf, pdfplumber | **Non vérifié** |
| Licence exacte de Whisper-small | **Contradiction** Apache-2.0 / MIT |
| Support Darija par Whisper et MMS | **Non vérifié** |
| Support ar/fr de Benepar | **Non vérifié** |
| Rendu RTL de WeasyPrint sur Windows (GTK) | **Non vérifié** |
| Compatibilité NumPy 2.5.5 avec toute la pile | **Non vérifié** |
| Conversion Stanza → `Doc` spaCy | **Non vérifié** |
| Télémétrie Chroma en version cible | **Non vérifié** |
| Latence, débit, RAM réelle de chaque modèle | **Non mesuré** (interdit en phase 06) |
| Offre Colab T4/A100 | **Non vérifié** |
| Qualité du layout sur PDF arabes | **Non vérifié** (aucun corpus arabe) |
| Performance de tout modèle | **Non mesuré** |

---

## 12. Verdict

| Critère | Note |
|---|---|
| Complétude des livrables (12/12) | ✅ |
| Couverture des 18 fonctionnalités | ✅ 18/18 |
| Conservation des 86 techniques | ✅ 86/86 |
| Cohérence avec la phase 05 | ✅ avec 12 écarts documentés et résolus |
| Respect du matériel mesuré | ✅ (RAM = point critique) |
| Distinction académique / production | ✅ (deux niveaux, deux matrices) |
| Distinction ASR / TTS, POS / parsing, dépendances / constituants | ✅ |
| Absence de performance inventée | ✅ (métriques `null`, statuts explicites) |
| Règles strictes respectées (aucun code, aucun entraînement, aucun dataset) | ✅ |

### **Statut : READY WITH LIMITATIONS — architecture prête pour l'implémentation**

Conditions à remplir avant 06.1 :
1. Créer un **venv dédié** et geler les versions (risque NumPy 2.x).
2. Trancher **C1** (traduction) et **C2** (matrice de production incomplète) — la décision architecturale est prise, la documentation de phase 05 doit être alignée **plus tard**, sans être modifiée ici.
3. Préparer **3 PDF de test** (natif, scanné, arabe RTL) — indispensables pour valider 06.2.
4. Confirmer la disponibilité de Tesseract, ffmpeg et GTK sur le poste.

Aucun de ces points ne remet en cause l'architecture ; ils conditionnent la première phase de code.
