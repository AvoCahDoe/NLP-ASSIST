# MODEL_SELECTION_VALIDATION_LOG
## PDF NLP Assistant — PHASE 05, journal des vérifications

**Date :** 12/12/2026
**Règle :** aucun entraînement, aucun fine-tuning, aucun téléchargement de poids, aucune modification de dataset ou d'ancien rapport.

---

## 1. Entrées consultées

| Document | Lu |
|---|---|
| `ANALYSIS/MASTER/MASTER_PROJECT_AUDIT.md` | Oui |
| `MASTER_DATASET_INVENTORY.csv` | Oui (généré et validé) |
| `MASTER_DATASET_STATISTICS.json` | Oui |
| `MASTER_TASK_DATASET_MATRIX.csv` | Oui |
| `MASTER_LANGUAGE_COVERAGE.csv` | Oui |
| `MASTER_COURSE_COVERAGE_MATRIX.csv` | Oui |
| `MASTER_ISSUES_AND_GAPS.md` | Oui |
| `MASTER_FINAL_DATASET_DECISIONS.md` | Oui |
| `MASTER_PROJECT_READINESS.md` | Oui |
| `MASTER_VALIDATION_LOG.md` | Oui |
| Anciens rapports par tâche (`analysis/*`) | Consultés via les index et les rapports du disque ; non re-écrits |

## 2. Inspection matérielle

Script : `ANALYSIS/MODEL_SELECTION/scripts/inspect_environment.py`.

| Mesure | Résultat |
|---|---|
| OS | Windows 11, AMD64 |
| CPU | 8 processeurs logiques (Intel) |
| RAM | 15,81 Go (9,84 Go libres) |
| GPU | Aucun NVIDIA détecté |
| Disque libre | 106,69 Go |
| Python | 3.12.10 |
| torch | 2.15.0+cpu |
| transformers / datasets / stanza / spacy / gensim | Absents |
| sklearn / numpy / pandas / pyarrow / pypdf | Présents |

**Scénarios :** A CPU disponible ; B GPU local indisponible ; C Colab GPU Non vérifié.

## 3. Recherches web réalisées (12/12/2026)

| Sujet recherché | Résultat retenu | Statut |
|---|---|---|
| BART-large-CNN | 0,4 B paramètres, licence MIT | Vérifié |
| mT5-small | 300 M paramètres, Apache-2.0 | Vérifié |
| NLLB-200-distilled-600M | 600 M, CC-BY-NC-4.0, 200 langues | Vérifié |
| mBART-50 M2M | 50+ langues, codes ar_AR/fr_XX/en_XX | Vérifié (langues) ; licence Non vérifiée |
| bge-m3 | 569 M, 1 024 dims, 8 192 tokens, MIT | Vérifié |
| multilingual-e5-large | 560 M, 1 024 dims, ~100 langues, MIT | Vérifié |
| LaBSE | 109 langues, Apache-2.0 | Vérifié ; paramètres Non vérifiés |
| MiniLM multilingue | 118 M, 384 dims, Apache-2.0 | Vérifié |
| Whisper-small | 244 M, 99 langues, Apache-2.0 (HF) / MIT (GitHub) | Vérifié avec contradiction |
| XLS-R-300m | 300 M, 128 langues, Apache-2.0 | Vérifié |
| XTTS-v2 | 17 langues dont ar/fr/en, CPML non commercial | Vérifié |
| MMS-TTS | CC-BY-NC-4.0, 1000+ langues, `fra` listé | Vérifié ; arabe Non vérifié |
| SpeechT5 | MIT, checkpoint TTS anglais | Vérifié |
| LayoutLMv3 | 0,1 B, CC-BY-NC-SA-4.0 | Vérifié |
| PyMuPDF | AGPL-3.0 ou commercial | Vérifié |
| CAMeLBERT-MSA | Apache-2.0 | Vérifié |
| AraBERTv02 | 136 M | Vérifié ; licence Non vérifiée |
| CamemBERT-base | 110 M, MIT | Vérifié |
| Stanza | Apache-2.0, 70-80 langues | Vérifié |
| UDPipe 2 | 72 langues (UD 2.12) | Vérifié ; licence Non vérifiée |
| Docling | MIT, PDF/Office/OCR, VLM Granite-Docling 258 M Apache-2.0 | Vérifié |
| Table Transformer detection | 28,8 M, MIT | Vérifié |
| PaddleOCR | Apache-2.0, 80+ langues | Vérifié ; arabe partiellement |
| Tesseract | Apache-2.0, 100+ langues (ara/fra/eng) | Vérifié |
| Helsinki-NLP/opus-mt-ar-fr | Existe ; BLEU 43,5 / chrF 0,602 sur Tatoeba.ar.fr | Vérifié ; licence Non vérifiée |

## 4. Informations non disponibles ou non vérifiées

| Information | Raison |
|---|---|
| Paramètres exacts de mBERT, XLM-R-base, mT5-base, mBART-50, Whisper-base/medium, MMS ASR, LaBSE, XTTS-v2, SpeechT5 | Non affichés dans les résultats de recherche |
| Licences de mBART-50, opus-mt, XLM-R, mBERT, AraBERT, UDPipe, Trankit, Benepar, pypdf, pdfplumber | Non confirmées par une source consultée |
| Scores ROUGE/BLEU/F1 des modèles pré-entraînés | Non récupérés dans cette phase |
| Support réel de la Darija par Whisper/MMS | Non vérifié |
| Checkpoint MMS-TTS arabe exact | Non vérifié |
| Support de Benepar pour ar/fr | Non vérifié |
| Offre Colab actuelle | Non vérifié |
| Latence et débit locaux | Non mesurés (interdit) |

## 5. Décisions prises

- 73 candidats dans `MODEL_SELECTION_MATRIX.csv`.
- 74 techniques/architectures dans `ACADEMIC_MODELS_MATRIX.csv` (toutes les techniques obligatoires du cours).
- 16 modèles/outils dans `PRODUCTION_MODELS_MATRIX.csv`.
- 13 lignes dans `FINAL_MODEL_DECISION_MATRIX.csv` (11 tâches + 2 variantes NER par langue).
- Aucun modèle n'a été téléchargé ni exécuté.

## 6. Contrôles finaux

| Contrôle | Résultat |
|---|---|
| Aucun entraînement lancé | Oui |
| Aucun fine-tuning | Oui |
| Aucun poids téléchargé | Oui |
| Aucun dataset modifié | Oui |
| Anciens rapports inchangés | Oui |
| Aucune métrique inventée | Oui (scores provisoires explicitement marqués) |
| Modèle / architecture / outil / API distingués | Oui (colonne Type) |
| ASR et TTS distingués | Oui |
| POS et Parsing distingués | Oui |
| Dependency et Constituency distingués | Oui |
| Toutes les techniques du cours présentes | Oui (74 lignes académiques) |
| Licences marquées Non vérifié si non prouvées | Oui |
