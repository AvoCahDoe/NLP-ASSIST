# MASTER_VALIDATION_LOG
## PDF NLP Assistant — journal des opérations, sources et limitations

**Date :** 12/12/2026
**Portée :** audit complet en lecture seule des données réellement présentes sur disque, vérification des anciens rapports, validation du projet par rapport au programme de cours.

**Règle de sécurité appliquée :** aucun entraînement, aucun fine-tuning, aucun téléchargement, aucune modification, suppression ou déplacement d'un fichier dans `DATASETS/`. Tous les nouveaux fichiers sont écrits dans `ANALYSIS/MASTER/`.

---

## 1. Environnement

| Élément | Valeur vérifiée |
|---|---|
| Système | Windows (shell PowerShell) |
| Répertoire de travail | `C:\Users\USER\Desktop\PDF_NLP_ASSISTANT` |
| Python | `py -3.12` → Python 3.12.10 |
| Bibliothèques utilisées | pyarrow 26.0.1, pypdf, zipfile, tarfile, json, csv, gzip |
| Encodage console | `PYTHONIOENCODING=utf-8` |

## 2. Opérations réalisées

Chaque opération a été faite en lecture seule. Les scripts sont conservés dans `ANALYSIS/MASTER/scripts/` pour reproduction.

| # | Opération | Script | Résultat |
|---|---|---|---|
| 1 | Inventaire global des dossiers et extensions | `inventory_broad.py` | 10 069 fichiers, 29 656 256 883 octets (27,620 Go) |
| 2 | Liste fichier par fichier de `DATASETS/` | `list_dataset_files.py` | 10 069 fichiers inventoriés |
| 3 | Inspection des archives sans extraction | `inspect_archives.py` | 7 ZIP + 4 TAR.GZ listés ; DocLayNet : 162 946 membres |
| 4 | Schéma, lignes et échantillons des 51 Parquet | `inspect_parquet.py` | 51 fichiers lus |
| 5 | Métadonnées Hugging Face (ClassLabel, features) | `inspect_hf_metadata.py` | labels NER/FLEURS décodés |
| 6 | Audit UD POS + Dependency | `analyze_ud.py` | 3 ZIP, 9 fichiers officiels, 40 628 phrases, 937 407 tokens |
| 7 | Audit NER | `analyze_ner_v2.py` | 13 fichiers, 2 327 979 tokens |
| 8 | Audit classification | `analyze_classification.py` | 2 fichiers, 128 000 lignes |
| 9 | Audit summarization | `analyze_summarization.py` | 12 fichiers Parquet |
| 10 | Audit traduction | `analyze_translation.py` | FLORES 204 colonnes, MultiUN 2 shards |
| 11 | Audit embeddings | `analyze_embeddings_v2.py` | 13 fichiers, 1 643 700 lignes MIRACL |
| 12 | Audit FLEURS | `analyze_fleurs.py` | 11 fichiers, 31,605 h |
| 13 | Audit LibriSpeech | `analyze_librispeech.py` | 3 TAR.GZ, 111,382 h, transcriptions 100 % |
| 14 | Audit DVOICE | `analyze_dvoice.py` | 13 686 WAV, 13,504 h, 11 346 lignes CSV |
| 15 | Audit DocLayNet + GovDocs1 | `analyze_pdf_documents.py` | 81 473 PDF, 5 000 PDF, 200 échantillonnés |
| 16 | Consolidation structurée | `build_master_structured.py` | 4 livrables CSV/JSON |
| 17 | Matrice du programme | `build_course_matrix.py` | 86 techniques |

## 3. Sources des chiffres

Deux catégories sont strictement distinguées dans tous les livrables :

1. **Chiffres mesurés** : produits par les scripts ci-dessus, en lisant les fichiers réels (métadonnées Parquet, en-têtes WAV/FLAC, répertoires ZIP/TAR, contenus CSV/TSV dans les archives).
2. **Chiffres déclarés par les anciens rapports** : repris uniquement dans la table de vérification de `MASTER_PROJECT_AUDIT.md` et `MASTER_ISSUES_AND_GAPS.md`, jamais utilisés comme faits.

Aucune statistique n'a été estimée ou inventée. Quand une valeur n'est pas mesurable :
- provenance exacte des exports Hugging Face → **Non vérifié** ;
- licences autres que UD → **Non vérifié** ;
- langues des PDF DocLayNet/GovDocs1 → **Non vérifié** ;
- qualité audio subjective → **Non vérifié** (non écoutée).

## 4. Ce qui a été inspecté

- 3 domains de texte annoté : NER, POS, Parsing.
- 4 domaines de texte/paires : Summarization, Translation, Classification, Embeddings.
- 1 domaine audio : Speech (FLEURS, LibriSpeech, DVOICE).
- 1 domaine document : PDF Documents (DocLayNet, GovDocs1, PubLayNet).
- Les 3 treebanks UD en ZIP, sans extraction permanente.
- Les archives TAR.GZ en streaming (`r|gz` pour LibriSpeech, `r:gz` pour DVOICE), sans décompression sur disque.

## 5. Ce qui n'a pas été fait (limitations)

| Limitation | Raison |
|---|---|
| Écoute audio | Aucun outil d'écoute ; qualité audio subjective **Non vérifié** |
| Lecture intégrale des 5 000 PDF GovDocs1 | Échantillon de 200 pour les pages/texte ; le reste seulement pesé |
| Lecture intégrale des 81 473 PDF DocLayNet | Échantillon de 300 JSON et de 50 PDF |
| Vérification en ligne des licences | Aucun téléchargement autorisé ; licences non UD **Non vérifié** |
| Annotation manuelle de la qualité linguistique | Non réalisable ici ; seules des mesures automatiques |
| Détection statistique de langue | Détection par script Unicode + heuristique de mots-outils ; ne distingue pas les dialectes |
| Entraînement / évaluation de modèles | Interdit par la mission |

## 6. Volumétrie disque

| Mesure | Valeur |
|---|---|
| `DATASETS/` total | 29 656 256 883 octets = **27,620 Go** |
| Fichiers | 10 069 |
| Plus gros élément | `DocLayNet_extra.zip` : 8 008 878 198 octets (7,459 Go) |
| Espace temporaire utilisé | ~0 (lecture streaming ; aucun fichier extrait) |

## 7. Reproduction

Tous les scripts sont dans `ANALYSIS/MASTER/scripts/`. Les résultats intermédiaires par domaine sont dans `ANALYSIS/MASTER/output/*.json`. Exécution typique :

```powershell
$env:PYTHONIOENCODING="utf-8"
py -3.12 ANALYSIS\MASTER\scripts\analyze_ud.py
py -3.12 ANALYSIS\MASTER\scripts\analyze_ner_v2.py
py -3.12 ANALYSIS\MASTER\scripts\analyze_classification.py
py -3.12 ANALYSIS\MASTER\scripts\analyze_summarization.py
py -3.12 ANALYSIS\MASTER\scripts\analyze_translation.py
py -3.12 ANALYSIS\MASTER\scripts\analyze_embeddings_v2.py
py -3.12 ANALYSIS\MASTER\scripts\analyze_fleurs.py
py -3.12 ANALYSIS\MASTER\scripts\analyze_librispeech.py
py -3.12 ANALYSIS\MASTER\scripts\analyze_dvoice.py
py -3.12 ANALYSIS\MASTER\scripts\analyze_pdf_documents.py
py -3.12 ANALYSIS\MASTER\scripts\build_master_structured.py
py -3.12 ANALYSIS\MASTER\scripts\build_course_matrix.py
```

## 8. Validation finale des livrables

| Contrôle | Résultat |
|---|---|
| 10 livrables présents dans `ANALYSIS/MASTER/` | Vérifié (voir `MASTER_PROJECT_AUDIT.md`, section 12) |
| CSV encodés UTF-8 BOM, séparateur `;` | Vérifié |
| JSON valides, sans NaN ni Infinity | Vérifié (nettoyage récursif dans `build_master_structured.py`) |
| Nombres cohérents entre Markdown, CSV et JSON | Vérifié : tous dérivés des mêmes fichiers `output/*.json` |
| Aucun fichier original modifié | Vérifié : seules des lectures |
| Anciens rapports inchangés | Vérifié : aucun fichier de `analysis/` ou `ANALYSIS/` existant n'a été réécrit |

## 9. Points restant Non vérifiés (à lever plus tard)

1. Licences des datasets non UD (OpenNER, ANERCorp, AdminSet, FrenchNER, MIRACL, WikiMatrix, STS17, FLEURS, LibriSpeech, DVOICE, DocLayNet, GovDocs1, XSum, CNN/DailyMail, XL-Sum, MultiUN, FLORES-200).
2. Provenance exacte et noms des dépôts Hugging Face d'origine.
3. Langues réellement présentes dans DocLayNet et GovDocs1.
4. Qualité audio subjective et exactitude des transcriptions FLEURS/DVOICE/LibriSpeech.
5. Rapports RONEC/Europeana/WikiANN/Tatoeba/Silent Witness/arXiv/Arabic Summarization : ces datasets sont absents du disque actuel, leurs anciennes analyses ne sont pas reproductibles.
