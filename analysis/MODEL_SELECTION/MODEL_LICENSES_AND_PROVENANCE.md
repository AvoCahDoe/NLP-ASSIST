# MODEL_LICENSES_AND_PROVENANCE
## PDF NLP Assistant — licences et provenance des modèles candidats

**Date :** 12/12/2026
**Méthode :** recherche web sur les cartes modèles et dépôts officiels le 12/12/2026. Aucun poids n'a été téléchargé.
**Règle :** une licence n'est déclarée « vérifiée » que si une source publique consultée la mentionne explicitement. Sinon : **Non vérifié**.

---

## 1. Tableau des licences

| Modèle / outil | Organisation | Licence (statut) | Restriction principale |
|---|---|---|---|
| facebook/bart-large-cnn | Meta / HF | **MIT** (vérifiée) | Aucune restriction connue |
| google/mt5-small | Google | **Apache-2.0** (vérifiée) | Aucune |
| google/mt5-base | Google | Apache-2.0 (même famille, vérifiée pour mT5) | Aucune |
| facebook/nllb-200-distilled-600M | Meta | **CC-BY-NC-4.0** (vérifiée) | **Non commercial** |
| facebook/mbart-large-50-many-to-many-mmt | Meta | Non vérifié | À vérifier avant usage |
| Helsinki-NLP/opus-mt-ar-fr | Helsinki-NLP | Non vérifié | Modèles OPUS souvent CC-BY-4.0, à confirmer |
| FacebookAI/xlm-roberta-base | Meta | Non vérifié | À vérifier |
| bert-base-multilingual-cased | Google | Non vérifié | À vérifier |
| CAMeL-Lab/bert-base-arabic-camelbert-msa | CAMeL Lab | **Apache-2.0** (vérifiée) | Aucune |
| aubmindlab/bert-base-arabertv02 | AUB MIND | Non vérifié | À vérifier |
| almanach/camembert-base | Inria | **MIT** (vérifiée) | Aucune |
| BAAI/bge-m3 | BAAI | **MIT** (vérifiée) | Aucune |
| intfloat/multilingual-e5-large | Microsoft | **MIT** (vérifiée) | Aucune |
| sentence-transformers/LaBSE | Google / SBERT | **Apache-2.0** (vérifiée) | Aucune |
| paraphrase-multilingual-MiniLM-L12-v2 | SBERT | **Apache-2.0** (vérifiée) | Aucune |
| openai/whisper-small | OpenAI | **Apache-2.0** (carte HF) / **MIT** (dépôt GitHub) | Contradiction à lever avant usage commercial |
| facebook/wav2vec2-xls-r-300m | Meta | **Apache-2.0** (vérifiée) | Aucune |
| MMS ASR / MMS-TTS | Meta | **CC-BY-NC-4.0** (vérifiée) | **Non commercial** |
| SpeechT5 | Microsoft | **MIT** (vérifiée) | Aucune |
| XTTS-v2 | Coqui | **CPML** (vérifiée) | **Non commercial** |
| Stanza | Stanford | **Apache-2.0** (vérifiée) | Aucune |
| UDPipe 2 | UFAL | Non vérifié | Modèles dépendants des treebanks |
| Trankit | U Oregon | Non vérifié | À vérifier |
| Benepar | Berkeley | Non vérifié | À vérifier |
| Docling | IBM | **MIT** (vérifiée) | Aucune |
| Granite-Docling-258M | IBM | **Apache-2.0** (vérifiée) | Aucune |
| LayoutLMv3 | Microsoft | **CC-BY-NC-SA-4.0** (vérifiée) | **Non commercial + ShareAlike** |
| Table Transformer | Microsoft | **MIT** (vérifiée), 28,8 M paramètres | Aucune |
| PaddleOCR | Baidu | **Apache-2.0** (vérifiée) | Aucune |
| Tesseract | Google/OSS | **Apache-2.0** (vérifiée) | Aucune |
| PyMuPDF | Artifex | **AGPL-3.0** ou commercial (vérifiée) | **Copyleft fort** |
| pypdf | communauté | Non vérifié ici (BSD-3 d'après la documentation usuelle) | À vérifier |
| pdfplumber | communauté | Non vérifié | À vérifier |

---

## 2. Groupes de licence pour la décision

| Groupe | Modèles | Conséquence |
|---|---|---|
| **Permissifs** (MIT / Apache-2.0) | BART-CNN, mT5, CAMeLBERT, CamemBERT, bge-m3, e5-large, LaBSE, MiniLM, XLS-R, SpeechT5, Stanza, Docling, Granite-Docling, Table Transformer, PaddleOCR, Tesseract | Utilisables en production et en académique |
| **Non commercial** | NLLB-600M, MMS ASR/TTS, XTTS-v2, LayoutLMv3 | Académique/démonstration seulement, sauf licence commerciale |
| **Copyleft** | PyMuPDF (AGPL-3.0) | À éviter si le code du projet n'est pas AGPL ; alternative pypdf/pdfplumber |
| **Non vérifiés** | mBART-50, opus-mt, XLM-R, mBERT, AraBERT, UDPipe, Trankit, Benepar, pypdf, pdfplumber | À vérifier avant tout usage final |

---

## 3. Provenance des datasets (rappel du Master Audit)

| Dataset | Provenance | Licence |
|---|---|---|
| UD English-EWT | Universal Dependencies | CC BY-SA 4.0 (vérifiée) |
| UD French-GSD | Universal Dependencies | CC BY-SA 4.0 (vérifiée) |
| UD Arabic-PADT | Prague Arabic Dependency Treebank | Termes PADT 1.0 (Non vérifié) |
| Autres datasets | Exports Hugging Face, dépôt d'origine inconnu | Non vérifié |

Aucune métadonnée Parquet ne contient le nom du dépôt source : la provenance exacte des datasets est **Non vérifié**.

---

## 4. Règles de prudence

1. Ne pas utiliser un modèle non commercial dans une application commerciale sans licence.
2. Ne pas embarquer PyMuPDF si le code doit rester fermé.
3. Vérifier les licences « Non vérifié » avant la phase de développement.
4. Citer les modèles utilisés (attribution) même sous MIT/Apache.
5. La licence du modèle ne dit rien de la licence des données d'entraînement originales : distinction à conserver.
