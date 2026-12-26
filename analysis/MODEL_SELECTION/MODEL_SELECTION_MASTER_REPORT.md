# MODEL_SELECTION_MASTER_REPORT
## PDF NLP Assistant — étude complète de sélection des modèles

**Date :** 12/12/2026
**Entrées :** `ANALYSIS/MASTER/` (10 livrables de l'audit) + matériel réel + recherche web sur les cartes modèles officielles.
**Règle :** aucun entraînement, aucun fine-tuning, aucun téléchargement de poids. Les performances non vérifiées ne sont jamais notées comme si elles l'étaient.

---

## 1. Contexte et principes

Le projet PDF NLP Assistant doit couvrir 11 tâches : summarization, translation, NER, classification, embeddings/retrieval, POS, dependency parsing, constituency parsing, ASR, TTS et traitement PDF/Document AI. Les données disponibles sont décrites dans `MASTER_PROJECT_AUDIT.md` : 22 datasets réels (27,620 Go), couvrant l'arabe, le français, l'anglais et la darija (speech seulement), avec des lacunes documentées (TTS, constituency, layout analysis, OCR annoté, summarization française, anglais natif en classification).

La sélection applique trois filtres :
1. **Compatibilité avec les données réellement présentes** (pas de modèle pour une tâche sans donnée d'évaluation).
2. **Ressources matérielles** (CPU 8 cœurs, 15,81 Go RAM, aucun GPU local, Colab envisageable).
3. **Deux usages distincts** : expériences académiques (toutes les techniques du cours) vs application finale (un modèle par fonction).

---

## 2. Environnement matériel (mesuré)

| Élément | Valeur |
|---|---|
| OS | Windows 11, AMD64 |
| CPU | Intel, 8 processeurs logiques |
| RAM | 15,81 Go (9,84 Go libres) |
| GPU | Aucun NVIDIA détecté |
| VRAM | 0 |
| Disque libre | 106,69 Go |
| Python | 3.12.10 |
| torch | 2.15.0+cpu |
| Bibliothèques présentes | sklearn 1.9.1, numpy 2.5.5, pandas 3.1.2, pyarrow 26.0.1, pypdf 7.3.1 |
| Bibliothèques absentes | transformers, datasets, sentence-transformers, stanza, spacy, gensim, OCR, Docling, whisper |

**Scénarios :** A) CPU local disponible ; B) GPU local indisponible ; C) Colab GPU (T4 16 Go / A100 40 Go) **Non vérifié**.

Détails : `MODEL_RESOURCE_REQUIREMENTS.md`.

---

## 3. Méthodologie

1. Lecture des 10 livrables MASTER et des rapports par tâche existants.
2. Inspection matérielle (script `inspect_environment.py`).
3. Recherche web ciblée sur les cartes modèles officielles : 25 sujets (BART, mT5, NLLB, mBART, bge-m3, e5, LaBSE, MiniLM, Whisper, XLS-R, XTTS, MMS-TTS, SpeechT5, LayoutLMv3, PyMuPDF, CAMeLBERT, AraBERT, CamemBERT, Stanza, UDPipe, Docling, Table Transformer, PaddleOCR, Tesseract, OPUS-MT).
4. Construction des matrices CSV (73 candidats, 74 item académiques, 16 modèles de production, 13 lignes de décision).
5. Scoring provisoire sur les critères vérifiables uniquement.

**Règle de scoring :** Performance 25 %, Qualité linguistique 20 %, Compatibilité dataset 20 %, Ressources 15 %, Licence/disponibilité 10 %, Intégration 10 %. Quand la performance n'a pas de preuve vérifiée, elle est retirée et le score est marqué **provisoire** (les 75 % restants renormalisés). Aucun score n'est une mesure locale.

---

## 4. Synthèse par tâche

### Task 01 — Summarization
- **Données :** XSum 226 711 (en), CNN/DailyMail 311 971 uniques (en), XL-Sum 46 897 (ar). Pas de français.
- **Candidats :** TF-IDF/TextRank/LSA (baselines), LSTM Seq2Seq, Seq2Seq+Attention, Transformer from scratch, BART-large-CNN (MIT, 0,4 B), mT5-small (Apache-2.0, 300 M), mT5-base (~580 M), mBART-50.
- **Choix :** BART-CNN pour l'anglais ; mT5-base fine-tuné sur XL-Sum pour l'arabe ; mT5-base zéro-shot en démonstration française.
- **Pourquoi :** BART est spécialisé résumé anglais ; mT5 est le seul multilingue avec tokenizer couvrant l'arabe et le français. mBART-50 est l'alternative multilingue.
- **Limites :** données d'actualité, pas administratives ; ROUGE non mesuré ; mT5-base non vérifié en taille exacte.

### Task 02 — Translation
- **Données :** MultiUN 2 077 305 paires (ar-en 1 084 348 ; ar-fr 992 957), FLORES-200 2 009 phrases × 204 langues (benchmark).
- **Candidats :** Seq2Seq LSTM/GRU, Transformer from scratch, NLLB-600M (CC-BY-NC), mBART-50 (license Non vérifiée), opus-mt-ar-fr (BLEU 43,5 publié, licence Non vérifiée).
- **Choix :** mBART-50 en production si licence validée ; opus-mt-ar-fr pour le CPU ; NLLB en comparaison académique.
- **Pourquoi :** mBART couvre ar/fr/en avec des codes vérifiés (`ar_AR`, `fr_XX`, `en_XX`) ; NLLB couvre 200 langues mais est non commercial ; opus-mt est léger et spécialisé.
- **Limites :** MultiUN incomplet (2 shards), 793 285 phrases arabes partagées entre les deux fichiers, FLORES non entraînable.

### Task 03 — NER
- **Données :** OpenNER 1.0 (8 fichiers, 822 796 tokens, 3 configs), ANERCorp 25 008, AdminSet 52 981, FrenchNER 1 427 194.
- **Candidats :** Regex, HMM, CRF, Bi-LSTM, Bi-LSTM-CRF, XLM-R-base, CAMeLBERT-MSA (Apache-2.0), Camembert-base (MIT), mBERT.
- **Choix :** XLM-R-base en production multilingue ; CAMeLBERT pour l'arabe ; CamemBERT pour le français.
- **Pourquoi :** un seul modèle multilingue évite trois pipelines ; les modèles par langue sont plus spécialisés mais triplent la maintenance.
- **Limites :** pas d'anglais natif abondant ; FrenchNER hétérogène ; alignement sous-token à gérer ; license XLM-R Non vérifiée.

### Task 04 — Classification
- **Données :** Multilingual 100 000 (100 langues, 25 champs de labels), Arabic News 28 000 (4 classes). Pas de Silent Witness.
- **Candidats :** NB, LR, SVM, RF, DT, TF-IDF, CNN, RNN, LSTM, GRU, CNN+LSTM, XLM-R, mBERT, CAMeLBERT, CamemBERT.
- **Choix :** XLM-R-base (GPU) ; SVM linéaire (CPU) ; modèles par langue en alternative.
- **Pourquoi :** XLM-R gère les 100 langues du dataset ; le SVM reste une baseline solide et rapide sur CPU.
- **Limites :** pas de classes administratives, pas d'anglais natif, pas de split officiel.

### Task 05 — Embeddings / Semantic Search
- **Données :** MIRACL 1 643 700 lignes (1 641 088 triplets uniques, 7 492 anchors), WikiMatrix 1 025 061 paires, STS17 1 000 paires.
- **Candidats :** TF-IDF, Word2Vec CBOW/SG, Negative Sampling, Hierarchical Softmax, GloVe, FastText, cosine, bge-m3 (MIT, 569 M, 1 024 dims), e5-large (MIT, 560 M), LaBSE (Apache-2.0, 109 langues), MiniLM (Apache-2.0, 118 M, 384 dims).
- **Choix :** bge-m3 sur GPU ; MiniLM sur CPU ; STS17 comme benchmark ; Word2Vec/GloVe/FastText pour les expériences académiques.
- **Pourquoi :** bge-m3 offre dense + sparse + ColBERT et 8 192 tokens ; MiniLM tient sur CPU ; MIRACL fournit les triplets.
- **Limites :** pas de splits MIRACL ; STS17 petit ; les modèles d'embedding ne sont pas interchangeables avec les corpus de texte brut.

### Task 06 — POS Tagging
- **Données :** 40 628 phrases, 937 407 tokens (ar 282 384 ; en 254 820 ; fr 400 203). UPOS complet partout ; XPOS absent en français.
- **Candidats :** HMM, CRF, Bi-LSTM-CRF, Stanza (Apache-2.0), UDPipe 2.
- **Choix :** Stanza en production ; Bi-LSTM-CRF en expérience.
- **Pourquoi :** Stanza fournit UPOS, XPOS et lemmes pour les trois langues sans entraînement.
- **Limites :** FEATS manquants (22,75 / 31,01 / 38,11 %) ; légère fuite inter-splits (EWT).

### Task 07 — Dependency Parsing
- **Données :** mêmes fichiers UD (SHA-256 identiques au POS ; ne pas compter deux fois).
- **Candidats :** transition-based, graph-based, Bi-LSTM parser, biaffine, Stanza, UDPipe, Trankit.
- **Choix :** Stanza en production ; biaffine en expérience.
- **Pourquoi :** Stanza est prêt à l'emploi ; le biaffine est l'état de l'art académique.
- **Limites :** French-GSD sans DEPS ; pas de constituency parsing.

### Task 08 — Constituency Parsing
- **Données :** aucune.
- **Candidats :** parser transition-based, parser neuronal, Benepar, Stanza constituency.
- **Choix :** Benepar en démonstration anglaise seulement ; entraînement impossible sans treebank.
- **Limites :** support ar/fr de Benepar Non vérifié.

### Task 09 — ASR
- **Données :** FLEURS 31,605 h (ar_eg 8,225 ; fr_fr 13,069 ; en_us 10,311), LibriSpeech 111,382 h (en), DVOICE 13,504 h (darija, avec fuite).
- **Candidats :** HMM-GMM, LSTM+CTC, Seq2Seq+Attention, Transformer ASR, Whisper-small (244 M), XLS-R-300m (Apache-2.0), MMS (CC-BY-NC).
- **Choix :** Whisper-small en production ; XLS-R fine-tuné en alternative permissive ; MMS pour la darija si le support est vérifié.
- **Pourquoi :** Whisper couvre 99 langues et existe en plusieurs tailles ; XLS-R est permissif ; MMS couvre 1000+ langues mais non commercial.
- **Limites :** arabe = égyptien ; darija Non vérifié ; DVOICE à re-splitter.

### Task 10 — TTS
- **Données :** aucune dataset TTS.
- **Candidats :** SpeechT5 (MIT, anglais), MMS-TTS (CC-BY-NC, 1000+), XTTS-v2 (CPML, 17 langues dont ar/fr/en).
- **Choix :** XTTS-v2 en démonstration non commerciale ; MMS-TTS en alternative.
- **Pourquoi :** XTTS couvre les trois langues cibles du TTS ; SpeechT5 est anglais seulement.
- **Limites :** pas d'entraînement possible ; ASR ≠ TTS ; licences non commerciales.

### Task 11 — PDF / Document AI / OCR
- **Données :** DocLayNet_extra (81 473 PDF + 81 471 JSON de cellules texte, sans catégories layout), GovDocs1 5 000 PDF, PubLayNet vide.
- **Candidats :** pypdf, pdfplumber, PyMuPDF (AGPL), Tesseract (Apache-2.0), EasyOCR, PaddleOCR (Apache-2.0), docTR, Docling (MIT), LayoutLMv3 (CC-BY-NC-SA), Donut, DiT, DocFormer, Table Transformer (MIT), TableFormer, PP-Structure.
- **Choix :** pypdf + pdfplumber ; Tesseract ; Docling + Table Transformer.
- **Pourquoi :** permissif, couvre ar/fr/en, pas de poids lourds obligatoires.
- **Limites :** pas d'annotations layout ; OCR non mesuré ; PyMuPDF AGPL.

---

## 5. Scores provisoires (extrait)

| Task | Candidat | Score /10 provisoire | Motif |
|---|---|---:|---|
| Embeddings | bge-m3 | 8,5 | MIT, 3 langues, 1 024 dims, 8 192 tokens, 569 M |
| Embeddings | e5-large | 8,3 | MIT, 560 M, multilingue |
| Summarization | BART-CNN | 8,0 | MIT, 400 M, spécialisé anglais |
| NER/Classification | XLM-R-base | 8,0 | un modèle pour 3 langues |
| Translation | NLLB-600M | 8,0 | 200 langues, mais non commercial |
| POS/Parsing | Stanza | 8,0 | Apache-2.0, prêt, 3 langues |
| ASR | Whisper-small | 8,0 | 244 M, 99 langues |
| TTS | XTTS-v2 | 7,0 | 17 langues, non commercial |
| PDF | Docling | 8,0 | MIT, layout + OCR |

Les scores détaillés de tous les candidats sont dans `MODEL_SELECTION_MATRIX.csv`.

---

## 6. Deux sélections

### A. Academic selection
Toutes les techniques obligatoires (74 item dans `ACADEMIC_MODELS_MATRIX.csv`) : baselines classiques, toutes les architectures DL, les composants neuronaux, les techniques de représentation, le preprocessing, le parsing et l'analyse linguistique. **Aucune n'est supprimée.**

### B. Production selection
16 modèles/outils dans `PRODUCTION_MODELS_MATRIX.csv` : bge-m3/MiniLM, XLM-R, Stanza, Whisper-small, XTTS-v2, BART-CNN, mT5-base, mBART-50, Docling, Table Transformer, Tesseract, PaddleOCR, pypdf, pdfplumber.

---

## 7. Architecture globale

Voir `MODEL_ARCHITECTURE_DESIGN.md`. En bref : PDF → extraction/OCR → nettoyage → détection de langue → routeur → modules NLP → speech → export PDF. Chaque module expose la même interface JSON et peut être remplacé (baseline ↔ pré-entraîné).

---

## 8. Limites de l'étude

1. Aucune performance mesurée localement (interdit dans cette phase).
2. Plusieurs paramètres et licences Non vérifiés.
3. Pas de GPU local : les recommandations de fine-tuning reposent sur Colab, Non vérifié.
4. Les datasets ne sont pas des documents administratifs PDF : la validité externe reste à démontrer.
5. Le support darija des modèles ASR/TTS est Non vérifié.
6. Aucun modèle n'a été téléchargé : la disponibilité réelle des checkpoints sera confirmée à l'installation.

---

## 9. Réponses finales

1. **Meilleur modèle par Task :** BART-CNN (summary en), mT5-base (summary ar), NLLB-600M (translation, couverture) / mBART-50 (licence), XLM-R-base (NER/classification), bge-m3 (embeddings GPU) / MiniLM (CPU), Stanza (POS/parsing), Benepar (constituency démo), Whisper-small (ASR), XTTS-v2 (TTS démo), Docling + Table Transformer + Tesseract (PDF).
2. **Expériences du cours :** toutes les baselines et architectures de la sélection académique.
3. **Application finale :** la sélection production.
4. **Matériel :** inférence ≤ 600 M en CPU ; fine-tuning sur Colab T4 (Non vérifié).
5. **Modèles couvrant ar/fr/en :** bge-m3, e5-large, mBART-50, NLLB-600M, XLM-R-base, Whisper, Stanza, XTTS-v2.
6. **Techniques purement algorithmiques :** regex, règles, TF-IDF, BoW, n-grams, Word2Vec/GloVe/FastText, cosine, HMM/CRF, one-hot, composants.
7. **Techniques nécessitant des données supplémentaires :** TTS, constituency, layout analysis, OCR annoté, classification administrative, summarization française, anglais natif en classification, MSA en ASR.
8. **Architectures avec pré-entraînement :** Transformers, BERT, GPT, T5, Whisper/MMS/XTTS, Docling/LayoutLMv3/Table Transformer, bge-m3/e5.
9. **Limitations :** pas de GPU ; licences Non vérifiées ; performances non mesurées ; lacunes de données.
10. **Model Selection terminé ?** **Oui, avec limitations documentées** : prêt pour la phase d'expérimentation et d'implémentation après validation.
