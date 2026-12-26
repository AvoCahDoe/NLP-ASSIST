# ACADEMIC_EXPERIMENTS_MAPPING
## PDF NLP Assistant — mapping de toutes les techniques du cours vers les modules

**Date :** 12/12/2026 — **Phase :** 06 (conception)
**Source de la liste :** `ANALYSIS/MASTER/MASTER_COURSE_COVERAGE_MATRIX.csv` — **86 techniques**, aucune supprimée.
**Matrice détaillée (86 lignes, 8 colonnes) :** `ACADEMIC_EXPERIMENTS_MAPPING.csv`

---

## 1. Deux niveaux strictement indépendants

| | **A. Expériences académiques** | **B. Pipeline de production** |
|---|---|---|
| But | démontrer et comparer les techniques du cours | servir l'utilisateur |
| Périmètre | **toutes** les techniques, y compris les moins performantes | un modèle par fonction |
| Exécution | notebooks / scripts, hors API | API + UI |
| Données | datasets locaux (UD, OpenNER, XSum…) | PDF de l'utilisateur |
| Métriques | accuracy, F1, UAS/LAS, BLEU, ROUGE, WER | latence, taux de succès, couverture |
| Contrainte | reproductibilité (graines, splits figés) | robustesse, mémoire, licence |
| Ce qui est interdit | supprimer une technique | utiliser une technique non justifiée |

**Règle de non-contamination :** un résultat académique (ex. Bi-LSTM-CRF à 82 % de F1) **n'est jamais** présenté comme la performance du pipeline de production, et inversement. Les deux vivent dans des tables différentes.

---

## 2. Matrice complète (86 techniques)

Colonnes : **Technique · Module · Dataset · Modèle expérimental · Modèle production · Évaluation**.

### 2.1 Chapitre 1 — NLP Fundamentals (17)

| Technique | Module | Dataset | Expérimental | Production | Évaluation |
|---|---|---|---|---|---|
| NLU | M05+M06 | UD, OpenNER, Arabic News | POS+NER+parsing+classification | XLM-R + Stanza | Accuracy/F1/UAS-LAS |
| NLG | M08+M09+M11 | XSum, CNN, XL-Sum, MultiUN | Seq2Seq+attention | BART-CNN, mT5-base | ROUGE/BLEU/chrF |
| Statistical NLP | M04-M06 | tous corpus | n-grams, HMM, CRF | outils internes | Perplexité/F1 |
| N-Grams | M04+M06 | tous corpus | 1-gram à 5-gram | TF-IDF n-grams | Perplexité/accuracy |
| Hidden Markov Models | M05 | UD POS gold | HMM supervisé | Stanza | Accuracy POS |
| Machine Translation | M09 | MultiUN, FLORES | Seq2Seq, Transformer from scratch | NLLB-600M, mBART-50 | BLEU/chrF/COMET |
| Text Summarization | M08 | XSum, CNN, XL-Sum | LSTM Seq2Seq+attn, TextRank, LSA | BART-CNN, mT5-base | ROUGE-1/2/L |
| Information Extraction | M05 | OpenNER, ANERCorp, AdminSet, FrenchNER | CRF, Bi-LSTM-CRF | CAMeLBERT, CamemBERT, XLM-R | F1 strict |
| Phonetics | M10.A | FLEURS, LibriSpeech | analyse spectrale | Whisper-small | WER + qualitatif |
| Phonology | M10.A | DVOICE, FLEURS ar_eg | variantes dialectales | Whisper/MMS | Qualitatif |
| Morphology | M05 | UD ×3 | CRF sur FEATS | Stanza | F1 par trait |
| Syntax | M05 | UD ×3 | transition-based, biaffine | Stanza | UAS/LAS |
| Semantics | M07 | STS17, MIRACL, WikiMatrix | TF-IDF cosine, moy. Word2Vec | bge-m3, MiniLM | Spearman/Recall@k |
| Pragmatics | M06 | **aucun** | étude théorique | aucun | **Non évaluable** |
| Discourse Analysis | M08 | XSum/CNN | RST/coref non annoté | résumé hiérarchique | Qualitatif |
| Speech Recognition | M10.A | FLEURS, LibriSpeech, DVOICE | HMM-GMM, LSTM+CTC | Whisper-small | WER/CER |
| Speech Synthesis | M10.B | **aucun** | règles phonologiques | XTTS-v2 (démo) | **MOS humain seul** |

### 2.2 Chapitre 2 — Preprocessing (14)

| Technique | Module | Dataset | Expérimental | Production | Évaluation |
|---|---|---|---|---|---|
| Word Tokenization | M04 | UD CoNLL-U | regex, spaCy, Stanza | Stanza/spaCy | F1 frontières |
| Sentence Tokenization | M04 | UD sentences | regex + abréviations | spaCy/Stanza | F1 frontières |
| Normalization | M04 | tous | NFC, alef/hamza, tatweel | outil interne | Taux U+FFFD |
| Case Folding | M04 | fr/en | `lower()` dérivé | outil interne | Impact accuracy |
| Punctuation Removal | M04 | tous | regex | outil interne | Impact accuracy |
| Abbreviation Normalization | M04 | AdminSet, GovDocs1 | dictionnaires | outil interne | Taux résolution |
| Number Normalization | M04 | MultiUN, XL-Sum | regex + unicodedata | outil interne | Taux conversion |
| Emoji Processing | M04 | corpus texte | regex Unicode | outil interne | Comptage |
| Stopword Removal | M04 | listes ar/fr/en | NLTK + listes | **désactivé par défaut** | Impact accuracy |
| Porter Stemmer | M04 | anglais | NLTK Porter | NLTK | Accuracy |
| Snowball Stemmer | M04 | fr/en | NLTK Snowball | NLTK | Accuracy |
| Lancaster Stemmer | M04 | anglais | NLTK Lancaster | NLTK | Accuracy |
| Lemmatization | M04 | UD lemmas | Stanza | Stanza | Accuracy lemmes |
| WordNet Lemmatizer | M04 | anglais + WordNet | NLTK | NLTK | Accuracy |

### 2.3 Chapitre 2 — Linguistic Analysis (8)

| Technique | Module | Dataset | Expérimental | Production | Évaluation |
|---|---|---|---|---|---|
| POS Tagging | M05 | UD ×3 | HMM, CRF, Bi-LSTM-CRF | Stanza | Accuracy + F1 |
| NER | M05 | OpenNER, ANERCorp, AdminSet, FrenchNER | CRF, Bi-LSTM-CRF | CAMeLBERT/CamemBERT/XLM-R | F1 strict |
| Rule-based Matching | M05 | aucun requis | regex administratifs | regex | Précision manuelle |
| spaCy Matcher | M05 | aucun requis | spaCy Matcher | spaCy | Nb de matches |
| PhraseMatcher | M05 | aucun requis | spaCy PhraseMatcher | spaCy | Nb de matches |
| DependencyMatcher | M05 | UD gold | spaCy (fr/en) | spaCy + conversion Stanza | Précision manuelle |
| Dependency Parsing | M05 | UD ×3 | transition, graph, biaffine | Stanza | UAS/LAS |
| Constituency Parsing | M05 | **aucun treebank** | parser (théorie) | Benepar (démo EN) | **Non évaluable** |

### 2.4 Chapitre 3 — Text Representation (15)

| Technique | Module | Dataset | Expérimental | Production | Évaluation |
|---|---|---|---|---|---|
| One-Hot Encoding | M07 | tout texte | CountVectorizer binaire | non utilisé | Démonstration |
| Bag of Words | M06+M07 | Arabic News, Multilingual | BoW + SVM | TF-IDF + SVM | Accuracy/F1 |
| Unigram | M04+M06 | tous | 1-gram | TF-IDF | Perplexité/F1 |
| Bigram | M06 | tous | 2-gram | TF-IDF | F1 |
| Trigram | M06 | tous | 3-gram | TF-IDF | F1 |
| N-Grams (TF-IDF) | M06+M07 | tous | ngram_range | TF-IDF | F1/recall@k |
| TF-IDF | M06+M07 | Arabic News, Multilingual, MIRACL | TfidfVectorizer | TF-IDF | F1/recall@k |
| Word2Vec | M07 | texte brut | gensim | bge-m3 | Similarité |
| CBOW | M07 | texte brut | `sg=0` | bge-m3 | Analogies |
| Skip-Gram | M07 | texte brut | `sg=1` | bge-m3 | Analogies |
| Negative Sampling | M07 | texte + négatifs MIRACL | `negative=5` | non utilisé | Comparaison |
| Hierarchical Softmax | M07 | texte brut | `hs=1` | non utilisé | Vitesse/qualité |
| GloVe | M07 | texte brut | gensim GloVe | bge-m3 | Similarité |
| FastText | M07 | texte brut | gensim FastText | bge-m3 | Similarité/OOV |
| Cosine Similarity | M07 | STS17, MIRACL | sklearn | Chroma cosine | Spearman/recall |

### 2.5 Chapitre ML (9)

| Technique | Module | Dataset | Expérimental | Production | Évaluation |
|---|---|---|---|---|---|
| Rule-based NLP | M05+M11 | aucun requis | règles métier | règles | Précision manuelle |
| Regex | M01+M05 | aucun requis | `re` | `re` | Tests unitaires |
| N-Gram Language Models | M04 | tous | NLTK LM / KenLM | non utilisé | Perplexité |
| Hidden Markov Models | M05 | UD POS | hmmlearn | Stanza | Accuracy |
| Conditional Random Fields | M05 | OpenNER, UD | sklearn-crfsuite | Bi-LSTM-CRF | F1 |
| TF-IDF | M06 | Arabic News, Multilingual | TfidfVectorizer | TF-IDF | F1 |
| Cosine Similarity | M07 | STS17, MIRACL | sklearn | Chroma | Spearman/recall |
| Classification Models | M06 | Arabic News, Multilingual | NB, LR, SVM, RF, DT | SVM linéaire / XLM-R | Accuracy/macro-F1 |
| Sequence Labeling | M05 | UD, OpenNER | CRF, Bi-LSTM-CRF | Stanza/XLM-R | F1 |

### 2.6 Chapitre 4 — Deep Learning (12)

| Technique | Module | Dataset | Expérimental | Production | Évaluation |
|---|---|---|---|---|---|
| CNN | M06 | Arabic News | CNN 1D PyTorch | XLM-R | Macro-F1 |
| RNN | M05+M06 | UD, NER | RNN simple | XLM-R | F1 |
| LSTM | M05+M06+M08 | UD, OpenNER, XSum | LSTM | Stanza/BART | F1/ROUGE |
| GRU | M05+M06 | UD, OpenNER | GRU | Stanza | F1 |
| Seq2Seq | M08+M09 | MultiUN, XSum, XL-Sum | Seq2Seq PyTorch | NLLB/mT5 | BLEU/ROUGE |
| Encoder-Decoder | M08+M09 | idem | Encoder-Decoder | idem | BLEU/ROUGE |
| Attention | M08+M09 | idem | Bahdanau/Luong | transformers | BLEU/ROUGE |
| Bi-LSTM | M05 | UD, OpenNER | Bi-LSTM | Stanza | F1 |
| CRF (couche) | M05 | UD, OpenNER | couche CRF | Stanza | F1 |
| Bi-LSTM-CRF | M05 | UD, OpenNER | Bi-LSTM-CRF | CAMeLBERT/XLM-R | F1 |
| Transformers | M05-M09 | tous supervisés | fine-tuning BERT/XLM-R | XLM-R | F1/ROUGE/BLEU |
| CNN + LSTM | M06 | Arabic News | CNN+LSTM | XLM-R | Macro-F1 |

### 2.7 Chapitre 4 — Transformers (3)

| Technique | Module | Dataset | Expérimental | Production | Évaluation |
|---|---|---|---|---|---|
| BERT | M05+M06 | UD, OpenNER, classification | mBERT/CAMeLBERT | CAMeLBERT/CamemBERT | F1 |
| GPT | M08 | XSum, XL-Sum | zéro-shot | non retenu | ROUGE zéro-shot |
| T5 | M08+M09 | XSum, XL-Sum, MultiUN | fine-tuning mT5 | mT5-base | ROUGE/BLEU |

### 2.8 Chapitre 4 — Components (8)

| Technique | Module | Dataset | Expérimental | Production | Évaluation |
|---|---|---|---|---|---|
| Embedding Layer | tous DL | tous | `nn.Embedding` | poids pré-entraînés | Loss |
| Convolution | M06 | Arabic News | Conv1d | non applicable | Macro-F1 |
| Feature Maps | M06 | Arabic News | Conv multi-filtres | non applicable | Qualitatif |
| Max Pooling | M06 | Arabic News | MaxPool1d | non applicable | Macro-F1 |
| Dropout | tous DL | aucun requis | p=0.3/0.5 | non applicable | Courbes train/val |
| Dense Layers | tous DL | aucun requis | `nn.Linear` | non applicable | — |
| Softmax | M05+M06 | UD, Arabic News | softmax | softmax | F1 |
| Sigmoid | M06 | Multilingual (partiel) | sigmoid multi-label | non retenu | F1 micro/macro |

**Total : 17 + 14 + 8 + 15 + 9 + 12 + 3 + 8 = 86.** Aucune technique supprimée.

---

## 3. Rollup : 86 techniques → 11 modules

| Module | Nb de techniques | Rôle dans le cours |
|---|---:|---|
| M01 Ingestion | 2 | Regex, validation |
| M02 Extraction/OCR | 0 (support) | fournit le texte |
| M03 Layout | 0 (support) | fournit la structure |
| M04 Preprocessing | 16 | tokenisation, normalisation, stemming, lemmatisation |
| M05 Linguistique | 17 | POS, NER, parsing, matchers, morphologie |
| M06 Classification | 13 | BoW, TF-IDF, NB/LR/SVM/RF/DT, CNN, RNN, LSTM, GRU, CNN+LSTM, sigmoid |
| M07 Embeddings | 15 | one-hot, n-grams, Word2Vec, GloVe, FastText, cosine |
| M08 Summarization | 6 | TF-IDF, TextRank, LSA, LSTM, Seq2Seq, attention |
| M09 Translation | 3 | Seq2Seq, encoder-decoder, attention, Transformer |
| M10 Speech | 2 | ASR, TTS |
| M11 Export | 0 (support) | restitue |

Les modules M02/M03/M11 ne portent pas de technique évaluable isolément : ils sont des **fournisseurs de données** pour les expériences. C'est une constatation, pas une omission.

---

## 4. Protocoles d'expérience (par tâche)

Chaque protocole fige : dataset, split, prétraitement, métrique, modèle, graine. **Sans split figé, aucun score n'est comparable.**

### 4.1 POS (M05)
- **Données** : UD Arabic-PADT (7 664 phr / 282 384 tok), English-EWT (16 622 / 254 820), French-GSD (16 342 / 400 203).
- **Split** : officiel train/dev/test.
- **Modèles** : HMM → CRF → Bi-LSTM → Bi-LSTM-CRF → Stanza (référence).
- **Métrique** : accuracy + F1 par UPOS. **XPOS non évaluable en français** (100 % `_`).
- **Piège** : EWT a 39/29/53 phrases partagées entre splits → déduplication avant test.
- **Hypothèse** : Bi-LSTM-CRF > CRF > HMM ; Stanza supérieur mais non entraîné sur nos splits.

### 4.2 NER (M05)
- **Données** : OpenNER arabe 73 853 tok ; ANERCorp 25 008 ; AdminSet 52 981 ; FrenchNER 1 427 194 ; OpenNER anglais 229 676.
- **Split** : maison stratifié 70/15/15 (aucun split officiel) pour AdminSet/FrenchNER ; officiel pour OpenNER.
- **Modèles** : regex → CRF → Bi-LSTM-CRF → CAMeLBERT/CamemBERT/XLM-R.
- **Métrique** : F1 strict par type (PER, LOC, ORG, MISC).
- **Piège** : FrenchNER agrège 3 sources hétérogènes (multinerd/wikiner/multiconer) → évaluer par source, pas seulement en agrégé.
- **Piège** : OpenNER `(1)` contient du roumain en train/test → ne pas l'inclure dans un total arabe/anglais.

### 4.3 Classification (M06)
- **Données** : Arabic News 28 000 (4 classes × 7 000) ; Multilingual 100 000 (100 langues × 1 000).
- **Split** : maison stratifié 70/15/15, graine 42, **figé dans un fichier de splits versionné**.
- **Modèles** : NB, LR, SVM, RF, DT, CNN, LSTM, GRU, CNN+LSTM, XLM-R.
- **Métrique** : accuracy, macro-F1, matrice de confusion.
- **Piège** : 213 titres et 41 contenus dupliqués dans Arabic News → déduplication avant split (sinon fuite).
- **Piège** : Multilingual n'a **aucun** `eng_*` → ne pas prétendre à une classification anglaise native.

### 4.4 Embeddings / Retrieval (M07)
- **Données** : MIRACL 1 641 088 triplets uniques (7 492 anchors), WikiMatrix 1 025 061 paires, STS17 1 000 paires.
- **Split** : MIRACL sans split officiel → split par **anchor**, jamais par ligne (sinon le même anchor apparaît en train et en test).
- **Modèles** : TF-IDF → Word2Vec (CBOW/SG) → GloVe → FastText → MiniLM → bge-m3 → e5 → LaBSE.
- **Métrique** : Recall@10, nDCG@10, MRR (MIRACL) ; Spearman (STS17).
- **Piège** : 2 612 lignes dupliquées dans MIRACL ; 7 492 anchors seulement → un « 1,6 M » est trompeur.

### 4.5 Summarization (M08)
- **Données** : XSum 226 711 ; CNN/DM **311 971 uniques** (pas 407 675) ; XL-Sum 46 897.
- **Split** : officiel.
- **Modèles** : TF-IDF → TextRank → LSA → LSTM Seq2Seq → BART-CNN / mT5-base.
- **Métrique** : ROUGE-1/2/L (+ BERTScore si le modèle est disponible).
- **Piège** : exclure le shard CNN `(1)` (SHA-256 identique, 95 704 doublons).
- **Aucune expérience française** : il n'existe pas de dataset FR.

### 4.6 Translation (M09)
- **Données** : MultiUN ar-en 1 084 348 + ar-fr 992 957 ; FLORES dev 997 / devtest 1 012 (évaluation seule).
- **Split** : MultiUN sans split officiel → split par **phrase source arabe**, pas par paire (793 285 phrases arabes communes aux deux configs).
- **Modèles** : Seq2Seq LSTM → Transformer from scratch → mBART-50 → NLLB-600M.
- **Métrique** : BLEU, chrF, COMET sur FLORES devtest.
- **Piège** : 153 486 et 145 840 doublons arabes internes.
- **Limite** : fr↔en n'a **aucune** donnée d'entraînement locale.

### 4.7 ASR (M10.A)
- **Données** : FLEURS 31,605 h (ar_eg 8,225 / fr_fr 13,069 / en_us 10,311) ; LibriSpeech 111,382 h ; DVOICE 13,504 h.
- **Split** : officiel FLEURS/LibriSpeech ; **DVOICE re-splitté par clip de base** (fuite mesurée 1 382/1 376/974).
- **Modèles** : HMM-GMM → LSTM+CTC → Seq2Seq+attention → Whisper-small (référence).
- **Métrique** : WER, CER.
- **Piège** : `ar_eg` = arabe **égyptien**, pas MSA, pas darija. Ne jamais écrire « arabe » sans qualifier.

### 4.8 TTS (M10.B)
- **Données** : **aucune**. 
- **Conclusion** : pas d'expérience d'entraînement possible. Seule une démonstration d'inférence zéro-shot (XTTS-v2) est honnête, avec licence non commerciale affichée.
- **Métrique** : MOS humain (non automatisable).

### 4.9 Constituency (M05)
- **Données** : **aucune** (aucun treebank syntagmatique ; UD = dépendances).
- **Conclusion** : théorie + démonstration Benepar en anglais, licence **Non vérifiée**, support ar/fr **Non vérifié**.

### 4.10 PDF / Document AI (M02/M03)
- **Données** : DocLayNet_extra 81 473 PDF (sans catégories de layout) ; GovDocs1 5 000 PDF.
- **Conclusion** : extraction et OCR **évaluables qualitativement** ; layout supervisé **non entraînable** ; OCR **CER non calculable** (pas de vérité terrain).

---

## 5. Format imposé d'une fiche d'expérience

Chaque expérience produit un artefact :

```json
{
  "experiment_id": "ner_camelbert_msa_v1",
  "technique": "CAMeLBERT-MSA fine-tune",
  "module": "M05",
  "dataset": {"name": "OpenNER-ar", "n_train": 0, "n_dev": 0, "n_test": 0, "split_hash": "…"},
  "model": {"id": "camelbert-msa", "params": null, "device": "cuda"},
  "hyperparameters": {"lr": 2e-5, "batch": 16, "epochs": 3, "seed": 42},
  "metrics": {"f1_micro": null, "f1_macro": null, "per_type": {}},
  "baseline_comparison": {"crf_f1": null, "bilstm_crf_f1": null},
  "runtime": {"train_s": null, "infer_ms_per_sent": null},
  "environment": {"python": "3.12.10", "torch": "2.15.0", "device": "cuda"},
  "discussion": "…",
  "limitations": ["…"]
}
```

**Tant que `metrics` contient `null`, aucun chiffre n'est publié.** C'est la garantie anti-fabrication.

---

## 6. Traçabilité vers les livrables précédents

| Livrable | Lien |
|---|---|
| `ANALYSIS/MASTER/MASTER_COURSE_COVERAGE_MATRIX.csv` | liste source des 86 techniques |
| `ANALYSIS/MODEL_SELECTION/ACADEMIC_MODELS_MATRIX.csv` | 74 items (regroupements : Unigram/Bigram/Trigram/N-Grams sur une ligne) |
| `ANALYSIS/MODEL_SELECTION/FINAL_MODEL_DECISION_MATRIX.csv` | décision par tâche |
| `ANALYSIS/ARCHITECTURE/ACADEMIC_EXPERIMENTS_MAPPING.csv` | **86 lignes**, mapping complet |

**Écart assumé et expliqué** : 74 lignes dans la matrice de sélection (regroupements de variantes) vs 86 techniques dans la couverture du cours. Le présent mapping rétablit les 86 lignes individuellement — c'est la référence pour la soutenance.

---

## 7. Ce qui reste impossible avec les données actuelles

| Technique | Raison | Statut conservé |
|---|---|---|
| Speech Synthesis (entraînement) | aucun corpus TTS | démonstration uniquement |
| Constituency Parsing (entraînement) | aucun treebank syntagmatique | démonstration EN |
| Layout analysis supervisé | pas de catégories dans DocLayNet local | inférence seulement |
| OCR supervisé / CER | pas de paires image→texte | mesure impossible |
| Summarization française | aucun dataset FR | extractif + zéro-shot signalé |
| Classification anglaise native | pas de colonne `eng_*` | non revendiquée |
| ASR arabe MSA | FLEURS = `ar_eg` seulement | non revendiquée |
| Pragmatics | aucune annotation | étude théorique |
