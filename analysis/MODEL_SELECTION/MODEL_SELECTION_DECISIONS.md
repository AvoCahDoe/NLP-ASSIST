# MODEL_SELECTION_DECISIONS
## PDF NLP Assistant — décisions finales et justifications

**Date :** 12/12/2026
**Rappel :** aucune performance n'a été mesurée localement. Les scores /10 sont **provisoires** et excluent la composante performance quand elle n'est pas vérifiée.

---

## 1. Deux sélections distinctes

### A. Academic Model Selection (pour les expériences du cours)
Toutes les techniques du programme restent incluses, même les moins performantes :
- Baselines : TF-IDF, TextRank, LSA, Naive Bayes, Logistic Regression, SVM, Random Forest, Decision Tree, HMM, CRF, n-grams.
- Deep Learning : CNN, RNN, LSTM, GRU, Seq2Seq, Encoder-Decoder, Attention, Bi-LSTM, CRF, Bi-LSTM-CRF, Transformer, CNN+LSTM.
- Transformers pré-entraînés : BERT, GPT, T5 (en fine-tuning uniquement).
- Speech : HMM-GMM, LSTM+CTC, Seq2Seq+Attention, CTC, Transformer ASR.
- Parsing : transition-based, graph-based, biaffine.
- Représentations : One-Hot, BoW, n-grams, TF-IDF, Word2Vec CBOW/Skip-Gram, Negative Sampling, Hierarchical Softmax, GloVe, FastText, cosine.

### B. Production Model Selection (pour l'application)
Un seul modèle par fonction, choisi pour la qualité, la licence, la latence et la taille :
- Embeddings : **bge-m3** (GPU) / **MiniLM** (CPU).
- NER/Classification : **XLM-R-base** (multilingue) avec alternatives CAMeLBERT/CamemBERT.
- POS/Parsing : **Stanza** (prêt à l'emploi, Apache-2.0).
- ASR : **Whisper-small** ; Darija : MMS si vérifié.
- TTS : **XTTS-v2** en démonstration (non commercial).
- Extraction PDF : **pypdf + pdfplumber** ; OCR **Tesseract** ; structure **Docling** + **Table Transformer**.
- Summarization : **BART-CNN** (en), **mT5-base** fine-tuné (ar).
- Translation : **mBART-50** (licence à vérifier) ; **NLLB-600M** en comparaison académique.

---

## 2. Décisions par tâche, avec justification

### Task 01 — Summarization
| Rôle | Choix | Justification |
|---|---|---|
| Academic baseline | TF-IDF, TextRank, LSA | Extractifs, sans entraînement, reproducibles |
| DL model | LSTM Seq2Seq + Attention | Montre la génération avec attention |
| Pretrained | BART-large-CNN (en), mT5-base (ar/fr) | BART excellent en anglais ; mT5 couvre l'arabe et le français |
| Production | BART-CNN (en), mT5-base fine-tuné (ar) | Qualité/langue |
| Alternative | mBART-50 | Multilingue |

**Limite :** pas de dataset français supervisé → démonstration zéro-shot seulement. Les corpus sont des actualités, pas des PDF administratifs.

### Task 02 — Translation
| Rôle | Choix | Justification |
|---|---|---|
| Academic baseline | Seq2Seq LSTM/GRU + Attention | Classique du cours |
| DL model | Transformer from scratch | Montre l'architecture |
| Pretrained | NLLB-600M, mBART-50 | 200 vs 50 langues |
| Production | mBART-50 (si licence vérifiée) ; opus-mt ar-fr pour CPU | Équilibre langue/licence/légèreté |
| Alternative | NLLB-600M | Meilleure couverture mais CC-BY-NC |

**Limite :** MultiUN n'a que 2 shards ; FLORES = évaluation seulement. Les 6 directions dépendent des paires disponibles : ar↔fr et ar↔en en entraînement, fr↔en en évaluation FLORES.

### Task 03 — NER
| Rôle | Choix | Justification |
|---|---|---|
| Academic baseline | Regex, CRF | Interprétable |
| DL model | Bi-LSTM-CRF | Standard séquence |
| Pretrained arabe | CAMeLBERT-MSA (Apache-2.0) | Langue cible, licence claire |
| Pretrained français | Camembert-base (MIT) | Langue cible, licence claire |
| Pretrained multilingue | XLM-R-base | Un modèle pour 3 langues |
| Production | XLM-R-base, ou modèle par langue | Polyvalence |

**Limite :** pas de NER anglais natif abondant ; FrenchNER hétérogène ; alignement sous-token → label sur le premier sous-token.

### Task 04 — Classification
| Rôle | Choix | Justification |
|---|---|---|
| Academic baseline | Naive Bayes, Logistic Regression, SVM, RF, DT, TF-IDF | Couvre tout le cours |
| DL model | CNN, LSTM, GRU, RNN, CNN+LSTM | Couvre tout le cours |
| Pretrained | XLM-R-base, mBERT, CAMeLBERT, CamemBERT | Multilingue + langues |
| Production | XLM-R-base (GPU) ; SVM linéaire (CPU) | Meilleur compromis |

**Limite :** pas de classes administratives (facture/contrat/formulaire) démontrées ; pas d'anglais natif ; pas de split officiel.

### Task 05 — Embeddings / Semantic Search
| Rôle | Choix | Justification |
|---|---|---|
| Academic baseline | TF-IDF + cosine, Word2Vec CBOW/SG, GloVe, FastText | Couvre le cours |
| Pretrained | bge-m3, e5-large, LaBSE, MiniLM | Multilingues |
| Production | bge-m3 (GPU), MiniLM (CPU) | Qualité vs ressources |
| Benchmark | STS17 | Seul benchmark de similarité présent |

**Limite :** MIRACL n'a pas de splits officiels ; STS17 = 1 000 paires seulement ; les 1 643 700 lignes MIRACL ne sont que 1 641 088 triplets uniques et 7 492 anchors.

### Task 06 — POS Tagging
| Rôle | Choix | Justification |
|---|---|---|
| Academic baseline | HMM, CRF | Classique |
| DL model | Bi-LSTM-CRF | Standard |
| Pretrained | Stanza, UDPipe 2 | Pipelines UD prêts |
| Production | Stanza | Apache-2.0, 3 langues |
| Alternative | XLM-R token classification | Meilleure précision potentielle |

**Limite :** French-GSD n'a pas de XPOS.

### Task 07 — Dependency Parsing
| Rôle | Choix | Justification |
|---|---|---|
| Academic baseline | Transition-based, graph-based | Cours |
| DL model | Biaffine parser | État de l'art académique |
| Pretrained | Stanza, UDPipe 2, Trankit | Prêts |
| Production | Stanza | Licence claire |

**Limite :** pas de constituency parsing (aucun treebank).

### Task 08 — Constituency Parsing
| Rôle | Choix | Justification |
|---|---|---|
| Academic | Parser transition-based | Théorie |
| Pretrained | Benepar | Démonstration anglaise |
| Production | Benepar (démo) | Seul checkpoint pertinent |
| Formation supervisée | Impossible sans treebank | – |

**Limite :** aucun treebank syntagmatique local ; Benepar est principalement anglais (Non vérifié pour ar/fr).

### Task 09 — ASR
| Rôle | Choix | Justification |
|---|---|---|
| Academic baseline | HMM-GMM, LSTM+CTC | Cours |
| DL model | Seq2Seq + Attention, Transformer ASR | Cours |
| Pretrained | Whisper-small, XLS-R-300m, MMS | Multilingue |
| Production | Whisper-small ; MMS pour darija si vérifié | 99 langues |
| Alternative | XLS-R fine-tuné | Apache-2.0 |

**Limite :** FLEURS `ar_eg` = arabe égyptien ; Darija = DVOICE seulement et support Whisper/MMS Non vérifié.

### Task 10 — TTS
| Rôle | Choix | Justification |
|---|---|---|
| Academic | Règles phonologiques | Théorie |
| Pretrained | XTTS-v2, MMS-TTS, SpeechT5 | 17 / 1000+ / anglais |
| Production | XTTS-v2 (démo non commerciale) | Meilleure couverture ar/fr/en |
| Formation | Impossible sans dataset TTS | – |

**Limite :** pas de dataset TTS ; SpeechT5 = anglais ; MMS et XTTS non commerciaux.

### Task 11 — PDF / Document AI / OCR
| Rôle | Choix | Justification |
|---|---|---|
| Extraction | pypdf, pdfplumber, PyMuPDF | pypdf léger, PyMuPDF rapide mais AGPL |
| OCR | Tesseract, PaddleOCR | Apache-2.0 ; ar/fr/en |
| Document AI | Docling, LayoutLMv3, Donut, DiT, DocFormer | Docling = pipeline, LayoutLMv3 = modèle |
| Tables | Table Transformer, TableFormer, PP-Structure | MIT/Apache |

**Limite :** pas d'annotations de layout ; DocLayNet_extra ne contient que des cellules texte ; Donut/DiT/DocFormer présents en théorie seulement (Non vérifié pour les poids).

---

## 3. Réponses finales

1. **Meilleur modèle par Task ?**
   - Summarization : BART-CNN (en), mT5-base (ar).
   - Translation : NLLB-600M pour la couverture, mBART-50 pour la licence.
   - NER : XLM-R-base (multilingue), CAMeLBERT (ar), CamemBERT (fr).
   - Classification : XLM-R-base.
   - Embeddings : bge-m3 (GPU), MiniLM (CPU).
   - POS/Parsing : Stanza.
   - Constituency : Benepar (démo).
   - ASR : Whisper-small.
   - TTS : XTTS-v2 (démo).
   - PDF : Docling + Table Transformer + Tesseract.
2. **Pour les expériences du cours :** toutes les baselines et architectures de la section A, y compris celles qui ne seront pas en production.
3. **Pour l'application finale :** la sélection B.
4. **Compatibles avec le matériel :** inférence de tous les modèles ≤ 600 M en CPU ; fine-tuning des Transformers et de l'ASR nécessite Colab T4 (Non vérifié).
5. **Couvrent ar/fr/en :** bge-m3, e5-large, mBART-50, NLLB-600M, XLM-R-base, Whisper (ASR), Stanza (POS/parsing), XTTS-v2 (TTS). Les modèles par langue (CAMeLBERT, CamemBERT, BART) ne couvrent qu'une langue.
6. **Techniques purement algorithmiques :** regex, rule-based matching, TF-IDF, BoW, n-grams, Word2Vec/GloVe/FastText sur texte brut, cosine, HMM/CRF (implémentation), one-hot, components de réseaux.
7. **Techniques nécessitant des données supplémentaires :** TTS (dataset TTS), constituency (treebank), layout analysis (annotations de catégories), OCR (paires image→texte), classification administrative, summarization française, anglais natif en classification, MSA en ASR.
8. **Architectures devant utiliser des modèles pré-entraînés :** Transformers, BERT, GPT, T5 ; Whisper/MMS/XTTS ; Docling/LayoutLMv3/Table Transformer ; bge-m3/e5.
9. **Limitations scientifiques et techniques :** pas de GPU local ; licences non vérifiées pour de nombreux modèles ; pas de mesures de performance locales ; pas de dataset TTS ni de constituency ; arabe ASR = égyptien ; darija support des modèles Non vérifié ; Multilingue sans anglais natif ; MultiUN incomplet.
10. **Model Selection terminé ?** **Oui, avec des limitations documentées** : la sélection est complète et cohérente, mais les scores de performance restent à mesurer dans une phase d'expérimentation ultérieure.
