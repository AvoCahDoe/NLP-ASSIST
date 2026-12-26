# MASTER_PROJECT_AUDIT
## PDF NLP Assistant — Intelligent PDF Processing Platform
### Audit scientifique, technique et fonctionnel complet des datasets réellement présents

**Date :** 12/12/2026
**Auteur :** équipe d'audit (NLP, Multilingual NLP, Speech, Document Intelligence, Data Engineering)
**Portée :** `DATASETS/` en lecture seule + vérification des anciens rapports + validation par rapport au programme de cours.
**Interdits respectés :** aucun entraînement, aucun fine-tuning, aucun téléchargement, aucune modification/suppression/déplacement dans `DATASETS/`, aucun ancien rapport remplacé.

---

## 1. Présentation du projet

**PDF NLP Assistant** est une plateforme intelligente de traitement de documents PDF en arabe, français et anglais (la Darija marocaine est studied séparément pour le Speech). Les 15 fonctions visées : chargement PDF, extraction texte, OCR, analyse de structure, prétraitement, analyse linguistique, NER, POS, parsing, classification, embeddings, recherche sémantique, résumé, traduction, export PDF ; plus une brique Speech (commande vocale, ASR, TTS si les données le permettent).

Cet audit répond à une seule question : **les datasets réellement téléchargés permettent-ils de couvrir toutes ces fonctions et toutes les techniques du programme ?**

---

## 2. Méthode

1. Inventaire complet du disque : 10 069 fichiers, **29 656 256 883 octets = 27,620 Go**.
2. Inspection de chaque archive **sans extraction** (répertoires ZIP, streaming TAR.GZ).
3. Lecture des Parquet via pyarrow : schéma, lignes, échantillons, métadonnées Hugging Face.
4. Analyse spécifique par tâche (scripts reproductibles dans `ANALYSIS/MASTER/scripts/`).
5. Vérification des anciens rapports : chaque affirmation chiffrée confrontée aux fichiers réels.
6. Distinction stricte entre **mesuré**, **déclaré par l'ancien rapport** et **Non vérifié**.

**Limites :** pas d'écoute audio, pas de lecture intégrale des 81 473 PDF, pas de vérification en ligne des licences, détection de langue par script Unicode.

---

## 3. Inventaire des datasets réellement présents

| Domaine | Datasets présents | Volume disque |
|---|---|---|
| Summarization | XSum, CNN/DailyMail, XL-Sum Arabic | ~1,437 Go |
| Translation | FLORES-200, MultiUN (2 shards) | ~448,6 Mo |
| NER | ANERCorp, OpenNER 1.0, AdminSet-NER, FrenchNER 4 Entities | ~19,7 Mo |
| Classification | Arabic News Classification, Multilingual Document Classification | ~252,6 Mo |
| Embeddings | MIRACL, WikiMatrix, STS17 Crosslingual STS | ~550,7 Mo |
| POS Tagging | UD Arabic-PADT, UD English-EWT, UD French-GSD | ~22,5 Mo (unique) |
| Dependency Parsing | **mêmes ZIP UD** (copie identique dans `parsing/`) | 0 Mo de plus |
| Speech | FLEURS, LibriSpeech, DVOICE v2.0 Darija | ~14,659 Go |
| PDF Documents | DocLayNet_extra.zip, GovDocs1 sample (5 000 PDF) | ~10,233 Go |
| Déclarés mais vides/absents | PubLayNet (vide), GovDocs1 PDF Source (vide), WikiANN, Europeana, Silent Witness, Tatoeba, arXiv, Arabic Summarization | – |

**Note sur les doublons physiques :** les 3 ZIP UD existent en double (`POS Tagging/` et `parsing/`) avec le **même SHA-256** ; ils ne comptent qu'une fois. Le shard CNN `train-00002-of-00003 (1).parquet` est une copie exacte.

---

## 4. Analyse par tâche

### 4.1 Summarization

| Dataset | Fichiers | Lignes | Langue | Remarques mesurées |
|---|---|---:|---|---|
| XSum | 3 | 226 711 | English | médiane 295 mots/document, 21 mots/résumé ; 199 documents dupliqués (train) ; 18 documents partagés entre splits |
| CNN/DailyMail | 6 (dont 1 copie) | 407 675 chargées / 311 971 uniques | English | shard `(1)` identique SHA-256 → 95 704 lignes en double |
| XL-Sum Arabic | 3 | 46 897 | Arabic | 94 documents dupliqués (train), 0 inter-split |

- **Total** : 681 283 lignes chargées, **585 579 uniques**.
- Aucun dataset français. Aucun document administratif PDF natif : ce sont des actualités.
- Qualité : bonne, doublons limités, splits officiels (XSum, XL-Sum) sauf CNN (splits fournis).
- **Verdict : READY WITH LIMITATIONS** pour le résumé anglais et arabe ; pas de résumé français.

### 4.2 Translation

| Dataset | Fichiers | Contenu mesuré | Langues |
|---|---|---|---|
| FLORES-200 | 2 | dev 997 lignes, devtest 1 012 lignes, **204 colonnes**, 0 valeur nulle | 204 langues dont `arb_Arab`, `fra_Latn`, `eng_Latn` |
| MultiUN | 2 | 1 084 348 paires ar-en + 992 957 paires ar-fr = **2 077 305** | Arabic↔English, Arabic↔French |

- **FLORES = benchmark d'évaluation uniquement** (997 + 1 012 phrases), pas un corpus d'entraînement.
- **MultiUN est incomplet** : 1 shard sur 9 (ar-en) et 1 sur 10 (ar-fr). Le volume officiel complet n'est pas vérifiable localement.
- **793 285 phrases arabes communes** aux deux shards (même source, pas les mêmes paires) ; 153 486 et 145 840 doublons arabes internes.
- Aucun Tatoeba sur disque.
- **Verdict : READY WITH LIMITATIONS** pour ar-en/ar-fr ; tr-en/fr-en seulement via FLORES (évaluation).

### 4.3 Named Entity Recognition

| Dataset | Fichiers | Tokens | Entités | Types | Langue |
|---|---:|---:|---:|---|---|
| ANERCorp | 1 | 25 008 | 2 285 | PERS, LOC, ORG, MISC | Arabic |
| OpenNER 1.0 (main) | 3 | 73 853 | 5 874 | PER, LOC, ORG, MISC | Arabic |
| OpenNER 1.0 `(2)` | 2 | 229 676 | 8 110 | PER, LOC, ORG | English |
| OpenNER 1.0 `(1)` | 3 | 519 267 | – | 31 classes (roumain) | Romanian (train/test) + English dev |
| AdminSet-NER | 2 | 52 981 | 2 287 | PER, ORG, LOC | French |
| FrenchNER 4 Entities | 2 | 1 427 194 | **95 210 spans** | 4 types (ids 1-4) | French |
| **Total** | **13** | **2 327 979** | – | – | ar / fr / en (+ ro) |

- OpenNER total = 822 796 tokens. La config `(1)` mélange : train/test en roumain, dev en anglais (27 phrases partagées avec le test anglais).
- Les labels OpenNER sont des indices ClassLabel : `(1)` et `(2)` n'utilisent que 7-9 labels sur 110 ; la config principale arabe en utilise 9 ; la roumaine 31.
- WikiANN et Europeana sont **absents** du disque.
- AdminSet-NER : français administratif natif (procès-verbaux), pertinent pour le PDF.
- FrenchNER : sources `multinerd` (34 947 segments), `wikiner` (19 387), `multiconer` (1 682) ; licences hétérogènes.
- **Verdict : READY WITH LIMITATIONS.** Pas de français homogène, pas d'anglais NER natif abondant.

### 4.4 Text / Document Classification

| Dataset | Fichiers | Lignes | Classes / labels | Langues |
|---|---:|---:|---|---|
| Arabic News Classification | 1 | 28 000 | 4 classes équilibrées (7 000 chacune) | Arabic |
| Multilingual Document Classification | 1 | 100 000 | 25 colonnes de labels (type, domaine, Bloom…) | 100 langues × 1 000 |

- Multilingual : **aucune colonne `eng_*`** ; `translated` est une traduction automatique. Variantes arabes : `arb`, `ars`, `ary`, `arz` (4 000 lignes) ; français : `fra_Latn` (1 000). 0 doublon d'id/texte.
- Arabic News : 213 titres dupliqués, 41 contenus dupliqués, 0 paire dupliquée ; contenu médian 1 429 caractères / 236 mots.
- **Aucun split officiel** dans les deux datasets.
- Silent Witness est **absent** du disque : son problème de fuite (22/22 documents de test dans le train, selon l'ancien rapport) n'est pas reproductible.
- **Verdict : READY WITH LIMITATIONS.** Pas d'anglais natif, pas de classes administratives (facture/contrat/formulaire démontrées), pas de split.

### 4.5 Embeddings

| Dataset | Fichiers | Éléments mesurés | Type |
|---|---:|---:|---|
| MIRACL | 7 | **1 643 700 lignes** (1 641 088 triplets uniques) | anchor / positive / negative |
| WikiMatrix | 2 | **1 025 061 paires** (1 024 061 train + 1 000 dev) | paires parallèles en↔multi |
| STS17 | 4 | **1 000 paires** (4 × 250) | similarité avec score 0-5 |

- MIRACL par langue : arabe 621 700 lignes / 3 495 anchors ; anglais 789 900 / 2 863 ; français 232 100 / 1 134. Moyenne 178-276 positifs par anchor : ce sont des paires requête↔passage, pas des triplets indépendants.
- WikiMatrix : `non_english` est multilingue (majoritairement français dans l'échantillon heuristique) ; la métadonnée déclare 100 langues, **non vérifiable**.
- STS17 : aucun chevauchement entre les 4 fichiers ; scores de 0 à 5.
- **Verdict : READY** pour le retrieval et la similarité ; les 1 000 paires STS17 sont un petit benchmark.

### 4.6 POS Tagging

| Treebank | Phrases | Tokens | UPOS | XPOS | FEATS manquants | NOUN |
|---|---:|---:|---:|---|---:|---:|
| UD Arabic-PADT | 7 664 | 282 384 | complet | complet | 22,75 % | 33,18 % |
| UD English-EWT | 16 622 | 254 820 | complet | complet | 31,01 % | 16,90 % |
| UD French-GSD | 16 342 | 400 203 | complet | **100 % absent** | 38,11 % | 18,82 % |
| **Total** | **40 628** | **937 407** | | | | |

- 0 ligne malformée ; multiword tokens comptés séparément (ar 38 333, en 3 327, fr 10 835), empty nodes à part (ar 58, en 43, fr 0).
- Lemmes manquants : 0 (ar), 177 (en), 38 (fr).
- Doublons de phrases inter-splits : anglais 39/29/53 ; arabe 3/11 ; français 1/1.
- **Verdict : READY.** Les 3 langues cibles ont un treebank complet.

### 4.7 Dependency Parsing

- **Mêmes fichiers physiques que le POS** (SHA-256 identiques) : ne pas compter deux fois.
- HEAD : 0 invalide, 0 manquant, 0 cycle, 1 seule racine par phrase, sur les 3 treebanks.
- DEPS (dépendances améliorées) : présentes pour ar/en, **100 % `_` pour French-GSD**.
- **Constituency Parsing : aucun treebank sur disque → NOT COVERED.**
- **Verdict : READY** pour le dependency parsing ar/fr/en.

### 4.8 Speech Processing

| Dataset | Fichiers | Rows / clips | Durée mesurée | Langues | Qualité vérifiée |
|---|---:|---:|---:|---|---|
| FLEURS | 11 | 10 628 utterances | **31,605 h** | ar_eg 8,225 h ; fr_fr 13,069 h ; en_us 10,311 h | 16 kHz, WAV dans Parquet |
| LibriSpeech | 3 | 33 862 FLAC | **111,382 h** | English | 16 kHz mono 16 bits ; transcriptions 100 % |
| DVOICE v2.0 | 1 | 13 686 WAV | **13,504 h** (2,274 h originales) | Darija marocaine | 16 kHz mono 16 bits ; 11 346 lignes CSV |
| **Total** | **15** | | **156,491 h** | | |

- FLEURS `ar_eg` = **arabe égyptien**, à ne pas confondre avec MSA ni Darija.
- DVOICE : 6 variantes (original, clipping, frequency_dropout, speed_perturbation, time_dropout, augmentation_lobe) ; **fuite par clip de base entre splits** (train↔test 1 382, train↔dev 1 376, dev↔test 974) ; 2 340 WAV présents mais non référencés dans les CSV.
- **TTS : aucun dataset dédié ; ASR ≠ TTS ; suffisance Non vérifiée.**
- **Verdict : READY WITH LIMITATIONS** pour l'ASR (re-split DVOICE obligatoire) ; NOT READY pour le TTS.

### 4.9 PDF Documents / Document Intelligence

| Dataset | Éléments mesurés | Annotations |
|---|---|---|
| DocLayNet_extra.zip | 162 946 membres : **81 473 PDF**, **81 471 JSON** (81 471 appariés, 2 PDF sans JSON) | JSON = cellules texte (bbox, texte, police, couleur) + métadonnées (page, document, catégorie de document) ; **pas de catégorie de layout** dans l'échantillon |
| PubLayNet | **dossier vide** | – |
| GovDocs1 sample | **5 000 PDF**, 2 774 Go ; médiane 157 575 octets | Aucune annotation |
| GovDocs1 PDF Source | **dossier vide** | – |

- DocLayNet échantillon 300 JSON : catégories de documents `financial_reports` 105, `manuals` 71, `scientific_articles` 43, `laws_and_regulations` 43, `government_tenders` 20, `patents` 18 ; 614 pages en moyenne par document, médiane 102.
- GovDocs1 échantillon 200 PDF : médiane 11 pages, moyenne 35,48, max 2 075 ; 181/200 multipages ; **190/200 avec texte extractible** ; 9 chiffrés.
- **Verdict : READY WITH LIMITATIONS.** PDF et texte oui ; layout analysis supervisé non ; OCR annoté non.

---

## 5. Langues disponibles

Voir `MASTER_LANGUAGE_COVERAGE.csv` pour la matrice complète. Résumé :

| Langue | Points forts | Lacunes |
|---|---|---|
| **Arabe** | POS/parsing, NER, classification, embeddings, résumé, traduction, ASR (égyptien) | Pas de MSA en ASR ; pas de TTS ; pas de layout arabe vérifié |
| **Français** | POS/parsing, NER (2 datasets), ASR, traduction (partielle), embeddings | **Pas de summarization** ; classification faible ; NER hétérogène |
| **Anglais** | POS/parsing, NER, embeddings, summarization, traduction, ASR | **Pas de classification native** |
| **Darija** | ASR uniquement (DVOICE) | Tout le reste absent |

**Ne pas confondre :** arabe égyptien (`ar_eg`, FLEURS) ≠ MSA ≠ Darija (`ary`, DVOICE) ; arabe NER/POS UD = MSA.

---

## 6. Qualité des données (A-E)

| Critère | Constat |
|---|---|
| **A. Technique** | Parquet lisibles ; 0 NaN critique ; doublons identifiés (CNN shard, MIRACL 2 612 lignes, DVOICE clips de base) ; encodages UTF-8 valides ; DVOICE CSV en TSV malgré l'extension `.csv` |
| **B. Linguistique** | Textes réels en arabe/français/anglais ; multilingue = 100 langues ; pas de contrôle manuel de la qualité des traductions |
| **C. Pertinence projet** | Forte pour POS/parsing/NER/embeddings/ASR/PDF entrée ; moyenne pour classification ; faible pour summarization administrative et TTS |
| **D. Complétude** | MultiUN incomplet ; PubLayNet vide ; WikiANN/Tatoeba/Silent Witness/Europeana/arXiv/Arabic Summarization absents ; DocLayNet 2 PDF sans JSON |
| **E. Licences** | CC BY-SA 4.0 pour English-EWT et French-GSD (texte présent) ; Arabic-PADT = termes PADT (non lus) ; **toutes les autres : Non vérifié** |

---

## 7. Licences et provenance

| Dataset | Licence | Statut |
|---|---|---|
| UD English-EWT | CC BY-SA 4.0 | Vérifiée (texte dans le ZIP) |
| UD French-GSD | CC BY-SA 4.0 | Vérifiée (texte dans le ZIP) |
| UD Arabic-PADT | Termes PADT 1.0 | Non vérifiée (texte présent, non lu intégralement) |
| Tous les autres (18 datasets) | Aucun fichier de licence sur disque | **Non vérifié** |

Aucune provenance de dépôt Hugging Face n'est inscrite dans les métadonnées (seul un champ `huggingface` décrivant les features).

---

## 8. Cohérence avec les anciens rapports

Les anciens rapports restent inchangés. Les écarts mesurés les plus importants :

| Ancienne affirmation | Résultat vérifié | Décision |
|---|---|---|
| NER : 95 272 lignes / 1 105 626 tokens / WikiANN | 13 fichiers / **2 327 979 tokens** / WikiANN absent | Ancien chiffre non reproductible ; mesure actuelle retenue |
| Classification : 129 401 exemples / 3 datasets | **128 000** / 2 datasets ; Silent Witness absent | Corriger |
| Embeddings : 1 049 167 triplets | **1 643 700 lignes** MIRACL | Corriger |
| POS : 1 180 fichiers / 1,5 M tokens anglais / NOUN 78,2 % | 3 splits officiels / **254 820** tokens EN / **33,18 %** NOUN ar | Corriger |
| Summarization : 5 datasets | **3 présents** | Auditer les 3 présents |
| Translation : Tatoeba 28 508 paires | Tatoeba absent | Non reproductible |
| Translation : MultiUN 2 077 305 paires | Confirmé | Conservé |

La liste complète est dans `MASTER_ISSUES_AND_GAPS.md`, section 3.

---

## 9. Couverture des techniques du cours

`MASTER_COURSE_COVERAGE_MATRIX.csv` contient **86 techniques**. Statuts :

| Statut | Nombre | Exemples |
|---|---:|---|
| COVERED | 63 | POS, NER, dependency parsing, Seq2Seq, attention, Bi-LSTM-CRF, Word2Vec, TF-IDF, cosine similarity, ASR… |
| PARTIALLY COVERED | 11 | NLG, phonetics, discourse, Transformers/BERT/GPT/T5 (poids externes requis), sigmoid multi-label… |
| DATASET NOT REQUIRED | 9 | Regex, rule-based matching, spaCy Matcher, PhraseMatcher, stopword removal, dropout, one-hot… |
| NOT COVERED | 2 | **Speech Synthesis (TTS)**, **Constituency Parsing** |
| NEEDS VALIDATION | 1 | Pragmatics |

Aucune technique du prompt n'a été supprimée de la matrice.

---

## 10. Évaluation de la préparation du projet

| Domaine | Prêt ? |
|---|---|
| Sélection des modèles | READY WITH LIMITATIONS |
| Architecture globale | READY WITH LIMITATIONS |
| Expériences classiques | READY |
| Expériences Machine Learning | READY |
| Expériences Deep Learning | READY WITH LIMITATIONS |
| Expériences Transformers | READY WITH LIMITATIONS (poids pré-entraînés externes) |
| Application PDF | READY WITH LIMITATIONS |
| Intégration Speech | READY WITH LIMITATIONS |
| Évaluation scientifique | READY WITH LIMITATIONS |

**Verdict global : READY WITH LIMITATIONS.**

---

## 11. Limites de cet audit

1. Qualité audio non écoutée.
2. 81 473 PDF non lus intégralement (échantillons).
3. Licences non vérifiées en ligne.
4. Détection de langue par script/heuristique seulement.
5. Anciens datasets absents non ré-auditables.
6. Aucune évaluation de modèle (interdit).

---

## 12. Livrables produits dans `ANALYSIS/MASTER/`

| # | Fichier | Contenu |
|---|---|---|
| 1 | `MASTER_PROJECT_AUDIT.md` | Ce rapport |
| 2 | `MASTER_DATASET_INVENTORY.csv` | 64 lignes : tous les fichiers/archives et leurs volumes |
| 3 | `MASTER_DATASET_STATISTICS.json` | Statistiques consolidées par tâche/dataset/langue |
| 4 | `MASTER_TASK_DATASET_MATRIX.csv` | 11 tâches × datasets × rôles |
| 5 | `MASTER_LANGUAGE_COVERAGE.csv` | 10 tâches × ar/darija/fr/en |
| 6 | `MASTER_COURSE_COVERAGE_MATRIX.csv` | 86 techniques du programme |
| 7 | `MASTER_ISSUES_AND_GAPS.md` | Lacunes, contradictions, licences |
| 8 | `MASTER_FINAL_DATASET_DECISIONS.md` | Choix par tâche |
| 9 | `MASTER_PROJECT_READINESS.md` | Préparation du projet |
| 10 | `MASTER_VALIDATION_LOG.md` | Journal des opérations |
