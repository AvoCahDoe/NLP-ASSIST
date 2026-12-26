# Phase 1 — Datasets

**But :** réunir le minimum de données, les décrire simplement et faire le TP1.

## 1.1 Datasets retenus

| Dataset | Notion | Taille | Emplacement |
|---|---|---|---|
| SPAM_Data.csv | TP1 ex. 2, classification | à relever | `DATASETS/TP1/` |
| CNN stories | TP1 ex. 1 | à relever | `DATASETS/TP1/` |
| DrugProt (`drugprot_training_abstracs.tsv`) | TP1 ex. 3 | à relever | `DATASETS/TP1/` |
| Tweets support client (`twcs.csv`) | TP1 ex. 3 | à relever | `DATASETS/TP1/` |
| IMDB (fourni par Keras) | Sentiment : CNN, RNN, LSTM, GRU | environ 17 Mo | cache Keras |
| Arabic News Classification | Classification, Word2Vec | 40 Mo | `DATASETS/CLASSIFICATION/` |
| OpenNER (anglais, arabe) | NER en BIO, Bi-LSTM-CRF | environ 6 Mo | `DATASETS/NER/` |
| UD Arabic-PADT, French-GSD, English-EWT | POS, dépendances | 22 Mo | `DATASETS/parsing/` |

Optionnel : Multilingual Document Classification (213 Mo), pour montrer un cas de fuite de données (voir 1.4).

Non retenus : FLEURS, LibriSpeech, DVOICE, DocLayNet, GovDocs1, MultiUN, MIRACL, WikiMatrix.

- [ ] Récupérer `SPAM_Data.csv` auprès du prof ou d'un camarade : le TP ne donne pas de lien.
- [ ] Pour les gros fichiers du TP1, travailler sur un échantillon fixe (par exemple 5 000 lignes, seed 42).

## 1.2 Fiche par dataset

Un petit script affiche pour chaque dataset : nombre d'exemples, colonnes, langue, classes et leur répartition, valeurs manquantes, doublons. Les résultats vont dans un seul fichier, `docs/DATASETS.md`, un tableau par dataset.

## 1.3 TP1

Un notebook `ACADEMIC_EXPERIMENTS/TP1/TP1_PRETRAITEMENT.ipynb` :

- [ ] **Exercice 1, CNN stories :** paires (article, highlights), ponctuation supprimée, minuscules, tokens, stopwords supprimés pour les articles seulement.
- [ ] **Exercice 2, SPAM :** ponctuation, tokens, suppression des tokens de longueur ≤ 3, stopwords, stemming et lemmatisation côte à côte.
- [ ] **Exercice 3, DrugProt :** garder les chiffres et les tirets, car ils font partie des noms de molécules et de gènes.
- [ ] **Exercice 3, tweets :** traiter mentions, URLs, emojis et hashtags.
- [ ] Afficher un exemple avant / après pour chaque dataset, comme le demande l'énoncé.

Le notebook réutilise le module `m04_preprocessing`. L'option « longueur minimale d'un token » n'y a pas été trouvée : l'ajouter.

## 1.4 Fusion et découpage

- **Fusion : aucune.** Les tâches et les labels sont différents. L'écrire en une phrase dans `docs/DATASETS.md`.
- **Découpage :** train / validation / test avec seed fixe, stratifié pour la classification. Garder les splits officiels d'IMDB, OpenNER et UD.
- **Doublons :** les supprimer avant de découper.
- **K-Fold (bonus) :** Stratified K-Fold, k = 5, sur la classification SPAM uniquement. Pas de K-Fold sur les réseaux de neurones : trop long pour peu d'intérêt.

**Fuite de données trouvée dans le code.** Dans `m06_classification/classifier.py`, les tâches `document_type` et `domain` ajoutent le texte original et sa traduction comme deux exemples séparés, puis découpent au hasard. Un document peut donc être dans le train et sa traduction dans le test, ce qui gonfle les scores. Correction en phase 2.

## Terminé quand

- [ ] Les datasets retenus sont en place et `docs/DATASETS.md` est rempli avec des chiffres mesurés.
- [ ] Le notebook TP1 s'exécute du début à la fin.
- [ ] `git status` ne montre aucun fichier de données.
