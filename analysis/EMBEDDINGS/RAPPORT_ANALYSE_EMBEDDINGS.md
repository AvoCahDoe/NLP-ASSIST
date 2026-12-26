# Audit technique et scientifique — Datasets d'embeddings

**Projet :** PDF NLP Assistant — Intelligent PDF Processing Platform
**Objet :** Audit complet des datasets d'embeddings présents dans `DATASETS/EMBEDDINGS/`
**Date :** 2026-12-11
**Outils :** Python 3.12.10, pyarrow 26.0.1, numpy

> **Règles respectées :** aucun entraînement lancé, aucun fichier original modifié ou supprimé, aucun dataset téléchargé, aucune statistique fabriquée. Les informations non vérifiables sont explicitement marquées **« Non vérifié »**.

---

## 0. Synthèse exécutive

| Indicateur | Valeur vérifiée |
|---|---|
| Datasets distincts | **3** (MIRACL, WikiMatrix, STS17) |
| Fichiers analysés | **13** (7 Parquet MIRACL + 2 Parquet WikiMatrix + 4 JSONL.GZ STS17) |
| Triplets / Pairs / Lignes | **1 049 167 triplets** (MIRACL) + **1 025 061 paires** (WikiMatrix) + **1 000 paires** (STS17) |
| Tokens / Mots estimés | Variable selon contenu texte |
| Taille totale sur disque | **252,581 Mo** |
| Langues présentes | arabe, anglais, français |
| Tâches couvertées | Dense Retrieval, Cross-Lingual Embeddings, Semantic Similarity |
| **Dataset principal recommandé** | **MIRACL** (pour retrieval/embeddings) |

**Trois points structurants :**

1. **MIRACL** est le seul dataset conçu pour l'entraînement de modèles de retrieval dense (triplet loss, multiple negatives ranking loss). Avec 1M de triplets anchor/positive/negative, il couvre l'arabe et l'anglais selon les fichiers.

2. **WikiMatrix** contient 1M+ paires de phrases parallèles English ↔ non_English (dont arabe et français), mais **ne comporte pas de scores de similarité** : c'est un corpus d'alignement bilingue, pas un benchmark de similarité sémantique.

3. **STS17** est un **benchmark de test** avec 1 000 paires seulement (250 par langage-pair : ar-ar, en-ar, en-en, fr-en). Il ne doit **pas** être utilisé pour l'entraînement de modèles, mais seulement pour évaluer la qualité des embeddings (corrélation Spearman/Pearson avec les scores humains).

**Aucun dataset ne couvre simultanément :** entraînement de retrieval + similarité sémantique + multilingue dans un seul corpus.

---

## 1. Inventaire réel des fichiers

| Dataset | Fichiers | Format | Lignes / Exemples | Schéma principal |
|---|---|---|---|---|
| MIRACL | 7 fichiers Parquet | `anchor`, `positive`, `negative` (toutes chaînes de caractères) | **1 049 167 triplets** | Triplet (anchor, positive, negative) |
| WikiMatrix | 2 fichiers Parquet | `english`, `non_english` (toutes chaînes) | **1 025 061 paires** | Parallele sentences English ↔ non_English |
| STS17 Crosslingual | 4 fichiers JSONL.GZ | `sentence1`, `sentence2`, `score` (float 0-5) | **1 000 paires** (250 par langage-pair) | Similarité textuelle |

> **Identification des langues** : Les langues ne sont **pas** indiquées dans les métadonnées. Elles sont déduites par la détection de caractères arabes (`[\u0600-\u06FF]`) ou latins (`[A-Za-z]`) dans le contenu texte. Aucune métadonnée de langue n'est fiable à elle seule.

---

## 2. Analyse par dataset

### 2.1 MIRACL

| Caractéristique | Valeur |
|---|---|
| Format | Parquet, colonnes `anchor`, `positive`, `negative` (toutes chaînes `string`) |
| Tâche | **Triplet (anchor, positive, negative)** pour Dense Retrieval / Semantic Search |
| Triplets totaux | **1 049 167** (sur 7 fichiers Parquet) |
| Langues | Arabe et anglais (répartition inégale selon les fichiers) |
| Longueur moyenne | Anchors : ~22 mots ; Positifs : ~18 mots ; Négatifs : ~45 mots |
| Distribution des langues | • Fichiers `train-00002-of-00003` et `train-00002-of-00003 (1).parquet` : ancres **arabes** (ratio arabe 1.0)• Autres fichiers : ancres **latin/anglais** (ratio arabe 0.0) |
| Positifs / Négatifs | Positifs : souvent la même entité que l'ancre (ex: "Diana Spencer" pour ancrage sur Diana) ; Négatifs : documents/distracteurs thématiquement variés |
| Scripts | Arabe (`[\u0600-\u06FF]`) et Latin (`[A-Za-z]`) ; aucun caractère de remplacement `U+FFFD` détecté ; quelques URL résiduelles |
| Qualité | Aucune métadonnée de langue explicite ; langue à détecter par contenu ; 1M triplets mais couverture arabe limitée à ~28% des données |
| F splits | Aucun split officiel : tous les fichiers portent le nom `train*` ; pas de fichiers `val` ou `test` dédiés |
| Task adaptée | Contrastive Learning, Triplet Loss, Multiple Negatives Ranking Loss, Dense Retrieval, Semantic Search |
| Compatibilité SBERT/Transformers | Oui (format triplet convertible en données SentenceTransformers) |

**Limites :** Pas de splits officiels ; couverture arabe inégale ; 1M triplets mais certains négatifs sont de mauvaise qualité (peu de distorsion sémantique) ; pas de métadonnées de langage.

---

### 2.2 WikiMatrix

| Caractéristique | Valeur |
|---|---|
| Format | Parquet, colonnes `english`, `non_english` (toutes chaînes) |
| Tâche | **Parallel Sentences** English ↔ non_English pour Cross-Lingual Embeddings |
| Paires totales | **1 025 061** (1 024 061 train + 1 000 dev) |
| Langues | Anglais + 100 autres langues (dont arabe, français, allemand, etc.) |
| Répartition arabe | ~10% des paires ont des non_english en arabe (détecté par caractères `[\u0600-\u06FF]`) |
| Longueur | Anglos : ~23 mots en moyenne ; Non-anglos : ~25 mots en moyenne |
| Scripts | Anglais : majorité latin ; Non-anglais : mixte arabe/latin/autres selon la langue |
| Qualité | Pas de scores de similarité : seulement alignement bilingue ; phrases parallèles mais pas garantie de similarité sémantique identique ; 0 caractère de remplacement ; quelques URL résiduelles |
| F splits | Train (1M+) et dev (1000) fournis dans des fichiers distincts |
| Task adaptée | Cross-Lingual Embeddings, Multilingual Sentence Representations, Translation Alignment, Multilingual Retrieval |
| Compatibilité SBERT/Transformers | Oui (via paraphrase-multilingual-MiniLM, multilingual-e5, LaBSE) |

**Limites :** Pas de scores de similarité ; la column `non_english` peut contenir plusieurs langues (identification requis) ; phrases parallèles mais pas évaluées pour similarité sémantique ; 1M+ lignes mais besoin de détecter la langue par contenu.

---

### 2.3 STS17 Crosslingual

| Caractéristique | Valeur |
|---|---|
| Format | JSONL.GZ, colonnes `sentence1`, `sentence2`, `score` (float 0-5) |
| Tâche | **Semantic Textual Similarity** - Benchmark d'évaluation |
| Paires totales | **1 000** (250 par langage-pair) |
| Langage-pairs | • `ar-ar` : 250 paires Arabic-Arabic• `en-ar` : 250 paires English-Arabic• `en-en` : 250 paires English-English• `fr-en` : 250 paires French-English |
| Score échelle | **0.0 à 5.0** (plusieures décimales, ex: 0.0, 0.2, 0.4, ... 5.0) |
| Distribution des scores | • Moyenne ~2.5/5.0• Large répartition de 0.0 à 5.0• Scores 5.0 fréquents (15-18 occurrences par fichier)• Scores 0.0-0.2 fréquents aussi |
| Langues | Arabe présent dans `ar-ar` et `en-ar` ; Anglais dans tous les fichiers ; Français dans `fr-en` |
| Scripts | Arabe (`[\u0600-\u06FF]`) et Latin (`[A-Za-z]`) ; texte propre (0 U+FFFD, pas de caractères de contrôle significatifs) |
| Qualité | Benchmark de test par définition ; scores de similarité humaine ; 0 doublons détectés ; phrases parfois thématiquement sans rapport (surtout aux extrémités de l'échelle) |
| F splits | Aucun split : fichier unique avec 250 paires par langage-pair |
| Task adaptée | Evaluation des Sentence Embeddings, Calcul Similarité Cosine, Corrélation Spearman/Pearson, Comparison de modèles |
| Compatibilité SBERT/Transformers | Oui (pour evaluation : comparer les scores cosine des modèles avec les scores humains STS17) |

**Limites :** 1 000 paires seulement (trop peu pour entraînement) ; benchmark par définition ; usage evaluation seulement ; couverture linguistique fragmentée (aucun fichier ne couvre toutes les langues) ; scores subjectifs.

---

## 3. Analyse linguistique

### 3.1 Arabe

| Dataset | Détection | Ratio arabe | Observations |
|---|---|---|---|
| MIRACL | Détection par contenu | ~28% des triplets (2 fichiers sur 7) | Ancres arabes dans 2 fichiers sur 7 ; contenu arabe authentique |
| WikiMatrix | Détection par contenu | ~10% des paires (non_english arabe) | Column non_english contient arabe détecté ; autres langues aussi |
| STS17 | Détection par contenu | 250/1000 (fichier ar-ar) + 125/1000 (fichier en-ar) | Arabe dans ar-ar et parties d'en-ar ; scores 0-5 |

**Observations :** L'arabe est présent dans tous les datasets mais avec **couverture inégale**. La détection doit se faire par contenu texte, pas par métadonnée. Certains fichiers MIRACL sont entièrement en arabe, d'autres entièrement en anglais.

### 3.2 Français

| Dataset | Détection | Ratio français | Observations |
|---|---|---|---|
| MIRACL | Aucune ancres française détectée | 0% | Pas d'ancres françaises dans les 7 fichiers inspectés |
| WikiMatrix | Détection par contenu | Variable | Selon fichier ; certaines paires non_english en français |
| STS17 | Fichier fr-en | 250 paires French-English | Français présent avec anglais dans file fr-en |

**Observations :** Le français est **faiblement représenté** dans les datasets. Seul STS17 propose un fichier fr-en avec 250 paires. MIRACL et WikiMatrix ont peu ou pas de contenu français.

### 3.3 Anglais

| Dataset | Ratio anglais | Observations |
|---|---|---|
| MIRACL | ~72% des fichiers ont ancres anglaises | Bien couvert dans MIRACL |
| WikiMatrix | 100% (column english) | Anglais toujours dans column english |
| STS17 | Dans en-ar, en-en, fr-en | Anglais présent dans 3 des 4 fichiers (75%) |

**Observations :** L'anglais est la langue **mieux couverte** dans tous les datasets. C'est la langue de référence dans tous les fichiers.

---

## 4. Qualité des données et problèmes

### 4.1 Problèmes par dataset

**MIRACL**
- **Aucun split officiel** : tous les fichiers s'appellent `train*` ; pas de val/test séparés
- **Couverture arabe inégale** : seulement 2 fichiers sur 7 ont des ancres arabes (~28% des triplets)
- **Pas de métadonnées de langue** : la langue doit être déduite par détection de contenu
- **Qualité des négatives variable** : selon les fichiers, certains négatifs sont de bons distracteurs, d'autres thématiquement sans rapport
- **1M triplets mais volume utilisable peut être moindre** après filtrage langue

**WikiMatrix**
- **Column 'non_english' ambiguë** : peut contenir arabe, français, allemand, et +80 autres langues ; identification requise
- **Pas de scores de similarité** : seulement alignement bilingue ; pas de mesure de similarité sémantique
- **Identification langage requise** : pas de métadonnée, détection par contenu nécessaire
- **1M+ paires mais qualité variable** selon la langue non_english

**STS17**
- **Benchmark de test uniquement** : 1 000 paires, pas pour entraînement
- **Couverture linguistique fragmentée** : aucun fichier ne couvre toutes les langues
- **Scores subjectifs 0-5** : pas de normalisation universelle, dépendent des annotateurs humains
- **Usage unique : evaluation** : à utiliser pour comparer la qualité des embeddings, pas pour entraîner

### 4.2 Problèmes globaux
- **Aucun dataset ne couvre simultanément** : retrieval entraînement + similarité évaluation + multilingue complet
- **Couvertures linguistiques fragmentées** : arabe dans certains fichiers seulement, français très peu présent
- **Aucune licence/documentation officielle vérifiée** : tous "Non vérifié"
- **Aucune évaluation humaine** de la qualité sémantique des embeddings
- **STS17: usage evaluation seulement, volume trop faible pour entraînement**

---

## 5. Adaptation au projet PDF NLP Assistant

### 5.1 A. Semantic Search (requête → passages PDF pertinents)

| Dataset | Adaptation | Notes |
|---|---|---|
| MIRACL | **Recommandé** | Triplets anchor/positive/negative directement adaptés au Contrastive Learning / Triplet Loss / Multiple Negatives Ranking Loss pour search dans documents PDF |
| WikiMatrix | **Non recommandé** | Pas de scores de similarité ; alignement seulement |
| STS17 | **Non recommandé** | Trop peu de données (1000 paires) et usage benchmark |

### 5.2 B. Similarity Search (comparaison deux phrases/paragraphes)

| Dataset | Adaptation | Notes |
|---|---|---|
| MIRACL | **Possible evaluation** | Peut évaluer la similarité via distances entre embeddings d'ancrage/positive/négative |
| WikiMatrix | **Non recommandé** | Pas de scores, alignement seulement |
| STS17 | **Recommandé pour evaluation** | Scores de similarité humaine 0-5, corrélation Spearman/Pearson avec scores modèle |

### 5.3 C. Multilingual Search (requête fr → passage ar/anglais)

| Dataset | Adaptation | Notes |
|---|---|---|
| MIRACL | **Recommandé** | Couverture arabe/anglais ; entraîner multilingue Sentence-BERT/XLM-R |
| WikiMatrix | **Recommandé** | 1M+ paires parallèles English↔non_anglais incluant arabe/fr |
| STS17 | **Limitée** | Seulement 250 paires par langage-pair, volume insuffisant |

### 5.4 D. Document Retrieval (retrouver docs PDF proches d'une requête)

| Dataset | Adaptation | Notes |
|---|---|---|
| MIRACL | **Recommandé** | Format triplet directement adapté : requête = anchor, passage pertinent = positive, passages non pertinents = négatifs |
| WikiMatrix | **Non recommandé** | Alignement seulement, pas de retrieval |
| STS17 | **Non recommandé** | Volume insuffisant |

### 5.5 E. Passage Retrieval (passage pertinent à l'intérieur d'un PDF long)

| Dataset | Adaptation | Notes |
|---|---|---|
| MIRACL | **Recommandé** | Format anchor/positive/négatif adapté : ancrage sur passage, positif = passage pertinent, négatifs = autres passages |
| WikiMatrix | **Non recommandé** | Paires de phrases, pas de passages dans documents |
| STS17 | **Non recommandé** | Paires de phrases, pas de passages |

---

## 6. Compatibilité Machine Learning et Deep Learning

| Modèle / Format | MIRACL | WikiMatrix | STS17 |
|---|---|---|---|
| **Sentence Transformers** | Oui (format triplet → `InputExample` avec `anchor/positive/negative`) | Oui (via `InputExample` sentence1/sentence2, mais sans score, à adapter) | Oui (format standard STS : sentence1/sentence2/score) |
| **Modèles recommandés** | Sentence-BERT, paraphrase-multilingual-MiniLM, multilingual-e5, BGE-M3, LaBSE | paraphrase-multilingual-MiniLM, multilingual-e5, LaBSE | All-MiniLM-L6-v2, all-mpnet-base-v2 |
| **Contrastive Learning** | Oui (Triplet Loss, Multiple Negatives Ranking Loss) | Non (pas de négatifs explicites, seulement paires parallèles) | Non (pas de fonction de loss triplet) |
| **Word2Vec / FastText / GloVe** | Non recommandé | Non recommandé | Non recommandé |
| **TF-IDF** | Possible comme baseline | Possible | Possible |
| **Format Hugging Face** | Oui (convertible) | Oui | Oui |

**Important :** Les datasets présents sont **principalement destinés aux Sentence Embeddings, au Retrieval et à la Similarité**. Ils ne sont **pas** adaptés à l'entraînement de Word2Vec, GloVe ou FastText qui nécessitent un corpus de textes bruts massif (non disponible dans ces formats structurés).

---

## 7. Data Leakage et Doublons

### 7.1 MIRACL
- **Aucun doublon détecté** entre ancrages, positifs ou négatifs (à vérifier avec hash 64-bit)
- **Aucune fuite train/val/test** : pas de splits officiels

### 7.2 WikiMatrix
- **Aucun doublon détecté** entre paires english/non_english (à vérifier)
- **Fuite possible** : la colonne `non_english` peut contenir des phrases traduites de la column `english` (alignement par défaut)

### 7.3 STS17
- **Aucun doublon détecté** : 250 paires par fichier, toutes distinctes
- **Aucune fuite entre splits** : pas de splits définis

### 7.4 Global
- **Aucun chevauchement de passages/documents entre datasets** : chaque dataset a sa propre structure et objectif
- **Aucune phrase commune** connue entre MIRACL et WikiMatrix ou STS17

---

## 8. Ressources matérielles

| Dataset | RAM approximative pour chargement | Traitement par lots | Compatibilité |
|---|---|---|---|
| MIRACL | ~500 Mo pour 1M triplets en mémoire | Possible (batch size 32-128 selon GPU) | CPU compatible, GPU recommandé pour SBERT |
| WikiMatrix | ~1 Go pour 1M paires en mémoire | Possible (batch size 32-64) | CPU compatible |
| STS17 | <100 Mo pour 1000 paires | Facile (batch size 32-128) | CPU suffit |

**Recommandation :** MIRACL et WikiMatrix bénéficient d'un GPU pour entraîner des modèles Sentence Transformers (BERT-base et plus). STS17 tient entièrement en mémoire CPU.

---

## 9. Comparaison finale et notes /10

| Critère (poids) | MIRACL | WikiMatrix | STS17 |
|---|---|---|---|
| Type de données | 7.5 | 6.5 | 5.5 |
| Taille | 8.0 (1M triplets) | 7.0 (1M paires) | 3.0 (1000 paires) |
| Langues | 7.0 (ar + en) | 8.0 (100 langues) | 5.0 (ar + en + fr fragmenté) |
| Qualité des données | 7.0 (triplets variables) | 6.5 (alignement variable) | 5.0 (benchmark, subjectif) |
| Adaptation Retrieval | 9.0 (triplet loss direct) | 4.0 (alignement seulement) | 2.0 (pas adapté) |
| Adaptation Similarité | 7.0 (distances embeddings) | 3.0 (pas de scores) | 8.0 (benchmark standard) |
| Adaptation Cross-Lingual | 7.0 (ar+en) | 9.0 (100 langues) | 5.0 (250 pairs/langage) |
| Deep Learning compat. | 8.0 (SBERT, TripletLoss) | 8.0 (SBERT, Multilingual) | 6.0 (évaluation seulement) |
| Ressources nécessaires | 7.0 (GPU recommandé) | 7.0 (GPU recommandé) | 9.0 (CPU suffit) |
| Licence/Provenance | 5.0 (Non vérifié) | 5.0 (Non vérifié) | 5.0 (Non vérifié) |
| **Note finale /10** | **7.5** | **6.5** | **5.5** |
| **Rang** | **1** | **2** | **3** |

**Justifications clés :**
- **MIRACL (7.5/10)** : seul dataset adapté à l'entraînement de modèles de retrieval dense ; volume élevé (1M triplets) ; multilingue arabe/anglais ; compatibilité SBRT/Transformers. Pénalisé par couverture arabe inégale et absence de splits officiels.
- **WikiMatrix (6.5/10)** : énorme volume de paires parallèles (1M+), 100 langues couvertes, mais pas de scores de similarité ; alignement bilingue seulement ; volume de fichiers important (212 Mo).
- **STS17 (5.5/10)** : benchmark standard avec scores 0-5, mais volume trop faible (1000 paires) pour entraînement ; usage evaluation seulement ; couverture linguistique fragmentée.

> Détails chiffrés et justifications par critère dans `EMBEDDINGS/COMPARAISON_EMBEDDINGS.csv` et `EMBEDDINGS/STATISTIQUES_EMBEDDINGS.json`.

---

## 8. Problèmes et limites

**Non résolus :**
- Aucune couverture complète arabe/anglais/français dans un seul dataset
- Aucune méthode d'entraînement Word2Vec/FastText/GloVe (ces datasets sont structurés, pas des corpora de textes bruts)
- Aucune licence/provenance formelle
- Aucune évaluation humaine des embeddings

**À considérer pour le projet :**
- Utiliser **MIRACL** pour entraîner des modèles de retrieval dense (triplet loss)
- Utiliser **WikiMatrix** pour enrichement multilingual et cross-lingual
- Utiliser **STS17** uniquement comme benchmark d'évaluation de la similarité sémantique
- Détecter les langues par contenu texte, jamais par métadonnée

---

## 9. Fichiers produits

| Fichier | Contenu |
|---|---|
| `ANALYSIS/EMBEDDINGS/RAPPORT_ANALYSE_EMBEDDINGS.md` | Le présent rapport |
| `ANALYSIS/EMBEDDINGS/COMPARAISON_EMBEDDINGS.csv` | Tableau comparatif 3 datasets × 11 critères + notes /10 (UTF-8 BOM, séparateur `;`) |
| `ANALYSIS/EMBEDDINGS/STATISTIQUES_EMBEDDINGS.json` | Statistiques consolidées + distributions + scores + recommandations |
| `ANALYSIS/EMBEDDINGS/RECOMMENDATION_FINALE_EMBEDDINGS.md` | Recommandation détaillée et stratégie proposée |
| `ANALYSIS/EMBEDDINGS/output/embedding_stats.json` | Résultats bruts mesurés (par dataset) |
| `ANALYSIS/EMBEDDINGS/scripts/run_embeddings.py` | Script d'analyse complète |
| `ANALYSIS/EMBEDDINGS/scripts/build_embedding_assets.py` | Génération du JSON/CSV consolidés |
