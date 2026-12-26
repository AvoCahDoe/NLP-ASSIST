# Recommandation finale — Embeddings

**Projet :** PDF NLP Assistant — Intelligent PDF Processing Platform
**Date :** 2026-12-11
**Périmètre :** `DATASETS/EMBEDDINGS/` (3 datasets, 13 fichiers, 1 049 167 triplets + 1 025 061 paires + 1 000 paires, 252,581 Mo)

---

## 1. Réponse directe

| Question | Recommandation | Justification courte |
|---|---|---|
| **1. Meilleur dataset pour les embeddings de sentences** | **MIRACL** | 1M triplets anchor/positive/negative, multilingue arabe/anglais, adaptés Contrastive Learning / Triplet Loss / Multiple Negatives Ranking Loss. |
| **2. Meilleur dataset pour la recherche cross-lingual** | **WikiMatrix** | 1M+ paires parallèles English ↔ non_anglais (dont arabe/fr), pas de scores de similarité mais alignement bilingue. |
| **3. Meilleur dataset pour la similarité sémantique** | **STS17** | Benchmark standard avec scores 0-5, corrélation Spearman/Pearson, mais usage evaluation seulement (1000 paires). |
| **4. Meilleur dataset global** | **MIRACL** | Le plus grand volume (1M triplets), diversité linguistique arabe/anglais, adaptée aux objectifs du projet. |
| **5. Meilleur dataset pour l'arabe** | **MIRACL (fichiers sélectionnés) + STS17 ar-ar** | MIRACL contient des ancres arabes dans 2 fichiers sur 7 ; STS17 a 250 paires ar-ar. |
| **6. Meilleur dataset pour le français** | **STS17 fr-en** | Seule occurrence de contenu français (250 paires French-English) ; ailleurs peu représenté. |
| **7. Meilleur dataset pour l'anglais** | **MIRACL + WikiMatrix + STS17** | Anglais bien couvert dans tous les datasets (75% de MIRACL, 100% de WikiMatrix, 75% de STS17). |
| **8. Le meilleur dataset pour PDF NLP Assistant** | **MIRACL** | Le seul adapté à l'entraînement de modèles de retrieval dense pour le projet. |

---

## 2. Candidats retenus (3 maximum)

| Rang | Dataset | Note /10 | Rôle recommandé |
|---|---|---|---|
| 1 | **MIRACL** | **7.5** | Dataset principal (retrieval + embeddings) |
| 2 | **WikiMatrix** | **6.5** | Enrichissement cross-lingual (paires parallèles) |
| 3 | **STS17** | **5.5** | Benchmark evaluation similarité (usage test uniquement) |

---

## 3. Dataset principal : MIRACL

### 3.1 Pourquoi ce choix

1. **Volume massif** : 1 049 167 triplets anchor/positive/negative — le plus grand corpus disponible pour l'entraînement de modèles de retrieval dense.
2. **Multilingue arabe/anglais** : Certains fichiers contiennent exclusivement des ancres arabes, d'autres anglais — couverture des deux langues du projet.
3. **Adapté aux fonctions du projet** : Format triplet directement compatible avec Contrastive Learning, Triplet Loss, Multiple Negatives Ranking Loss — les trois méthodes d'entraînement identifiées pour PDF NLP Assistant.
4. **Compatibilité Deep Learning** : Formats convertibles en datasets Hugging Face / SentenceTransformers (paraphrase-multilingual-MiniLM, multilingual-e5, BGE-M3, LaBSE).
5. **Tâches couvertées** : Dense Retrieval, Semantic Search, Contrastive Learning, Triplet Loss, Multiple Negatives Ranking Loss.

### 3.2 Configuration à utiliser

- **Arabe** : fichiers `train-00002-of-00003.parquet` et `train-00002-of-00003 (1).parquet` (ancres en arabe, ratio arabe 1.0).
- **Anglais** : fichiers `train-00000-of-00001.parquet`, `train-00000-of-00003.parquet`, `train-00001-of-00003.parquet` et `train-00001-of-00003 (1).parquet` (ancres en latin/anglais).
- **Format** : Triplets (anchor, positive, negative) → convertible en datasets SentenceTransformers `InputExample` avec `anchor/positive/negative`.
- **Loss functions** : Triplet Loss, MarginLoss, Multiple Negatives Ranking Loss (MNRL).

### 3.3 Prétraitements recommandés

- **Filtrage langue** : détecter la langue par contenu (caractères arabes `[\u0600-\u06FF]`) et filtrer selon les besoins (arabe seulement, anglais seulement, ou mixte).
- **Nettoyage** : supprimer les URLs résiduelles, caractères de contrôle, si présents.
- **Formatage SBERT** : convertir les triplets en `InputExample(texts=[anchor, positive, negative])` pour SentenceTransformers.
- **Batch size** : recommandé 32-128 selon GPU ; CPU possible mais plus lent.
- **Modèles** : Sentence-BERT, BGE-M3, multilingual-e5, LaBSE pour multilingualité arabe/anglais.

### 3.4 Limites à assumer

- **Pas de splits officiels** : tout le dataset porte le nom `train*` ; toutsplit devra être fait manuellement (80/10/20 ou 90/10/10).
- **Couverture arabe inégale** : seulement 2 fichiers sur 7 ont des ancres arabes ; prévoir un filtrage si seule l'arabe est souhaitée.
- **Qualité des négatives variable** : selon les fichiers, certains négatifs sont de meilleurs distracteurs que d'autres.
- **Pas de métadonnées de langue** : la langue doit être détectée par le contenu texte.
- **1M triplets mais volume utilisable peut être moindre** après filtrage et nettoyage.

---

## 4. Dataset de réserve : WikiMatrix

**Rôle :** enrichissement cross-lingual et génération de paires parallèles.

**Pourquoi pas principal :**
- Pas de scores de similarité : seulement alignement bilingue.
- La column `non_english` peut contenir plusieurs langues (identification requise).
- Pas directement adaptée au format retrieval entraînement.

**Usage acceptable :** comme données supplémentaires pour entraîner des modèles de cross-lingual embeddings, après détection et filtrage de la langue arabe/fréquente.

---

## 5. Dataset de test : STS17

**Pourquoi pas pour entraînement :**
- 1 000 paires seulement — volume insuffisant pour entraîner des modèles d'embeddings.
- Benchmark par définition : usage evaluation seulement.
- Couverture linguistique fragmentée (chaque fichier a une combinaison différente).

**Usage acceptable uniquement :** comme benchmark de test pour évaluer la qualité des embeddings entraînés sur MIRACL et WikiMatrix, en calculant la corrélation Spearman/Pearson entre les scores du modèle et les scores humains STS17 (0-5).

---

## 6. Ce qui manque au projet (à acquérir plus tard, hors périmètre actuel)

> Ces éléments ne sont **pas** dans `DATASETS/EMBEDDINGS/` et n'ont pas été téléchargés. Liste pour la feuille de route.

1. **Un corpus de textes bruts en arabe** pour entraîner Word2Vec/FastText/GloVe (non disponible dans ces formats structurés).
2. **Un dataset français plus complet** de similarité sémantique ( STS17 ne contient que 250 paires fr-en).
3. **Un dataset de retrieval multi-langue entraînable** avec splits train/val/test officiels.
4. **Vérification des licences et de la provenance** — actuellement **Non vérifiée** pour les 3 datasets.

---

## 7. Plan d'action recommandé

1. **Entraîner sur MIRACL** : utiliser les triplets anchor/positive/negative avec SentenceTransformers (paraphrase-multilingual-MiniLM ou BGE-M3) et Triplet Loss / Multiple Negatives Ranking Loss.
   - Filtrage langue optionnel selon les besoins (arabe/anglais/mixte).
   - Batch size 32-128, GPU recommandé.
   - Convertir en format `InputExample` pour compatibility Hugging Face.

2. **Utiliser WikiMatrix pour cross-lingual** : détecter la langue dans la column `non_english` et filtrer arabes/fréquentes pour enrichir les représentations multilingues.
   - Détection par ratio caractères arabes/latin.
   - Alignement English ↔ arabe/frçais pour enrichir les embeddings.

3. **Évaluer sur STS17** : calculer la corrélation entre les scores de similarité cosine des embeddings entraînés et les scores humains STS17 (0-5) pour évaluer la qualité.
   - Usage evaluation seulement, pas d'entraînement.

4. **Ne surtout pas utiliser** STS17 pour entraîner des modèles (trop peu de données).

5. **Compléter plus tard** :
   - Corpus de textes bruts pour Word2Vec/FastText/GloVe.
   - Dataset français complet de similarité sémantique.
   - Dataset retrieval complit avec splits train/val/test officiels.

---

## 8. Classement final

| Rang | Dataset | Note /10 | Rôle |
|---|---|---|---|
| 1 | MIRACL | 7.5 | Dataset principal (retrieval + embeddings) |
| 2 | WikiMatrix | 6.5 | Enrichissement cross-lingual |
| 3 | STS17 | 5.5 | Benchmark evaluation similarité |

**Meilleur choix pour le projet PDF NLP Assistant : MIRACL** — c'est le seul dataset qui permette d'entraîner des modèles de retrieval dense avec 1M triplets, couverture arabe/anglais, et compatibilité avec les méthodes Contrastive Learning, Triplet Loss et Multiple Negatives Ranking Loss identifiées pour le projet.

---

## 9. Conclusion en une phrase

> **MIRACL** est le dataset principal recommandé pour le projet PDF NLP Assistant (1M triplets, arabe/anglais, adapté au Contrastive Learning et Triplet Loss) ; **WikiMatrix** enrichit en cross-lingual et **STS17** sert de benchmark evaluation ; aucun dataset ne couvre simultanément les trois objectifs, et les trois doivent être conservés avec des rôles distincts.
