# Recommandation finale — Datasets NER

**Projet :** PDF NLP Assistant — Intelligent PDF Processing Platform
**Date :** 2026-12-11
**Périmètre :** `DATASETS/NER/` (3 datasets, 5 configurations, 12 fichiers, 95 272 lignes, 1 105 626 tokens, 16,312 Mo)

---

## 1. Réponse directe

| Question | Recommandation | Justification courte |
|---|---|---|
| **1. Meilleur dataset pour l'arabe** | **OpenNER 1.0 — configuration arabe** | 73 853 tokens, 4 types (dont MISC), 0 BIO invalide, **train/dev/test** complets, texte journalistique. |
| **2. Meilleur dataset pour le français** | **Aucun dataset présent — Non vérifié** | Le dossier ne contient **aucun** corpus français ; les fichiers `(1)` d'OpenNER sont **roumains**. |
| **3. Meilleur dataset pour l'anglais** | **OpenNER 1.0 — configuration anglaise** | Seul corpus anglais présent : 254 825 tokens, 16 621 séquences, 3 classes, 0 BIO invalide. |
| **4. Meilleur dataset global** | **OpenNER 1.0** | Seul dataset multi-langue cible (ar + en) avec splits complets et format HF natif (note 7,30/10). |
| **5. Dataset le plus adapté à l'application PDF** | **OpenNER 1.0 (arabe + anglais)** | Phrases journalistiques proches de documents réels, MISC en arabe, splits exploitables. |
| **6. Dataset principal** | **OpenNER 1.0** | Meilleur compromis langues × classes × qualité × adaptation PDF. |

---

## 2. Candidats retenus (3 maximum)

| Rang | Dataset | Note /10 | Rôle recommandé |
|---|---|---:|---|
| 1 | **OpenNER 1.0** | **7,30** | **Dataset principal** (arabe + anglais) |
| 2 | WikiANN | 5,00 | Réserve : test externe arabe **après déduplication stricte** |
| 3 | ANERCorp | 4,65 | Complément : **benchmark/test arabe** de haute précision |

---

## 3. Dataset principal : OpenNER 1.0

### 3.1 Pourquoi ce choix

1. **Deux langues cibles couvertes** : arabe (73 853 tokens) et anglais (254 825 tokens), soit **328 678 tokens utiles**.
2. **Splits complets** en ar et en : train / dev / test — indispensable pour entraîner et évaluer sans découpage manuel.
3. **Qualité technique irréprochable** : 0 null, 0 token vide, 0 désalignement, **0 label BIO invalide**, doublons faibles.
4. **Adaptation PDF** : phrases de prose journalistique (longueur moyenne 12–30 tokens), bien plus proches de documents réels que les titres Wikipédia de WikiANN.
5. **Format Hugging Face natif** (`tokens` + `ner_tags`), conversion immédiate vers BERT/AraBERT/XLM-R.
6. **MISC présent en arabe** (2 511 spans), utile pour les entités diverses des PDF.

### 3.2 Configuration à utiliser en priorité

- **Arabe** : `train-00000-of-00001.parquet`, `dev-00000-of-00001.parquet`, `test-00000-of-00001.parquet` (fichiers **sans suffixe**).
  - 4 classes : PER, LOC, ORG, MISC.
  - 2 643 séquences, 73 853 tokens.
- **Anglais** : `train-... (2).parquet`, `dev-... (1).parquet`, `test-... (2).parquet`.
  - 3 classes : PER, LOC, ORG.
  - 16 621 séquences, 254 825 tokens.

### 3.3 Prétraitements recommandés

- **Arabe** : normaliser de façon cohérente à l'entraînement **et** à l'inférence (hamza, alef maqsura, ta marbuta), puisque OpenNER ar est déjà sans tashkeel/tatweel.
- **BERT/AraBERT/XLM-R** : aligner les labels sur les subwords (`-100` pour les continuations), tronquer à 128/256 tokens.
- **Dédoublonner** les 832 doublons anglais avant entraînement pour éviter la sur-représentation.
- **Filtrer** les URL résiduelles anglaises (132 / 39 / 39) si elles ne sont pas pertinentes pour les PDF.

### 3.4 Limites à assumer

- **Pas de français** : OpenNER ne résout pas la couverture française du projet.
- **Pas de DATE / TIME / MONEY / PERCENT / QUANTITY en ar/en** : ces classes ne sont annotées qu'en roumain.
- **Schéma déclaré (115 labels) ≠ classes réellement annotées** : ne pas supposer que les classes numériques existent en ar/en.
- **Nom officiel des configurations : Non vérifié** (identification par langue).

---

## 4. Dataset de réserve : WikiANN

**Rôle :** test externe arabe **uniquement après déduplication stricte**.

**Pourquoi ne pas l'utiliser pour l'entraînement :**
- **Fuite inter-splits majeure** : 1 387 (train∩val), 1 454 (train∩test), 911 (val∩test) → toute métrique serait gonflée artificiellement.
- **Doublons internes** : 2 295 / 681 / 706.
- **Phrases-titres très courtes** (~6,4 tokens) : distribution très différente des PDF.
- **3 classes seulement** (PER/ORG/LOC), pas de MISC.

**Usage acceptable :** après déduplication et retrait des phrases partagées entre splits, comme **jeu de test externe** pour vérifier la robustesse du modèle arabe.

---

## 5. Dataset complémentaire : ANERCorp

**Rôle :** **benchmark / test arabe** de haute précision, **pas** corpus d'entraînement principal.

**Pourquoi :**
- Annotations arabes propres, prose journalistique réelle, 4 types (PERS/LOC/ORG/MISC).
- **Un seul split (`test`)** : impossible d'entraîner proprement.
- **Token-level** sans frontières de phrase : nécessite une segmentation manuelle (par `.`).
- **74 `I-` orphelins** (0,3 %) à corriger avant usage.
- 25 008 tokens seulement.

**Usage recommandé :** évaluation externe du modèle arabe (si l'on accepte de retirer les 74 orphelins ou de les traiter), ou données additionnelles après segmentation et fusion prudente avec OpenNER ar.

---

## 6. Datasets / configurations à écarter

| Élément écarté | Raison |
|---|---|
| **OpenNER 1.0 — configuration roumaine** | **Hors langues cibles** (roumain), **sans split dev**, 165 séquences > 128 tokens. Riche en classes (DATE/MONEY/QUANTITY) mais inexploitable pour un projet ar/fr/en. |
| **WikiANN pour l'entraînement** | Fuite inter-splits majeure + phrases trop courtes + 3 classes. Conservé seulement comme test externe après déduplication. |

---

## 7. Ce qui manque au projet (à acquérir plus tard, hors périmètre de cette analyse)

> Ces éléments ne sont **pas** dans `DATASETS/NER/` et n'ont pas été téléchargés. Ils sont listés pour la feuille de route.

1. **Un dataset français NER** (ex. WikiNER-fr, FTB, ANETAC) — actuellement **absent**.
2. **Une source DATE / TIME / MONEY / PERCENT / QUANTITY en arabe et en anglais** — actuellement **absente** (seul le roumain les annote partiellement, sans TIME ni PERCENT).
3. **Vérification des licences et de la provenance** — actuellement **Non vérifiée**.

---

## 8. Plan d'action recommandé

1. **Entraîner la base arabe** sur OpenNER ar (train/dev/test) avec AraBERT ou XLM-R ; évaluer sur le test OpenNER ar.
2. **Entraîner la base anglaise** sur OpenNER en avec BERT/mBERT/XLM-R.
3. **Évaluer en externe** sur ANERCorp (arabe) après traitement des 74 orphelins.
4. **Construire un test externe propre** à partir de WikiANN ar : dédupliquer et retirer les phrases partagées entre splits.
5. **Compléter plus tard** avec un corpus français et une source de classes numériques (DATE/MONEY/QUANTITY), hors périmètre actuel.
6. **Ne pas utiliser** la configuration roumaine ni WikiANN brut pour l'entraînement.

---

## 9. Conclusion en une phrase

> **OpenNER 1.0** est le dataset principal recommandé (arabe + anglais, 328 678 tokens utiles, splits complets, qualité propre, adapté aux documents) ; **ANERCorp** sert de benchmark arabe et **WikiANN** de test externe après déduplication ; **le français et les classes DATE/TIME/MONEY/PERCENT/QUANTITY restent à couvrir par des sources absentes du dossier**.
