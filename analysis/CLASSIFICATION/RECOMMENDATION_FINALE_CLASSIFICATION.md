# Recommandation finale — Classification de documents PDF

**Projet :** PDF NLP Assistant — Intelligent PDF Processing Platform
**Date :** 2026-12-11
**Périmètre :** `DATASETS/CLASSIFICATION/` (3 datasets, 4 fichiers, 129 401 exemples, 256,407 Mo)

---

## 1. Réponse directe

| Question | Recommandation | Justification courte |
|---|---|---|
| **1. Meilleur dataset pour la classification de documents PDF** | **Multilingual Document Classification** | Seul dataset avec labels de type de document (17 types v1, 25 types v2), mais sans facture/contrat/formulaire et labels probablement automatiques. |
| **2. Meilleur dataset pour la classification thématique** | **Multilingual Document Classification** (26 domaines) ou **Arabic News Classification** (4 thèmes arabes) | Selon que l'on cherche les 26 domaines généraux ou des thèmes arabes précis et équilibrés. |
| **3. Meilleur dataset pour l'arabe** | **Arabic News Classification** | 28 000 exemples arabes, 4 classes équilibrées, texte propre, 0 bruit OCR, mais tâche thématique uniquement. |
| **4. Meilleur dataset pour le français** | **Multilingual Document Classification** (fra_Latn, 1 000 exemples) | Seul dataset français présent avec labels de type/domaine ; méthode d'annotation Non vérifiée. |
| **5. Meilleur dataset pour l'anglais** | **Aucun dataset anglais natif** — Options : Silent Witness en (469, natif mais tâche violations) ou Multilingual via 'translated' (traduction auto). | Pas de source `eng_` présente ; l'anglais n'existe que via traduction automatique dans Multilingual. |
| **6. Meilleur dataset multilingue** | **Multilingual Document Classification** | 100 langues, 1 000 exemples chacune, riche en métadonnées (domaine, type doc, Bloom, éducation, etc.). |
| **7. Dataset le plus adapté à un projet étudiant avec ressources limitées** | **Arabic News Classification** | 28 000 exemples, 40 Mo, 4 classes, TF-IDF/SVM sans GPU requis ; Silent Witness (1 401, trilingue) mais fuite et bruit OCR. |

---

## 2. Candidats retenus (3 maximum)

| Rang | Dataset | Note /10 | Rôle recommandé |
|---|---|---:|---|
| 1 | **Multilingual Document Classification** | **6,38** | Dataset principal (type de document + domaine + multilingue) |
| 2 | **Arabic News Classification** | **5,86** | Référence thématique arabe (4 classes, équilibré, propre) |
| 3 | **Silent Witness** | **4,94** | Complément multi-label ar/fr/en (après correction fuite) |

---

## 3. Dataset principal : Multilingual Document Classification

### 3.1 Pourquoi ce choix

1. **Couverture type de document** : 17 types v1 (Legal, Government, Academic/Research, News, Reference, ...) et 25 types v2 (News Article, Knowledge Article, Product Page, Tutorial, Q&A Forum, ...). C'est le seul dataset avec des étiquettes de type de document, bien qu'absente facture/contrat/formulaire.
2. **Multilingue étendu** : 100 langues, chacune avec exactement 1 000 exemples. Couverture arabe (9 variantes) et française (fra_Latn).
3. **Richesse métadonnées** : 25 colonnes supplémentaires (nvidia_domain, bloom_cognitive_primary/secondary, bloom_knowledge_primary/secondary, educational_level_primary/secondary, fdc_primary/secondary, reasoning_depth_primary/secondary, missing_content_primary/secondary, extraction_artifacts_primary/secondary, technical_correctness_primary/secondary). Très riche pour de l'exploration.
4. **Taille suffisante** : 100 000 exemples, 212,6 Mo ; suffisant pour entraîner des modèles BERT/XLM-R avec troncature.
5. **Compatibilité ML/DL** : TF-IDF + linéaires très efficaces ; BERT/XLM-R/mBERT compatibles avecmulti-tâche (têtes séparées).

### 3.2 Configurations à utiliser

- **Arabe** : sous-ensemble `arb_Arab`, `ary_Arab`, `arz_Arab`, `ars_Arab`, `ckb_Arab`, `fas_Arab`, `pbt_Arab`, `snd_Arab`, `urd_Arab` (chaque code 1 000 exemples).
- **Français** : sous-ensemble `fra_Latn` (1 000 exemples).
- **English (via traduction)** : utiliser la colonne `translated` (100 000 exemples, auto-traduite de `original`). **Ne pas utiliser** comme anglais natif.
- **Cible principale** : `nvidia_domain` (26 domaines) ou `doc_type_v1_primary` (17 types) ou `doc_type_v2_primary` (25 types).

### 3.3 Prétraitements recommandés

- **Nettoyage bruit** : retirer 81 `U+FFFD`, 323 balises HTML, 7 308 URL selon le cas.
- **Troncature** : 389 originaux > 512 mots et 4 163 > 1 024 mots ; prévoir `max_length=512` ou `chunking` pour BERT/XLM-R.
- **Traduction anglaise** : la colonne `translated` existe mais est auto-traduite ; ne pas l'utiliser comme données anglaises natives pour l'entraînement, mais possible comme données de test externe.
- **Déséquilibre labels** : prévoir des poids de classe ou échantillonnage (domaine 40x, type de document jusqu'à 49 134:1).
- **Vérification labels** : ces derniers sont très probablement automatiques ; toute utilisation doit être validée par un humain en amont.

### 3.4 Limites à assumer

- **Pas de français natif** : 1 000 `fra_Latn` mais labels probablement automatiques.
- **Pas d'anglais natif** : uniquement via `translated` (auto-traduction).
- **Pas de facture/contrat/formulaire** : les types de document s'arrêtent à des étiquettes génériques (Legal, Government, Academic/Research, News, Reference...).
- **Labels Non vérifiés** : méthode d'annotation automatique non validée humainement.
- **Aucun split officiel** : tout entraînement nécessitera un découpage manuel pour éviter le leakage.

---

## 4. Dataset de réserve : Arabic News Classification

**Rôle :** référence thématique arabe.

**Pourquoi ne pas l'utiliser comme principal :**
- Arabe uniquement ; pas de français, pas d'anglais.
- Pas de types de document (facture, contrat, formulaire).
- Un seul fichier, pas de splits fournis.
- Seulement 4 classes (politique, économie, santé, sport).

**Usage acceptable :** comme corpus de test/évaluation arabe, ou comme données thématiques additionnelles à côté de Multilingual.

---

## 5. Dataset complémentaire : Silent Witness

**Rôle :** **non recommandé** comme dataset principal ; à garder seulement comme test multilingue rapide après correction de la fuite.

**Pourquoi :**
- Fuite documentaire 100 % (tous les doc test dans train) — à re-split impératif par `doc_id`.
- 52,6 % de bruit OCR (5+ répétés) — nécessite nettoyage lourd.
- 1 401 passages seulement, trop peu pour un entraînement sérieux.
- Tâche hors périmètre (violations droits humains).
- Méthode d'annotation Non vérifiée.

**Usage acceptable uniquement :** après ré-aménagement du split (retrait des 22 doc en double) et nettoyage OCR, comme petit jeu de test multilingue (ar/fr/eng) pour vérifier la robustesse du modèle.

---

## 6. Ce qui manque au projet (à acquérir plus tard, hors périmètre actuel)

> Ces éléments ne sont **pas** dans `DATASETS/CLASSIFICATION/` et n'ont pas été téléchargés. Liste pour la feuille de route.

1. **Un dataset français NER/document dédié** (facture, contrat, formulaire, décision administrative) — actuellement **absent**.
2. **Un dataset anglais natif de classification documentaire/thématique** — actuellement **absent** (Seul Silent Witness en natif, mais tâche étroite).
3. **Une source de types de documents administratifs** (facture, contrat, formulaire, reçu, bon de commande) — absente des 3 datasets.
4. **Vérification des licences et de la provenance** — actuellement **Non vérifiée** pour les 3 datasets.

---

## 7. Plan d'action recommandé

1. **Entraîner sur Multilingual Document Classification** en utilisant `doc_type_v1_primary` ou `doc_type_v2_primary` comme cible principale.
   - Nettoyer les 7 308 URL / 323 HTML selon le cas.
   - Appliquer des poids de classe ou échantillonnage pour contrebalancer l'équilibre des labels.
   - Tronquer à 512 mots (389 exemples > 512) ou utiliser `chunking`.
   - Évaluer en externe sur Arabic News Classification (arabe) et Silent Witness (après ré-split).

2. **Construire un split externe** à partir de Silent Witness :
   - Retirer les 22 `doc_id` du test qui apparaissent aussi dans le train.
   - Nettoyer le bruit OCR (5+ répétés, 391 caractères de contrôle).
   - Utiliser comme jeu de test multilingue (ar/fr/eng).

3. **Utiliser Arabic News Classification** comme :
   - Jeu d'évaluation externe en arabe.
   - Données thématiques additionnelles (politique, économie, santé, sport).

4. **Ne surtout pas utiliser** Silent Witness en l'état pour l'entraînement (fuite 100 %).

5. **Compléter plus tard** :
   - Dataset français facture/contrat/formulaire.
   - Dataset anglais natif classification documentaire.
   - Validation humaine des labels Multilingual.

---

## 8. Classement final

| Rang | Dataset | Note /10 | Rôle |
|---|---|---:|---|
| 1 | Multilingual Document Classification | 6,38 | Dataset principal |
| 2 | Arabic News Classification | 5,86 | Référence thématique arabe |
| 3 | Silent Witness | 4,94 | Complément multi-label (après correction fuite) |

**Meilleur choix pour le projet PDF NLP Assistant : Multilingual Document Classification** — c'est le seul dataset qui propose à la fois des labels de type de document et une couverture multilingue (arabe + français), même s'il présente des limites (pas d'anglais natif, labels auto-probables, pas de facture/contrat/formulaire).

---

## 9. Conclusion en une phrase

> **Multilingual Document Classification** est le dataset principal recommandé pour le projet (couverture type de document + domaine + 100 langues), à utiliser en complément avec **Arabic News Classification** pour la thématique arabe ; **Silent Witness** ne doit être utilisé qu'après correction majeure de la fuite documentaire et nettoyage OCR, en tant que test multilingue externe.
