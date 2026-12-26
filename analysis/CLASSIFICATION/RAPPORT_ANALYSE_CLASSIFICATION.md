# Audit technique — Datasets de text/classification

**Projet :** PDF NLP Assistant — Intelligent PDF Processing Platform
**Objet :** Audit complet des datasets de classification présents dans `DATASETS/CLASSIFICATION/`
**Date :** 2026-12-11
**Outils :** Python 3.12.10, pyarrow 26.0.1, numpy

> **Règles respectées :** aucun entraînement lancé, aucun fichier original modifié ou supprimé, aucun dataset téléchargé, aucune statistique fabriquée. Les informations non vérifiables sont explicitement marquées **« Non vérifié »**.

---

## 0. Synthèse exécutive

| Indicateur | Valeur vérifiée |
|---|---|
| Datasets distincts | **3** (Arabic News Classification, Multilingual Document Classification, Silent Witness) |
| Fichiers analysés | **4** (1 Parquet×3 + 2 .txt) |
| Exemples totaux | **129 401** |
| Taille totale | **256,407 Mo** |
| Langues présentes | arabe, français, anglais (et 100 autres dans Multilingual) |
| Tâches de classification | mono-étiquette multiclasses, multi-tâche, multi-label |
| Nombre de classes | 4 + 11 + (26 domaines + 17+ types doc + taxonomies) |
| **Dataset principal recommandé** | **Multilingual Document Classification** (type de document + domaine + multilingue) |

**Trois points structurants :**

1. **Silent Witness souffre d'une fuite documentaire majeure** : les 22 documents de test apparaissent **aussi** dans le train (100 % de chevauchement), rendant toute métrique d'évaluation artificiellement optimiste sans ré-aménagement du split.
2. **Aucun dataset ne contient de labels de type "document administratif"** (facture, contrat, formulaire) au sens du projet. Les types de document présents sont des étiquettes génériques (News/Editorial, Reference, Promotional, etc.).
3. **Multilingual Document Classification ne contient **aucun** anglais natif** : la colonne `translated` est une traduction automatique de `original` ; aucune source `eng_*` n'existe. Seuls le Silent Witness et les traductions automatiques fournissent de l'anglais.

---

## 1. Inventaire réel des fichiers

Tous les fichiers listés ci-dessous ont été ouverts et lus intégralement.

| Dataset | Fichier | Format | Lignes / Exemples | Colonnes clés |
|---|---|---|---|---|
| Arabic News Classification | `DATASETS/CLASSIFICATION/Arabic News Classification/0000.parquet` | Parquet, colonnes `title`, `content`, `category` | **28 000** | 3 colonnes |
| Multilingual Document Classification | `DATASETS/CLASSIFICATION/Multilingual Document Classification/0000.parquet` | Parquet, 25 colonnes dont `original`, `translated`, `language`, `nvidia_domain`, `doc_type_v1_primary`, etc. | **100 000** | 25 colonnes |
| Silent Witness | `DATASETS/CLASSIFICATION/Silent Witness/train.txt` + `test.txt` | JSON array (1 objet par passage) stocké dans .txt | **1 401** (1 243 train + 158 test) | 11 colonnes (passage_id, doc_id, language, text, labels, confidence, synthetic, source_org, geographic_scope, page_image, __split__) |

> **Format des fichiers** : tous ont été lus via `pyarrow.parquet` pour les .parquet et `json.load(encoding="utf-8")` pour les .txt. Aucun fichier README, LICENSE ou métadonnée de provenance n'est présent.

---

## 2. Analyse par dataset

### 2.1 Arabic News Classification

| Caractéristique | Valeur |
|---|---|
| Format | Parquet, colonnes `title` (string), `content` (string), `category` (string) |
| Tâche | **Classification mono-étiquette multiclasses** : 4 classes seulement |
| Classes | Politique (7 000), Économie (7 000), Santé (7 000), Sport (7 000) |
| Langue | Arabe uniquement (tous les tokens contiennent des caractères `[\u0600-\u06FF]`) |
| Tokens | 28 000 exemples |
| Longueur moyenne | 279 mots par contenu (médiane 236), 10.59 mots par titre |
| Longueur max | 3 700 mots (contenu), 35 mots (titre) |
| Nulls / vides | 0 null, 0 titre vide, 0 contenu vide |
| Doublons | 41 exacts, 89 normalisés (à dédupler avant tout split) |
| Script | 80,1 % de caractères arabes, 0,3 % de latin, 0 caractère de remplacement, 0 caractère de contrôle |
| Qualité | Aucune faille BIO (format non applicable), texte arabe propre, faible bruit |
| Fuite inter-splits | **Non applicable** (un seul fichier, pas de splits fournis) |
| Méthode d'annotation | **Non vérifié** (aucun README/LICENSE ; labels probablement issus des rubriques éditoriales) |

**Limites :** aucune classe DATE/TIME/MONEY/PERCENT/QUANTITY ; pas de splits ; seulement 4 thèmes, pas de type de document.

---

### 2.2 Multilingual Document Classification

| Caractéristique | Valeur |
|---|---|
| Format | Parquet, colonnes : `id`, `translated`, `original`, `language`, `nvidia_domain`, `bloom_cognitive_primary`, `bloom_knowledge_primary`, `educational_level_primary`, `doc_type_v1_primary`, `doc_type_v2_primary`, `fdc_primary`, et 15 autres métadonnées automatiques |
| Tâche | **Multi-tâche** : chaque colonne est une cible d'annotation indépendante (domaine, type de document, taxonomy Bloom, niveau éducatif, etc.) |
| Langues | **100 langues** différentes, chacune avec exactement 1 000 exemples |
| Français | `fra_Latn` : 1 000 exemples |
| Arabe | `arb_Arab`, `ary_Arab`, `arz_Arab`, `ars_Arab`, `ckb_Arab`, `fas_Arab`, `pbt_Arab`, `snd_Arab`, `urd_Arab` : 1 000 chacun (9 variantes arabes, 1 000 × 9 = 9 000 textes arabes) |
| Anglais | **Aucune source native** ; seul `translated` (traduction auto) existe |
| Classes / cibles | 26 domaines (News, People_and_Society, ..., Real_Estate) ; 17 types de document v1 (News/Editorial, Reference, Promotional, ...) ; 25 types de document v2 (News Article, Knowledge Article, Product Page, ...) ; 6 valeurs Bloom cognitive ; 4 valeurs Bloom connaissance ; 5 niveaux éducatifs ; etc. |
| Nulls | 364 nulls sur `bloom_cognitive_primary`, 3 sur `doc_type_v1_primary`, 341 sur `fdc_primary`, etc. |
| Longueur | Original : moyenne 195 mots (min 1, max 24 527) ; Translated : moyenne 237 mots (min 7, max 19 530) |
| Doublons | 0 id duplicata, 0 original exact, 0 traduit exact |
| Qualité | 81 caractères `U+FFFD`, 323 balises HTML, 7 308 URL, 2,1 % de lignes avec 5+ caractères répétés (bruit OCR) |
| Fuite inter-splits | **Non applicable** (un seul fichier, pas de splits fournis) |
| Méthode d'annotation | **Non vérifié** : métadonnées `nvidia_domain`, `bloom_*`, `fdc_*`, `reasoning_depth`, `technical_correctness`, `extraction_artifacts` sont très probablement générées automatiquement par un pipeline, non annotées manuellement. |

**Limites :** pas d'anglais natif ; labels auto-générés non validés ; pas de splits ; étiquettes de type de document génériques (pas de facture/contrat/formulaire) ; fort déséquilibre entre les labels (domaine 40x, type de document 49 134:1) ; 389 textes > 1 024 mots.

---

### 2.3 Silent Witness

| Caractéristique | Valeur |
|---|---|
| Format | JSON array stocké dans des fichiers `.txt` (`train.txt`, `test.txt`) |
| Tâche | **Classification multi-label** : 1 à 8 labels par passage, 11 catégories possibles |
| Langues | Arabe (435 passages), Français (497), Anglais (469) — tous les trois dans le même corpus |
| Classes | 11 catégories de violations des droits humains : DISCRIMINATION, FAIR_TRIAL_VIOLATION, TORTURE_ILL_TREATMENT, ARBITRARY_DETENTION, DISPLACEMENT_FORCED, SEXUAL_GENDER_BASED_VIOLENCE, EXTRAJUDICIAL_KILLING, ENFORCED_DISAPPEARANCE, FREEDOM_OF_ASSEMBLY, FREEDOM_OF_EXPRESSION, ENVIRONMENTAL_RIGHTS |
| Documents train / test | 1 243 passages train / 158 passages test |
| Longueur moyenne | 297 mots (min 35, max 1 219) |
| Labels | 11 catégories, moyenne 4,08 labels par passage |
| Doublons | 0 passage exact dupliqué |
| Fuite documentaire | **MAJEURE** : 22/22 documents de test (`doc_id`) apparaissent aussi dans le train (100 %) |
| Script | 52,6 % des passages contiennent 5+ caractères répétés (bruit OCR), 391 caractères de contrôle, arabe dégradé par OCR |
| Synthetic | `synthetic` = `False` pour tous les passages (non vérifié) |
| Confidence | `confidence` = `high` pour tous (non vérifié) |
| Source org | OHCHR (386), Amnesty (250), FIDH (191), HRW (416) |
| Méthode d'annotation | **Non vérifié** : champs `confidence` et `synthetic` fournis mais aucune documentation d'annotation ; contenu issu de rapports officiels (OHCHR, Amnesty, FIDH, HRW) |

**Limites :** fuite documentaire 100 % ; tâche hors périmètre du projet (violations droits humains vs type/document/thème PDF) ; bruit OCR important ; seulement 1 401 passages.

---

## 3. Analyse statistique

### 3.1 A. Statistiques générales

| Dataset | Exemples | Mots moy. contenu | Mots moy. titre | Min | Max | Médiane |
|---|---:|---:|---:|---:|---:|---:|
| Arabic News Classification | 28 000 | 279,1 | 10,59 | 17 | 3 700 | 236,0 |
| Multilingual Document Classification | 100 000 | 195,08 | 237,24 | 1 | 24 527 | 148,0 / 181,0 |
| Silent Witness | 1 401 | 296,9 | — | 35 | 1 219 | 277,0 |

### 3.2 B. Distribution des classes

**Arabic News Classification :** Parfaitement équilibrée — 7 000 par classe (25 % chacune) : Politique, Économie, Santé, Sport.

**Multilingual Document Classification :**
- `nvidia_domain` : 26 classes, de 12 896 (News, 12,9 %) à 320 (Adult, 0,32 %)
- `doc_type_v1_primary` : 18 classes, majorité News/Editorial (49,13 %)
- `doc_type_v2_primary` : 25 classes, majorité News Article (39,27 %)
- `bloom_cognitive_primary` : 7 classes, majoritaire Understand (75,9 %)
- Langues : parfaitement équilibrées — 1 000 chacune

**Silent Witness :** Multi-label déséquilibré — DISCRIMINATION 1 169 fois (83,4 %) vs ENVIRONMENTAL_RIGHTS 57 fois (4,1 %) ; moyenne 4,09 labels par passage.

### 3.3 C. Analyse linguistique

| Dataset | Langue arabe | Langue française | Langue anglaise |
|---|---:|---:|---:|
| Arabic News Classification | 80,1 % des caractères ; 0 % latin dominant | Non présent | Non présent |
| Multilingual Document Classification | 6,2 % des caractères originaux (sous-set arb_Arab) ; 43,2 % des caractères traduits | `fra_Latn` : 1 000 exemples ; caractères latins dominants dans `original` et `translated` | **Aucune source native** ; `translated` est du auto-traduction ; ratio stop-words anglais moyen 0,256 |
| Silent Witness | 19,7 % des caractères ; ratio arabe/latin mixte | 497 passages natifs ; ratio stop-words français | 469 passages natifs ; ratio stop-words anglais |

**Observations clés :**
- Arabic News : arabe standard (MSA), pas de dialecte marqué, pas de mélange langues.
- Multilingual : `original` arabe contient du tashkeel minimal, `translated` anglophone a 0,256 ratio stop-words (beaucoup moins que du natif). Le français `fra_Latn` est présent avec 1 000 exemples.
- Silent Witness : arabe et français et anglais sont tous les trois natifs dans des proportions presque égales (435/497/469) ; mais le texte arabe présente 52,6 % de bruit OCR (5+ répétés).

---

## 4. Adaptation au projet PDF

### 4.1 Classification de documents

| Dataset | Peut-il identifier le type d'un PDF ? | Types supportés |
|---|---|---|
| Arabic News Classification | **Non** | Uniquement 4 thèmes (politique, économie, santé, sport) |
| Multilingual Document Classification | **Partiellement** | 17 types v1 (News/Editorial, Reference, Promotional, Legal, Academic/Research, ...) et 25 types v2 (News Article, Knowledge Article, Product Page, Tutorial, Q&A Forum, ...). **Absent** : facture, contrat, formulaire, décision administrative. |
| Silent Witness | **Non** | Tâche = violations droits humains, pas type/document. |

### 4.2 Classification thématique

| Dataset | Domaines couverts |
|---|---|
| Arabic News Classification | Politique, Économie, Santé, Sport |
| Multilingual Document Classification | 26 domaines : News, People_and_Society, Sensitive_Subjects, Arts_and_Entertainment, Sports, Travel_and_Transportation, Law_and_Government, Health, Jobs_and_Education, Food_and_Drink, Business_and_Industrial, Science, Computers_and_Electronics, Internet_and_Telecom, Books_and_Literature, Beauty_and_Fitness, Home_and_Garden, Games, Finance, Autos_and_Vehicles, Pets_and_Animals, Hobbies_and_Leisure, Shopping, Online_Communities, Real_Estate, Adult, Code, Media. |
| Silent Witness | 11 violations des droits humains (hors taxonomie du projet). |

### 4.3 Classification multilingue

| Dataset | Couverture ar/fr/en |
|---|---|
| Arabic News Classification | Arabe uniquement |
| Multilingual Document Classification | 100 langues, dont arabe (9 variantes) et français (fra_Latn) ; **pas d'anglais natif** |
| Silent Witness | Arabe + Français + Anglais (435/497/469 passages chacun) |

### 4.4 Longueur des documents

| Dataset | Représente-t-il du contenu PDF réaliste ? |
|---|---|
| Arabic News Classification | **Oui** — articles de presse arabes (moyenne 279 mots), proche de contenu extrait de PDF. |
| Multilingual Document Classification | **Oui pour la longueur** — moyennes 195/237 mots, max 24 527 mots ; échelle article/rapport. Mais type de document inadapté. |
| Silent Witness | **Oui pour la longueur** — passages PDF de rapports (35–1 219 mots), mais tâche hors projet. |

---

## 5. Compatibilité Machine Learning et Deep Learning

| Modèle / Format | Arabic News | Multilingual | Silent Witness |
|---|---|---|---|
| **Machine Learning** | TF-IDF + Naive Bayes/LogReg/SVM/RF : excellente efficacité sur 28 k, 4 classes | TF-IDF + Naive Bayes/LogReg/SVF/RF : excellente efficacité sur 100 k, 26+ taxonomies | TF-IDF + One-vs-Rest : bonne pour 11 labels multi-label, petit corpus |
| **Deep Learning** | AraBERT / mBERT / XLM-R : possible, texte déjà propre (80 % arabe) | BERT / XLM-R / mBERT : multi-tâche possible (têtes séparées), troncature nécessaire (>512 mots fréquents) | BERT / XLM-R + BCE/sigmoïde : petit corpus (1 401), risque sur-apprentissage fort |
| **Embeddings** | Word2Vec / FastText arabe : disponible | Word2Vec / FastText multilingue : disponible (100 langues) | Word2Vec / FastText multilingue : disponible (3 langues) |
| **TF-IDF** | Excellente pertinence, faible bruit | Bonne, mais 7 308 URL et 323 HTML à nettoyer | Moyenne, bruit OCR élevé |

---

## 6. Problèmes et limites

### 6.1 Problèmes par dataset

**Arabic News Classification**
- Aucun split Train/Validation/Test fourni (un seul fichier).
- 41 doublons exacts + 89 normalisés à retirer avant tout split.
- 7 balises HTML et 373 URL résiduelles.
- Classification thématique seulement : pas de type de document (facture, contrat, formulaire).
- Langue arabe uniquement ; méthode d'annotation Non vérifiée.

**Multilingual Document Classification**
- **Aucun anglais natif** : `translated` est traduction auto, pas de source `eng_`.
- Étiquettes très probablement automatiques (pipeline) : **Non vérifié** d'annotation humaine.
- Aucuns splits fournis.
- Étiquettes de type de document génériques : pas de facture, pas de contrat, pas de formulaire.
- Bruit résiduel : 81 U+FFFD, 323 HTML, 7 308 URL, 2,1 % lignes à caractères répétés.
- 389 textes > 1 024 mots et 4163 > 512 mots : troncature/chunking nécessaire.
- Forte déséquilibre inter-labels (domaine 40x, type 49 134:1).

**Silent Witness**
- **Fuite documentaire majeure** : 22/22 documents test présents dans train (100 %).
- 52,6 % passages avec 5+ caractères répétés (bruit OCR), surtout arabe.
- 391 caractères de contrôle dans les textes.
- 1 401 passages seulement, 11 labels hors périmètre du projet.
- Méthode d'annotation Non vérifiée malgré `confidence=high` et `synthetic=False`.
- Tâche hors périmètre (violations droits humains vs type/document/thème PDF).

### 6.2 Limites globales
- **Aucun dataset** ne couvre simultanément les trois objectifs : type de document + thème + PDF réel.
- **Aucun dataset français natif** dédié à la classification documentaire (Multilingual a 1 000 `fra_Latn` mais étiquettes auto).
- **Aucun dataset anglais natif** de classification documentaire.
- **Aucun README/LICENSE** : licences et provenance **Non vérifiées** pour les 3 datasets.
- **Aucune validation humaine** des labels n'a été réalisée.
- Deux datasets sur trois n'ont **aucun split officiel**.

---

## 7. Comparaison finale et notes /10

Méthode : 12 critères pondérés (somme = 1,00). Les notes sont des jugements explicites justifiés.

| Critère (poids) | Multilingual Doc | Arabic News | Silent Witness |
|---|---:|---:|---:|
| Langues (0,12) | 8 | 3 | 7 |
| Adaptation PDF (0,15) | 7 | 5 | 6 |
| Qualité labels (0,14) | 4 | 7 | 6 |
| Qualité textes (0,10) | 7 | 8 | 4 |
| Classes (0,10) | 7 | 4 | 2 |
| Taille (0,07) | 9 | 7 | 2 |
| Équilibre (0,06) | 4 | 10 | 5 |
| Longueur (0,06) | 9 | 8 | 7 |
| Splits (0,07) | 1 | 1 | 6 |
| Leakage (0,08) | 6 | 6 | 1 |
| Compat ML (0,03) | 9 | 9 | 8 |
| Compat DL (0,02) | 9 | 9 | 8 |
| **Note finale /10** | **6,38** | **5,86** | **4,94** |
| **Rang** | 1 | 2 | 3 |

**Justifications clés :**
- **Multilingual Document Classification (6,38)** : seul dataset couvrant type de document + domaine + multilingue (100 langues), mais pénalisé par absence d'anglais natif, labels auto-probables, pas de splits, pas de facture/contrat/formulaire.
- **Arabic News Classification (5,86)** : arabe propre et équilibré, mais seul(dataset thématique, pas de type de document, pas de splits, arabe uniquement).
- **Silent Witness (4,94)** : trilingue mais fuite 100 %, bruit OCR, tâche hors périmètre, petit corpus, méthode annotation Non vérifiée.

> Détails chiffrés et justifications par critère dans `COMPARAISON_CLASSIFICATION.csv` et `STATISTIQUES_CLASSIFICATION.json`.

---

## 8. Problèmes et limites (récapitulatif)

**Non résolus par l'analyse :**
- Aucune source française dédiée à la classification de documents PDF (facture, contrat, formulaire).
- Aucune source anglaise native dédiée.
- Aucune méthode d'annotation validée humainement.
- Aucune licence/provenance formelle.
- Aucun dataset ne peut à lui seul réaliser les 3 objectifs du projet (domaine, type de document, contenu PDF).

---

## 9. Fichiers produits

| Fichier | Contenu |
|---|---|
| `ANALYSIS/CLASSIFICATION/RAPPORT_ANALYSE_CLASSIFICATION.md` | Le présent rapport |
| `ANALYSIS/CLASSIFICATION/COMPARAISON_CLASSIFICATION.csv` | Tableau comparatif + notes par critère (UTF-8 BOM, séparateur `;`) |
| `ANALYSIS/CLASSIFICATION/STATISTIQUES_CLASSIFICATION.json` | Statistiques consolidées + distribution des classes + distribution linguistique + scores + recommandations |
| `ANALYSIS/CLASSIFICATION/RECOMMENDATION_FINALE_CLASSIFICATION.md` | Recommandation détaillée et plan d'action |
| `ANALYSIS/CLASSIFICATION/output/classification_stats.json` | Résultats bruts mesurés (par dataset/config/split) |
| `ANALYSIS/CLASSIFICATION/scripts/run_classification.py` | Script d'analyse complète |
| `ANALYSIS/CLASSIFICATION/scripts/build_classification_assets.py` | Génération du JSON/CSV consolidés |
