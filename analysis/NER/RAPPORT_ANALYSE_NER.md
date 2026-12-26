# Rapport d'analyse — Datasets NER

**Projet :** PDF NLP Assistant — Intelligent PDF Processing Platform
**Objet :** Analyse en lecture seule des datasets de reconnaissance d'entités nommées (NER)
**Source analysée :** `DATASETS/NER/`
**Date :** 2026-12-11
**Outils :** Python 3.12.10, pyarrow 26.0.1, numpy

> **Règles respectées :** aucun entraînement lancé, aucun fichier original modifié ou supprimé, aucun dataset téléchargé, aucune statistique fabriquée. Les informations non vérifiables sont explicitement marquées **« Non vérifié »**.

---

## 0. Synthèse exécutive

| Indicateur | Valeur vérifiée |
|---|---|
| Datasets distincts | **3** (ANERCorp, OpenNER 1.0, WikiANN) |
| Configurations linguistiques distinctes | **5** |
| Fichiers Parquet | **12** |
| Lignes / séquences totales | **95 272** |
| Tokens totaux | **1 105 626** |
| Taille totale sur disque | **16,312 Mo** |
| Langues réellement présentes | arabe, anglais, **roumain** |
| Langues cibles couvertes | arabe, anglais |
| Langue cible **absente** | **français** |
| Dataset principal recommandé | **OpenNER 1.0** (configs arabe + anglais) |

**Trois points structurants :**

1. **Aucun dataset français NER n'est présent.** Le fichier OpenNER parfois pris pour du français (suffixe `(1)`) est en réalité **roumain** (diacritiques roumains, stopwords roumains, contenu RONEC). Le français est donc **absent** du dossier.
2. **Aucun dataset ne couvre toutes les classes du projet.** DATE, TIME, MONEY, PERCENT, QUANTITY ne sont annotées que dans la configuration **roumaine** (hors langues cibles), et même celle-ci n'a **ni TIME ni PERCENT** utilisés.
3. **WikiANN (arabe) souffre d'une fuite inter-splits majeure** (1 387 train∩val, 1 454 train∩test, 911 val∩test) et de phrases-titres très courtes : inadapté à un entraînement propre, mais exploitable comme test externe après déduplication.

---

## 1. Inventaire réel des fichiers

Tous les fichiers listés ci-dessous ont été ouverts et lus intégralement. Aucun fichier supplémentaire (README, LICENSE, script) n'est présent.

| Dataset | Config | Split | Fichier | Lignes | Tokens | Taille (Mo) |
|---|---|---|---|---:|---:|---:|
| ANERCorp | ar | test | `ANERCorp/test-00000-of-00001-245173671c05c71a (2).parquet` | 25 008 | 25 008 | 0,167 |
| OpenNER 1.0 | ar | train | `OpenNER 1.0/train-00000-of-00001.parquet` | 1 328 | 36 050 | 0,724 |
| OpenNER 1.0 | ar | dev | `OpenNER 1.0/dev-00000-of-00001.parquet` | 710 | 19 519 | 0,392 |
| OpenNER 1.0 | ar | test | `OpenNER 1.0/test-00000-of-00001.parquet` | 605 | 18 284 | 0,370 |
| OpenNER 1.0 | en | train | `OpenNER 1.0/train-00000-of-00001 (2).parquet` | 12 543 | 204 579 | 3,265 |
| OpenNER 1.0 | en | dev | `OpenNER 1.0/dev-00000-of-00001 (1).parquet` | 2 001 | 25 149 | 0,409 |
| OpenNER 1.0 | en | test | `OpenNER 1.0/test-00000-of-00001 (2).parquet` | 2 077 | 25 097 | 0,409 |
| OpenNER 1.0 | ro | train | `OpenNER 1.0/train-00000-of-00001 (1).parquet` | 9 000 | 405 649 | 6,655 |
| OpenNER 1.0 | ro | test | `OpenNER 1.0/test-00000-of-00001 (1).parquet` | 2 000 | 88 469 | 1,459 |
| WikiANN | ar | train | `WikiANN/train-00000-of-00001 (4).parquet` | 20 000 | 129 184 | 1,231 |
| WikiANN | ar | validation | `WikiANN/validation-00000-of-00001 (1).parquet` | 10 000 | 64 291 | 0,613 |
| WikiANN | ar | test | `WikiANN/test-00000-of-00001 (4).parquet` | 10 000 | 64 347 | 0,618 |
| **TOTAL** | | | **12 fichiers** | **95 272** | **1 105 626** | **16,312** |

> **Identification des configurations OpenNER.** Les métadonnées ne contiennent **aucun nom de configuration**. Les fichiers sont identifiés par la langue de leur contenu : fichiers **sans suffixe** = arabe, suffixe **`(2)`** (train/test) et **`(1)`** (dev) = anglais, suffixe **`(1)`** (train/test) = roumain. Le nom officiel exact des configurations est **Non vérifié** ; seule la langue est certaine.

---

## 2. Analyse par dataset et configuration

### 2.1 ANERCorp — configuration arabe

| Caractéristique | Valeur |
|---|---|
| Format | Parquet, colonnes `word` (string), `tag` (string) |
| Niveau | **token-level** (pas de frontières de phrase) |
| Fichiers / split | 1 fichier, **test uniquement** |
| Tokens | **25 008** |
| Phrases | **Non mesurable** ; ~961 tokens `.` comme estimation grossière |
| Labels distincts | 9 (`O`, `B/I-PERS`, `B/I-LOC`, `B/I-ORG`, `B/I-MISC`) |
| Types d'entités | **4** : PERS, LOC, ORG, MISC |
| Taille | 0,167 Mo |

**Répartition des entités (spans) :**

| Type | Spans | % des entités |
|---|---:|---:|
| PERS | 907 | 39,7 % |
| LOC | 676 | 29,6 % |
| ORG | 459 | 20,1 % |
| MISC | 243 | 10,6 % |
| **Total** | **2 285** | 100 % |

**Répartition des labels au niveau token :** `O` 21 633 ; `B-PERS` 858 ; `I-PERS` 641 ; `B-LOC` 668 ; `I-LOC` 83 ; `B-ORG` 450 ; `I-ORG` 275 ; `B-MISC` 235 ; `I-MISC` 165.

**Qualité :**
- 0 valeur nulle, 0 token vide, 0 désalignement (le fichier est token-level, il n'y a pas de paire tokens/labels à aligner).
- **74 labels `I-` orphelins** (0,3 % des tokens) : un `I-` sans `B-` de même type immédiatement précédent. Exemples observés : `prev=O cur=I-PERS`, `prev=B-LOC cur=I-PERS` (changement de type sans `B-`).
- Doublons de phrases : **Non mesurables** (absence de frontières).
- Script : 22 492 tokens majoritairement arabes, 84 tokens latins, 2 432 tokens numériques/autres.
- Aucun caractère de remplacement `U+FFFD`, aucun caractère de contrôle, aucun HTML.

**Limites :** un seul split (test) ; pas de DATE/TIME/MONEY/PERCENT/QUANTITY ; token-level peu pratique pour un entraînement BERT sans segmentation préalable.

---

### 2.2 OpenNER 1.0 — configuration arabe

| Caractéristique | Valeur |
|---|---|
| Format | Parquet, `id` (int64), `tokens` (list<string>), `ner_tags` (list<int64>) |
| Schéma déclaré | **115 labels** (schéma partagé) |
| Labels réellement utilisés | **9** (`O`, `B/I-LOC`, `B/I-ORG`, `B/I-PER`, `B/I-MISC`) |
| Types d'entités | **4** : PER, LOC, ORG, MISC |
| Splits | train 1 328 / dev 710 / test 605 séquences |
| Tokens | **73 853** (36 050 / 19 519 / 18 284) |
| Longueur moyenne | 27,2 tokens (train), max 290 |

**Répartition des entités (spans) :**

| Type | Spans | % |
|---|---:|---:|
| MISC | 2 511 | 42,7 % |
| PER | 1 469 | 25,0 % |
| LOC | 1 443 | 24,6 % |
| ORG | 451 | 7,7 % |
| **Total** | **5 874** | 100 % |

**Qualité :**
- **0 label BIO invalide**, 0 null, 0 token vide, 0 désalignement tokens/labels, 0 séquence vide.
- IDs uniques et séquentiels par split.
- Doublons normalisés : 5 (train), 3 (dev), 1 (test) — très faible.
- Chevauchement inter-splits : **1 phrase** partagée train∩dev, 0 ailleurs.
- Script : très majoritairement arabe ; quelques séquences à dominance latine (8 train, 19 test) et mixtes (9 train, 16 test) ; 719 tokens latins dans le test.
- Aucun caractère corrompu, aucun HTML.

**Limites :** MISC dominant ; **DATE/MONEY/QUANTITY = 0** dans cette configuration malgré un schéma riche ; pas de français.

---

### 2.3 OpenNER 1.0 — configuration anglaise

| Caractéristique | Valeur |
|---|---|
| Labels réellement utilisés | **7** (`O`, `B/I-LOC`, `B/I-ORG`, `B/I-PER`) |
| Types d'entités | **3** : PER, LOC, ORG |
| Splits | train 12 543 / dev 2 001 / test 2 077 séquences |
| Tokens | **254 825** (204 579 / 25 149 / 25 097) |
| Longueur moyenne | 16,3 tokens (train), max 159 |

**Répartition des entités (spans) :**

| Type | Spans | % |
|---|---:|---:|
| PER | 3 666 | 40,4 % |
| LOC | 3 428 | 37,8 % |
| ORG | 1 982 | 21,8 % |
| **Total** | **9 076** | 100 % |

**Qualité :**
- **0 BIO invalide**, 0 null, 0 token vide, 0 désalignement, 0 séquence vide.
- Doublons normalisés : 832 (train), 92 (dev), 112 (test) ; doublons exacts légèrement inférieurs (810 / 88 / 106).
- Chevauchement inter-splits : 39 (train∩dev), 53 (train∩test), 29 (dev∩test) — modéré.
- Script : 100 % latin ; présence d'URL (132 / 39 / 39) issue de questions web.
- Seulement 3 classes : **pas de MISC**, ni de classes numériques.

**Limites :** trois classes seulement ; URL résiduelles ; pas de français.

---

### 2.4 OpenNER 1.0 — configuration roumaine (hors langues cibles)

| Caractéristique | Valeur |
|---|---|
| Labels réellement utilisés | **31** |
| Types d'entités | **15** : PER, ORG, GPE, LOC, FACILITY, DATETIME, PERIOD, MONEY, QUANTITY, NUM, ORDINAL, NORP, EVENT, ART, LANG |
| Splits | train 9 000 / test 2 000 — **pas de dev** |
| Tokens | **494 118** (405 649 / 88 469) |
| Longueur moyenne | 45,1 tokens (train), max **561** ; 165 séquences > 128 tokens |

**Répartition des entités (spans) :**

| Type | Spans | Type | Spans |
|---|---:|---|---:|
| PER | 23 397 | DATETIME | 8 585 |
| GPE | 9 921 | ORG | 7 000 |
| NUM | 6 921 | NORP | 4 454 |
| LOC | 2 197 | ORDINAL | 1 681 |
| ART | 1 420 | QUANTITY | 1 407 |
| MONEY | 1 265 | PERIOD | 1 059 |
| FACILITY | 1 013 | EVENT | 995 |
| LANG | 415 | **Total** | **71 730** |

**Qualité :** 0 BIO invalide, 0 null, 0 token vide, 0 désalignement ; 2 doublons train, 0 test ; **0 phrase partagée train∩test**. Diacritiques roumains : 69 460 tokens (train) / 15 133 (test) — confirme la langue roumaine.

**Limites :** **hors langues cibles** (roumain) ; **pas de split dev** ; 165 séquences > 128 tokens (troncature nécessaire pour BERT) ; PERCENT et TIME non utilisés malgré le schéma.

---

### 2.5 WikiANN — configuration arabe

| Caractéristique | Valeur |
|---|---|
| Format | Parquet, `tokens`, `ner_tags`, `langs`, `spans` |
| Labels | **7** (`O`, `B/I-PER`, `B/I-ORG`, `B/I-LOC`) |
| Types d'entités | **3** : PER, ORG, LOC |
| Splits | train 20 000 / validation 10 000 / test 10 000 séquences |
| Tokens | **257 822** (129 184 / 64 291 / 64 347) |
| Longueur moyenne | **6,4 tokens** ; max 63 |
| Langue déclarée | `ar` pour **tous** les tokens ; 0 ligne mixte |

**Répartition des entités (spans) :**

| Type | Spans | % |
|---|---:|---:|
| LOC | 15 415 | 34,2 % |
| PER | 15 204 | 33,8 % |
| ORG | 14 408 | 32,0 % |
| **Total** | **45 027** | 100 % (quasi parfaitement équilibré) |

**Qualité :**
- **0 label BIO invalide**, 0 null, 0 token vide, 0 désalignement, 0 séquence vide.
- Cohérence des spans : pour chaque split, `b_total = field_total` (train 22 501, validation 11 267, test 11 259) — les annotations BIO et le champ `spans` concordent.
- **Doublons internes importants** : 2 295 (train), 681 (validation), 706 (test).
- **Fuite inter-splits majeure** : 1 387 (train∩val), 1 454 (train∩test), 911 (val∩test) phrases normalisées partagées.
- Script : majoritairement arabe ; 1 506 / 758 / 797 tokens latins ; 8 / 4 / 1 caractères persans résiduels ; tashkeel (897 / 392 / 371) et tatweel (79 / 57 / 48).
- Aucune corruption, aucun HTML.

**Limites :** phrases-titres Wikipédia très courtes (~6,4 tokens), peu représentatives de documents PDF ; 3 classes seulement ; fuite inter-splits qui interdit une évaluation honnête sans déduplication stricte.

---

## 3. Qualité des annotations — vue transversale

| Contrôle | ANERCorp | OpenNER ar | OpenNER en | OpenNER ro | WikiANN ar |
|---|---|---|---|---|---|
| Valeurs nulles | 0 | 0 | 0 | 0 | 0 |
| Séquences vides | n/a (token-level) | 0 | 0 | 0 | 0 |
| Tokens vides | 0 | 0 | 0 | 0 | 0 |
| Désalignement tokens/labels | n/a | 0 | 0 | 0 | 0 |
| Labels BIO invalides | 74 `I-` orphelins | 0 | 0 | 0 | 0 |
| Doublons (normalisés) | Non mesurable | 5 / 3 / 1 | 832 / 92 / 112 | 2 / 0 | 2 295 / 681 / 706 |
| Fuite inter-splits | n/a (1 split) | 1 (train∩dev) | 39 / 53 / 29 | 0 | **1 387 / 1 454 / 911** |
| Caractères de remplacement | 0 | 0 | 0 | 0 | 0 |
| Caractères de contrôle | 0 | 0 | 0 | 0 | 0 |
| HTML | 0 | 0 | 0 | 0 | 0 |
| URL | 0 | 0 | 132 / 39 / 39 | 20 / 4 | 1 |

**Conclusion qualité :** les cinq configurations sont **techniquement propres** (aucun null, aucun désalignement, BIO valide partout sauf 74 orphelins ANERCorp). Les problèmes réels sont **statistiques** (doublons, fuites) et **structurels** (phrases courtes, classes manquantes), pas de corruption de données.

---

## 4. Analyse linguistique

### 4.1 Arabe

| Indicateur | ANERCorp | OpenNER ar | WikiANN ar |
|---|---:|---:|---:|
| Tokens | 25 008 | 73 853 | 257 822 |
| Tashkeel (diacritiques) | 169 | **0** | 1 660 (total splits) |
| Tatweel | 19 | **0** | 184 (total) |
| Formes de hamza (أ إ آ) | 2 695 | 8 735 (total) | 23 344 (total) |
| Alef maqsura (ى) | 737 | 2 458 (total) | 2 681 (total) |
| Ta marbuta (ة) | 3 268 | 9 772 (total) | 30 583 (total) |
| Marqueurs dialectaux | 14 | 6 (total) | 71 (total) |
| Tokens latins | 84 | 1 520 (total) | 3 061 (total) |
| Caractères persans | 0 | 0 | 13 (total) |

**Lecture :**
- **OpenNER ar** est **déjà normalisé** (aucun tashkeel, aucun tatweel) mais **conserve les variantes orthographiques** (hamza, alef maqsura, ta marbuta). Bonne base pour un entraînement ; une normalisation cohérente devra être appliquée à l'inférence PDF.
- **ANERCorp** conserve un peu de tashkeel/tatweel (texte journalistique brut) et 84 tokens latins (noms/numéros). Qualité arabe élevée, orthographe non unifiée.
- **WikiANN ar** contient davantage de bruit (tashkeel, tatweel, 13 caractères persans, 71 marqueurs dialectaux) — cohérent avec des titres Wikipédia hétérogènes.
- Les **marqueurs dialectaux sont faibles partout** (< 0,3 %), ce qui suggère un arabe standard (MSA) dominant. La liste de marqueurs utilisée n'est pas exhaustive : conclusion **indicative, non exhaustive**.

**Qualité des annotations arabes :** ANERCorp et OpenNER ar sont cohérents et propres ; WikiANN est propre au niveau BIO mais bruité au niveau texte et très court.

### 4.2 Français

**Aucun dataset français n'est présent.** Le dossier ne contient ni ANETAC, ni FTB, ni WikiNER-fr, ni config française d'OpenNER. Les fichiers `(1)` d'OpenNER sont **roumains**, pas français. Toute affirmation sur le français serait **Non vérifiée**.

### 4.3 Anglais

Seule la configuration **OpenNER en** est présente : 254 825 tokens, 16 621 séquences, 3 classes (PER/ORG/LOC), texte de questions/réponses web. Qualité BIO irréprochable, 100 % latin, URL résiduelles. Adapté à un entraînement anglais de base, mais **sans MISC ni classes numériques**.

### 4.4 Roumain (hors cibles, pour information)

Configuration la plus riche en types (15) mais **hors langues cibles**, **sans dev**, et avec des séquences longues (max 561). À ne pas retenir pour le projet.

---

## 5. Analyse des classes du projet

Seuils : un type est compté comme couvert si au moins un span existe. « — » = absent (0).

| Classe projet | ANERCorp | OpenNER ar | OpenNER en | OpenNER ro | WikiANN ar | Total |
|---|---:|---:|---:|---:|---:|---:|
| **PERSON** | 907 | 1 469 | 3 666 | 23 397 | 15 204 | **44 643** |
| **ORG** | 459 | 451 | 1 982 | 7 000 | 14 408 | **24 300** |
| **LOC** (incl. GPE, FACILITY) | 676 | 1 443 | 3 428 | 13 131 | 15 415 | **34 093** |
| **DATE** (incl. DATETIME, PERIOD) | — | — | — | 9 644 | — | **9 644** |
| **TIME** | — | — | — | — | — | **0** |
| **MONEY** | — | — | — | 1 265 | — | **1 265** |
| **PERCENT** | — | — | — | — | — | **0** |
| **QUANTITY** (incl. NUM, ORDINAL) | — | — | — | 10 009 | — | **10 009** |

**Constats :**
- **PERSON / ORG / LOC** sont couverts partout (sauf ORG absent de rien ; les trois sont présents dans les 5 configs).
- **DATE, MONEY, QUANTITY** n'existent **que dans la config roumaine**, donc **hors langues cibles**.
- **TIME et PERCENT sont totalement absents** du dossier, même en roumain.
- Le schéma OpenNER déclare 115 labels (dont DATE, MONEY, PERCENT, TIME, QUANTITY) mais **chaque configuration n'en utilise qu'un sous-ensemble** : le schéma riche ne signifie pas que les classes sont annotées.

**Densité d'entités (spans pour 100 tokens) :**

| Config | Densité | % tokens non-O |
|---|---:|---:|
| ANERCorp ar | 9,14 | 13,50 % |
| OpenNER ar | 7,95 | 12,79 % |
| OpenNER en | 3,56 | 5,31 % |
| OpenNER ro | 14,52 | 25,42 % |
| WikiANN ar | 17,46 | 59,07 % |

> WikiANN a la densité la plus élevée uniquement parce que ses phrases-titres sont très courtes (presque chaque token est une entité) ; ce n'est **pas** un signe de meilleure qualité.

**Répartition / déséquilibre :** ORG est systématiquement la classe la moins représentée en arabe (451 chez OpenNER ar ; 459 chez ANERCorp). Dans OpenNER ar, **MISC domine** (42,7 %), ce qui peut biaiser un modèle vers MISC. WikiANN est remarquablement équilibré (33–34 % par classe).

---

## 6. Compatibilité Deep Learning

| Modèle / format | ANERCorp | OpenNER ar | OpenNER en | WikiANN ar |
|---|---|---|---|---|
| **CRF** | Oui, après segmentation en phrases | Oui (BIO) | Oui (BIO) | Oui (BIO) |
| **Bi-LSTM** | Oui, après segmentation | Oui | Oui | Oui |
| **Bi-LSTM-CRF** | Oui, après segmentation | Oui | Oui | Oui |
| **BERT / mBERT** | Possible, nécessite un alignement mot→subword et une segmentation | Oui (WordPiece) | Oui (WordPiece) | Oui (WordPiece) |
| **AraBERT** | Oui (arabe) | Oui (arabe) | — | Oui (arabe) |
| **CamemBERT** | — (pas de français) | — | — | — |
| **XLM-RoBERTa** | Oui | Oui | Oui | Oui |
| **Format Hugging Face** | Conversion possible (colonnes `word`/`tag` → `tokens`/`ner_tags`) | **Natif** | **Natif** | **Natif** |

**Détails :**
- Les fichiers OpenNER et WikiANN sont **déjà au format Hugging Face** (`tokens` + `ner_tags` + `ClassLabel`), donc chargeables directement avec `datasets.load_dataset("parquet", ...)`.
- **ANERCorp** est token-level (`word`/`tag`) : il faut d'abord reconstruire les phrases (par exemple sur le token `.`), puis convertir en listes. C'est faisable mais introduit une étape manuelle.
- **CamemBERT est inutilisable faute de données françaises** ; ce n'est pas un problème de format mais d'absence de corpus.
- Pour BERT/AraBERT/XLM-R, prévoir l'**alignement des labels sur les subwords** (`-100` pour les subwords de continuation) et la **troncature** (surtout OpenNER ro, 165 séquences > 128 tokens).

---

## 7. Comparaison finale et notes /10

Méthode : 9 critères pondérés (somme des poids = 1,00). Les notes sont des jugements explicites justifiés, pas des mesures.

| Critère (poids) | ANERCorp | WikiANN | OpenNER 1.0 |
|---|---:|---:|---:|
| Langues (0,10) | 3 | 3 | 7 |
| Taille (0,10) | 3 | 6 | 7 |
| Nombre d'exemples (0,05) | 4 | 8 | 7 |
| Nombre de classes (0,15) | 3 | 2 | 5 |
| Qualité des annotations (0,20) | 7 | 4 | 8 |
| Train / Validation / Test (0,10) | 2 | 8 | 8 |
| Compatibilité Deep Learning (0,10) | 6 | 9 | 9 |
| Adaptation aux documents PDF (0,15) | 6 | 3 | 8 |
| Facilité d'utilisation (0,05) | 6 | 9 | 6 |
| **Note finale pondérée /10** | **4,65** | **5,00** | **7,30** |
| **Rang** | 3 | 2 | **1** |

**Justifications clés :**
- **OpenNER 1.0 (7,30)** : seul dataset couvrant **deux langues cibles** avec train/dev/test, texte journalistique proche de documents réels, format HF natif, 0 BIO invalide. Pénalisé par l'absence de français, un schéma riche mais peu utilisé en ar/en, et une nomenclature de fichiers ambiguë.
- **WikiANN (5,00)** : excellent volume, format et équilibre, mais **fuite inter-splits majeure**, phrases-titres trop courtes et seulement 3 classes → mauvais pour un entraînement PDF honnête.
- **ANERCorp (4,65)** : annotations arabes propres et prose réelle, mais **un seul split (test)**, token-level, 4 classes et 74 orphelins → inutilisable comme corpus d'entraînement principal.

> Le détail chiffré et les justifications par critère sont aussi dans `COMPARAISON_NER.csv` et `STATISTIQUES_NER.json`.

---

## 8. Problèmes et limites

### 8.1 Problèmes par dataset

**ANERCorp**
- 74 labels `I-` orphelins (0,3 %).
- Aucune frontière de phrase → doublons et nombre de phrases non mesurables.
- Un seul split (`test`) : impossible d'entraîner sans découpage manuel.
- Pas de DATE/TIME/MONEY/PERCENT/QUANTITY.

**OpenNER 1.0**
- Configurations **non nommées** dans les métadonnées (identification par langue).
- Arabe : MISC dominant ; DATE/MONEY/QUANTITY = 0.
- Anglais : 3 classes seulement.
- Roumain : hors cibles, **sans dev**.
- Doublons/chevauchements modérés (en : 39/53/29).

**WikiANN**
- **Fuite inter-splits** : 1 387 / 1 454 / 911.
- Doublons internes : 2 295 / 681 / 706.
- Phrases très courtes (~6,4 tokens), peu représentatives de PDF.
- 3 classes ; bruit (persan, tashkeel/tatweel).

### 8.2 Limites globales
- **Aucun dataset français** dans le dossier.
- **Aucun dataset** ne couvre DATE + TIME + MONEY + PERCENT + QUANTITY en arabe ou en anglais.
- **Licences et provenance : Non vérifiées** (aucun README/LICENSE).
- **Qualité humaine des annotations : Non vérifiée** (aucune évaluation manuelle réalisée).
- Les « phrases » d'ANERCorp sont **estimées**, pas mesurées.

---

## 9. Fichiers produits

| Fichier | Contenu |
|---|---|
| `ANALYSIS/NER/RAPPORT_ANALYSE_NER.md` | Le présent rapport |
| `ANALYSIS/NER/COMPARAISON_NER.csv` | Tableau comparatif + notes par critère |
| `ANALYSIS/NER/STATISTIQUES_NER.json` | Statistiques consolidées et recommandation |
| `ANALYSIS/NER/RECOMMANDATION_FINALE_NER.md` | Recommandation détaillée |
| `ANALYSIS/NER/output/ner_stats.json` | Résultats bruts mesurés (par fichier/split) |
| `ANALYSIS/NER/scripts/run_ner.py` | Script d'analyse complète |
| `ANALYSIS/NER/scripts/inspect_ner.py` | Inspections ciblées (langue, BIO, doublons) |
| `ANALYSIS/NER/scripts/build_ner_assets.py` | Génération du JSON/CSV consolidés |
