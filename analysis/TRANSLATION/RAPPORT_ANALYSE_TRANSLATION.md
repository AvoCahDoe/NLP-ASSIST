# Rapport d’analyse des datasets de traduction

**Projet :** PDF NLP Assistant — Intelligent PDF Processing Platform
**Dossier analysé :** `DATASETS/TRANSLATION/`
**Date :** 10 décembre 2026
**Nature de l’analyse :** lecture seule, sans entraînement, sans modification ni téléchargement.
**Outils :** Python 3.12.10, pyarrow 26.0.1, pandas 3.1.2, numpy.

---

## 1. Résumé exécutif

Le dossier contient **3 datasets**, **6 fichiers Parquet** et **2 107 822 lignes** vérifiées, pour **449,98 Mo** sur disque.

| Dataset | Fichiers | Lignes vérifiées | Taille | Directions | Verdict |
|---|---:|---:|---:|---|---|
| **MultiUN** | 2 | 2 077 305 | 406,62 Mo | ar→en, ar→fr | Meilleur corpus d’entraînement, mais incomplet et à nettoyer |
| **FLORES-200** | 2 | 2 009 | 41,99 Mo | ar↔fr, ar↔en (+ 204 langues) | Excellent benchmark d’évaluation, pas un corpus d’entraînement |
| **Tatoeba Parallel Sentences** | 2 | 28 508 | 1,38 Mo | en↔ar | Conversationnel, petit, sans ar-fr ; à écarter du choix principal |

**Recommandation synthétique :** utiliser **MultiUN** comme dataset principal d’entraînement (ar-fr et ar-en), **FLORES-200** comme jeu d’évaluation de référence, et **écarter Tatoeba** du choix principal (conservation facultative comme corpus conversationnel d’appoint après nettoyage).

Aucun dataset ne contient de PDF, de mise en page, d’OCR ni de contexte documentaire long : tous fournissent des **paires de phrases**. Le projet devra donc ajouter une étape d’extraction et de segmentation des PDF.

---

## 2. Méthodologie

### 2.1 Périmètre réellement inspecté

L’inventaire a été fait fichier par fichier (taille, nombre de lignes, schéma, métadonnées Parquet, échantillons). Aucun fichier n’a été supposé complet sur la base de son nom.

### 2.2 Scan complet

Les **6 fichiers** ont été lus intégralement par lots (`pyarrow.iter_batches`) pour calculer :

- valeurs nulles et chaînes vides (toutes les colonnes pour FLORES, les deux champs des structs pour MultiUN, les deux colonnes pour Tatoeba) ;
- doublons exacts et doublons après normalisation (minuscules + espaces), y compris **entre splits/fichiers** ;
- longueurs en mots (`\S+`) et en caractères : moyenne, médiane, percentiles 5/95, min, max, histogramme ;
- textes trop courts (< 3 mots), longs (> 100 mots) et très longs (> 200 mots) ;
- ratios de longueur cible/source, extrêmes hors `[1/3 ; 3]` ;
- scripts majoritaires (seuil : > 30 % des caractères) ;
- accents français, diacritiques arabes, contrôles RTL, formes de présentation arabes ;
- caractères de remplacement (`U+FFFD`), caractères de contrôle, HTML, URL, retours à la ligne, espaces insécables ;
- heuristique « mojibake » (`Ã`, `Â`, `â€`, `Ø`, `Ù`) suivie d’une **inspection manuelle** des cas signalés.

### 2.3 Échantillonnage

Le vocabulaire (types/tokens, TTR) a été calculé :

- **exhaustivement** sur FLORES-200 (2 009 textes par langue) et Tatoeba (28 508 textes par langue) ;
- par **échantillon systématique** sur MultiUN : **100 000 lignes par fichier** (1 ligne sur 10 pour ar-en, 1 sur 9 pour ar-fr), afin de garder un temps de calcul raisonnable. Les autres statistiques MultiUN (nulls, doublons, longueurs, scripts) portent, elles, sur **la totalité des lignes**.

### 2.4 Contrôles ciblés supplémentaires

- inspection des lignes Tatoeba sans majorité arabe ;
- inspection des alertes « mojibake » FLORES ;
- inspection des paires MultiUN à source majoritairement latine ;
- vérification de l’alignement positionnel des deux fichiers MultiUN sur 200 000 lignes ;
- comptage des lignes sans aucune lettre latine ou arabe ;
- recherche des paires les plus dupliquées.

### 2.5 Seuils et conventions

| Notion | Convention |
|---|---|
| Mot | suite de caractères non blancs (`\S+`) |
| Texte court | < 3 mots |
| Texte long | > 100 mots |
| Texte très long | > 200 mots |
| Ratio extrême | hors `[1/3 ; 3]` |
| Script majoritaire | > 30 % des caractères du texte |
| Doublon | hash 64 bits (128 bits pour les vérifications exactes FLORES/Tatoeba) |

### 2.6 Reproductibilité

Scripts conservés dans `ANALYSIS/TRANSLATION/scripts/` :

| Script | Rôle |
|---|---|
| `common.py` | fonctions de profilage partagées |
| `run_flores.py` | analyse complète FLORES-200 |
| `run_multiun.py` | analyse complète MultiUN + échantillon vocabulaire |
| `run_tatoeba.py` | analyse complète Tatoeba |
| `inspect_cases.py` | inspection ciblée (lignes atypiques, mojibake) |
| `inspect_multiun2.py` | doublons fréquents, artefacts, alignement positionnel |
| `build_assets.py` | fusion et génération du JSON/CSV de synthèse |
| `show_json.py` | affichage lisible des JSON |

Résultats intermédiaires : `ANALYSIS/TRANSLATION/output/*.json`.

---

## 3. Inventaire réel des fichiers

| Dataset | Fichier | Lignes | Colonnes | Taille |
|---|---|---:|---:|---:|
| FLORES-200 | `dev.parquet` | 997 | 204 | 20,523 Mo |
| FLORES-200 | `devtest.parquet` | 1 012 | 204 | 21,462 Mo |
| MultiUN | `train-00000-of-00009.parquet` | 1 084 348 | 1 (`struct<ar, en>`) | 205,471 Mo |
| MultiUN | `train-00000-of-00010.parquet` | 992 957 | 1 (`struct<ar, fr>`) | 201,151 Mo |
| Tatoeba | `dev-00000-of-00001.parquet` | 1 294 | 2 | 0,059 Mo |
| Tatoeba | `train-00000-of-00001.parquet` | 27 214 | 2 | 1,318 Mo |
| **Total** | **6 fichiers** | **2 107 822** | — | **449,984 Mo** |

Aucun fichier README, LICENSE, CSV, TSV ou JSON n’est présent : uniquement du **Parquet**.

---

## 4. FLORES-200

### 4.1 Informations générales

| Élément | Valeur vérifiée |
|---|---|
| Format | Parquet (2 fichiers) |
| Taille | 41,99 Mo |
| Lignes | 2 009 (997 `dev` + 1 012 `devtest`) |
| Structure | 204 colonnes texte, une par variante langue/écriture |
| Codes de langue | 196 codes distincts ; 8 codes présents en deux écritures (`ace`, `arb`, `bjn`, `kas`, `knc`, `min`, `taq`, `zho`) |
| Colonnes utiles au projet | `arb_Arab` (arabe), `fra_Latn` (français), `eng_Latn` (anglais), `arb_Latn` (arabe romanisé) |
| Écritures | 127 colonnes latines, 22 colonnes en écriture arabe, 12 cyrilliques, 10 dévanagari, autres |
| Directions | ar↔fr, ar↔en (et toutes combinaisons entre les 204 colonnes) |
| Type de textes | Phrases générales multi-domaines (actualités, encyclopédie…), **non annoté dans les fichiers** (observation sur échantillon) |
| Splits | `dev` (997) et `devtest` (1 012) ; **aucun train** |

Chaque ligne est un **triplet aligné** arabe / français / anglais (et les 201 autres variantes).

### 4.2 Qualité des données

| Contrôle | Résultat |
|---|---|
| Valeurs nulles | **0** sur les 204 colonnes, dans les deux fichiers |
| Chaînes vides | **0** sur les 204 colonnes |
| Doublons intra-fichier | **0** (arabe, français, anglais, triplet) |
| Doublons entre `dev` et `devtest` | **0** (aucune phrase ni triplet commun) |
| Phrases identiques entre langues | **0** (ar-fr, ar-en, fr-en) |
| Ratios de longueur extrêmes | **0** |
| Caractère de remplacement `U+FFFD` | 0 |
| Caractères de contrôle | 0 |
| HTML / URL / retours à la ligne | 0 |
| Alertes « mojibake » | 4 dans `devtest`, **toutes des faux positifs** vérifiés : « Âmes » (nom propre) et « Moyen Âge » |

**Conclusion qualité :** dataset très propre, aligné et sans doublon.

### 4.3 Analyse linguistique

| Statistique | `dev` arabe | `dev` français | `dev` anglais | `devtest` arabe | `devtest` français | `devtest` anglais |
|---|---:|---:|---:|---:|---:|---:|
| Mots moyens | 18,82 | 23,96 | 21,02 | 19,40 | 24,96 | 21,64 |
| Médiane (mots) | 18 | 23 | 20 | 18 | 24 | 21 |
| P5 – P95 (mots) | 9 – 31 | 12,8 – 39 | 11 – 34 | 10 – 31 | 13 – 39 | 11 – 34 |
| Minimum – maximum | 5 – 46 | 5 – 59 | 6 – 48 | 6 – 55 | 9 – 66 | 7 – 60 |
| Caractères moyens | 110,91 | 149,24 | 125,57 | 114,93 | 155,77 | 130,40 |
| Textes < 3 mots | 0 | 0 | 0 | 0 | 0 | 0 |
| Textes > 100 mots | 0 | 0 | 0 | 0 | 0 | 0 |
| Accents français | — | 961 (96,4 %) | — | — | 985 (97,3 %) | — |
| Diacritiques arabes | 564 (56,6 %) | — | — | 560 (55,3 %) | — | — |
| Ratio moyen de caractères arabes | 0,8132 | — | — | 0,8161 | — | — |
| Ratio moyen de caractères latins | 0,0024 | 0,7771 | 0,8083 | 0,0019 | 0,7767 | 0,8097 |

**Diversité lexicale (TTR, calcul exhaustif) :** arabe **0,342** (39 572 tokens, 13 535 types), français **0,1859** (52 393 tokens, 9 741 types), anglais **0,1924** (43 613 tokens, 8 393 types). L’arabe est morphologiquement plus riche et plus divers, ce qui est attendu.

**Points d’attention linguistiques :**

- l’arabe FLORES est **partiellement vocalisé** (diacritiques dans plus de la moitié des phrases) ; il faudra décider d’une normalisation (suppression ou conservation des diacritiques) et l’appliquer de façon cohérente à l’entraînement et à l’évaluation ;
- les longueurs sont homogènes et sans valeur aberrante ;
- la ponctuation française et les apostrophes typographiques sont correctes ;
- aucune écriture RTL de contrôle, aucune forme de présentation arabe.

### 4.4 Structure ML

- `dev` + `devtest` : **adapté à l’évaluation**, pas à l’entraînement (2 009 phrases seulement).
- Format large : pour le Seq2Seq, sélectionner deux colonnes et fondre le tableau en paires.
- Train/validation/test : **aucun train** ; `dev` peut servir de validation, `devtest` de test.
- Compatibilité : Seq2Seq, MarianMT, T5/mT5, NLLB (codes `arb_Arab`, `fra_Latn`, `eng_Latn`).

### 4.5 Exemples

| Arabe | Français | Anglais |
|---|---|---|
| في يوم الاثنين، أعلن علماء من كلية الطب بجامعة ستانفورد عن اختراع أداة تشخيصية جديدة… | Des scientifiques de l’école de médecine de l’université de Stanford ont annoncé ce lundi la création d’un nouvel outil… | On Monday, scientists from the Stanford University School of Medicine announced the invention of a new diagnostic tool… |

### 4.6 Synthèse FLORES-200

**Forces :** propreté exceptionnelle, alignement parfait, 196 langues, aucune fuite entre splits, idéal pour mesurer une qualité de traduction.
**Faiblesses :** 2 009 phrases seulement, pas de train, format large, registre général peu représentatif de documents administratifs, diacritiques arabes variables.

---

## 5. MultiUN

### 5.1 Informations générales

| Élément | Valeur vérifiée |
|---|---|
| Format | Parquet (2 fichiers) |
| Taille | 406,62 Mo |
| Lignes | 2 077 305 |
| Fichier ar-en | 1 084 348 lignes, `struct<ar: string, en: string>` |
| Fichier ar-fr | 992 957 lignes, `struct<ar: string, fr: string>` |
| Directions | ar→en (1 084 348) et ar→fr (992 957), réversibles par échange des colonnes |
| Type de textes | Documents officiels des Nations Unies : administratif, diplomatique, juridique |
| Splits | `train` uniquement ; **0 validation, 0 test** |
| Complétude | **Non vérifiée** : un seul shard est présent (`00000-of-00009` et `00000-of-00010`) |

Les deux fichiers sont deux **vues parallèles du même corpus ONU** : 791 764 phrases arabes uniques (normalisées) sont communes aux deux, soit **93,64 %** du fichier ar-fr et **85,2 %** des phrases uniques ar-en. En revanche, l’alignement **positionnel** est quasi nul (267 lignes identiques au même indice sur 200 000, soit 0,13 %) : les fichiers ne sont **pas** rangés dans le même ordre. Toute fusion ar-en-fr doit se faire par **jointure sur la phrase arabe**, pas par index.

### 5.2 Qualité des données

| Contrôle | ar-en (1 084 348) | ar-fr (992 957) |
|---|---:|---:|
| Valeurs nulles | 0 | 0 |
| Chaînes vides | 0 | 0 |
| Lignes source dupliquées | 153 486 (14,15 %) | 145 840 (14,69 %) |
| Lignes source dupliquées (normalisées) | 155 210 (14,31 %) | 147 435 (14,85 %) |
| Paires dupliquées | **126 726 (11,69 %)** | **110 728 (11,15 %)** |
| Paires dupliquées (normalisées) | 131 185 | 118 673 |
| Source = cible (normalisée) | 14 555 (1,34 %) | 11 304 (1,14 %) |
| Ratios de longueur extrêmes | 17 010 (1,57 %) | 15 979 (1,61 %) |
| `U+FFFD` | 0 | 0 |
| Caractères de contrôle | 0 | 0 |
| Lignes avec HTML | 117 (0,011 %) | 1 340 (0,135 %) |
| Lignes avec URL | 3 533 (0,33 %) | 3 008 (0,30 %) |
| Lignes avec espaces insécables | 45 739 (4,22 %) source ; 42 589 cible | 41 470 (4,18 %) source ; **228 094 (22,97 %)** cible |
| Lignes sans aucune lettre latine/arabe | **1 910 (0,176 %)** | **1 707 (0,172 %)** |
| Source littéralement « Arabic » | **55** | **68** |

**Interprétation des doublons.** Les paires les plus fréquentes sont des **formules répétées légitimes** : « الدورة الستون » → « sixtieth session » (1 598 occurrences), « ] » → « ] » (1 463), « المحتويات » → « contents » (1 142), « إن الجمعية العامة، » → « the general assembly, » (1 003). Les 11-12 % de doublons ne sont donc **pas** massivement des erreurs : ils traduisent la structure répétitive des documents ONU. Une déduplication exacte reste néanmoins recommandée pour éviter de surpondérer ces formules.

**Lignes identiques source/cible.** Les cas inspectés sont des noms propres, sigles et codes : `Europlatforms`, `Evangelical Fellowship of India Commission on Relief`, `Distr.`, `ICCD/COP(7)/L.14/Rev.2`, `]`. Il ne s’agit pas de phrases non traduites, mais de **bruit de mise en page** à filtrer.

**Alignement et mélange de langues.** 20 134 lignes ar-en (1,86 %) et 18 754 ar-fr (1,89 %) ont une source à majorité latine. Beaucoup sont des noms d’organisations, mais l’inspection a révélé de **vrais décalages** dans les listes :

| Source arabe | Cible annoncée | Problème |
|---|---|---|
| `صندوق Tearfund` | `Earthcorps` | mauvaise correspondance |
| `منظمة Earthcorps` | `Human Lactation Center` | mauvaise correspondance |
| `Associazione Volontari Per Il Servizion Internazionale` | `Asian Women in Cooperative Development` | décalage de liste |
| `Arabic` | `agissant au nom de` | artefact de table |

Ces erreurs restent minoritaires (< 2 %) mais imposent un **filtrage par script** et un contrôle des lignes courtes.

### 5.3 Analyse linguistique

| Statistique | ar (ar-en) | en | ar (ar-fr) | fr |
|---|---:|---:|---:|---:|
| Mots moyens | 22,59 | 25,90 | 22,60 | 29,24 |
| Médiane (mots) | 20 | 22 | 20 | 25 |
| P5 – P95 (mots) | 3 – 52 | 2 – 60 | 3 – 52 | 3 – 68 |
| Minimum – maximum | 1 – **65 559** | 1 – **56 768** | 1 – **36 995** | 1 – **48 005** |
| Caractères moyens | 140,7 | 170,4 | 140,7 | 192,7 |
| Textes < 3 mots | 49 092 (4,53 %) | 55 368 (5,11 %) | 46 095 (4,64 %) | 47 208 (4,75 %) |
| Textes > 100 mots | 4 210 (0,39 %) | 8 109 (0,75 %) | 3 849 (0,39 %) | 11 525 (1,16 %) |
| Textes > 200 mots | 525 (0,05 %) | 869 (0,08 %) | 414 (0,04 %) | 959 (0,10 %) |
| Textes > 1 000 mots | 46 | — | 9 | — |
| Diacritiques arabes | 206 845 (19,08 %) | — | 187 842 (18,92 %) | — |
| Accents français | — | 10 371 lignes | — | **896 367 (90,27 %)** |
| Ratio moyen de caractères arabes | 0,786 | 0,000 | 0,786 | 0,000 |
| Ratio moyen de caractères latins | 0,017 | 0,811 | 0,017 | 0,774 |

**Valeurs extrêmes.** Le maximum de 65 559 mots correspond à un **bloc documentaire entier** agrégé dans une seule ligne (405 601 caractères). 46 lignes ar-en et 9 lignes ar-fr dépassent 1 000 mots. Ces lignes sont incompatibles avec une fenêtre Seq2Seq classique et doivent être exclues ou redécoupées.

**Longueur relative cible/source :**

| Paire | Moyenne | Médiane | P5 – P95 | Extrêmes |
|---|---:|---:|---:|---:|
| en / ar | 1,202 | 1,125 | 0,704 – 1,733 | 0,0018 – 1 096 |
| fr / ar | 1,344 | 1,269 | 0,750 – 2,000 | 0,0018 – 1 340 |

**Diversité lexicale (échantillon systématique de 100 000 lignes)** :

| Paire | Langue | Tokens | Types | TTR |
|---|---|---:|---:|---:|
| ar-en | ar | 2 307 620 | 98 638 | 0,0427 |
| ar-en | en | 2 664 462 | 36 537 | 0,0137 |
| ar-fr | ar | 2 339 347 | 100 203 | 0,0428 |
| ar-fr | fr | 3 162 341 | 45 807 | 0,0145 |

La richesse morphologique de l’arabe (TTR plus élevé, types plus nombreux) est cohérente avec les autres datasets. Le français a un vocabulaire plus varié que l’anglais, ce qui reflète la richesse lexicale du registre onusien.

**Typologie textuelle :** administratif, diplomatique et juridique (résolutions, déclarations, comptes rendus, listes d’organisations, ordres du jour). Registre **formel**, proche des documents PDF ciblés par le projet.

### 5.4 Structure ML

- **Train uniquement** : aucun fichier `validation` ou `test` ; splits à créer (par exemple 98 / 1 / 1 en stratifiant par longueur).
- Colonne `translation` de type `struct` : à aplatir en deux colonnes.
- Pas de métadonnées de document : impossible de reconstituer des documents entiers ni de garantir l’absence de fuite entre splits par document. Une déduplication **avant** découpage est indispensable.
- Compatibilité Seq2Seq / MarianMT / T5 / mT5 / NLLB : oui, après filtrage et éventuellement déduplication.

### 5.5 Exemples

| Arabe | Anglais |
|---|---|
| نيويورك، 2 - 27 أيار/مايو 2005 | New York, 2-27 May 2005 |
| بيان مقدم من وفد ماليزيا باسم مجموعة دول عدم الانحياز الأطراف في معاهدة عدم انتشار الأسلحة النووية… | Statement by the delegation of Malaysia, on behalf of the Group of Non-Aligned States Parties to the Treaty on the Non-Proliferation of Nuclear Weapons… |
| 1 - ترحب دول عدم الانحياز الأطراف في معاهدة عدم انتشار الأسلحة النووية بإقرار جدول أعمال مؤتمر الأطراف… | The Non-Aligned States Parties to the NPT welcome the adoption of the agenda of the 2005 Review Conference of the Parties to the NPT. |

### 5.6 Synthèse MultiUN

**Forces :** volume très important, deux directions utiles (ar-fr et ar-en), registre formel adapté aux documents, arabe et français de bonne qualité, très peu de corruption d’encodage.
**Faiblesses :** dataset vraisemblablement incomplet, pas de validation/test, doublons de formules, bruit d’alignement dans les listes, quelques blocs documentaires géants, artefacts de table (`Arabic`, ponctuation seule), typographie française avec espaces insécables.

---

## 6. Tatoeba Parallel Sentences

### 6.1 Informations générales

| Élément | Valeur vérifiée |
|---|---|
| Format | Parquet (2 fichiers) |
| Taille | 1,38 Mo |
| Lignes | 28 508 (27 214 `train` + 1 294 `dev`) |
| Colonnes | `english`, `non_english` |
| Langues | anglais et **arabe** : `non_english` est arabe pour 27 210 / 27 214 lignes de `train` et 1 294 / 1 294 de `dev` |
| Directions | en↔ar uniquement |
| Type de textes | Conversationnel, phrases très courtes |
| Splits | `train` + `dev` ; **aucun test** |

### 6.2 Qualité des données

| Contrôle | `dev` (1 294) | `train` (27 214) |
|---|---:|---:|
| Valeurs nulles | 0 | 0 |
| Chaînes vides | 0 | 0 |
| Lignes anglaises dupliquées | 294 (22,72 %) | 2 974 (10,93 %) |
| Lignes arabes dupliquées | 8 (0,62 %) | 902 (3,31 %) |
| Paires dupliquées | 0 | 0 |
| Traductions multiples max (par phrase anglaise) | 6 | 15 |
| `U+FFFD` / caractères de contrôle | 0 | 0 |
| Contrôles RTL | 1 | 14 |
| Formes de présentation arabes | 0 | 1 |
| Phrases identiques source/cible | 0 | 0 |
| Ratios de longueur extrêmes | 5 (0,39 %) | 63 (0,23 %) |
| Lignes `non_english` non arabes | 0 | **4 (0,015 %)** |

Les doublons anglais sont majoritairement des **traductions multiples légitimes** (« Yes. » a plusieurs équivalents arabes), avec jusqu’à 15 traductions pour une même phrase anglaise. Tatoeba est conçu ainsi : ce n’est pas une erreur de duplication.

Les **4 lignes non arabes** de `train` sont de vrais défauts, vérifiés manuellement :

| Anglais | `non_english` | Problème |
|---|---|---|
| `Sales are down now.` | `Sales are down now` | phrase non traduite (copie de l’anglais, ponctuation retirée) |
| `I stayed there for three days.` | `eng I stayed there for three days.` | préfixe de langue `eng` et non-traduction |
| `This is an abomination.` | `This is an abomination` | non-traduction |
| `Dan believed that Linda was cheating on him.` | `Dan assaulted Linda` | contresens / paire mal alignée |

**Chevauchement dev/train :** 0 paire identique, 0 phrase anglaise commune, mais **75 phrases arabes identiques** apparaissent dans les deux splits (avec des traductions anglaises différentes). Il n’y a donc pas de fuite directe de paire, mais une **mémoire de traduction partagée** à garder en tête pour l’évaluation.

### 6.3 Analyse linguistique

| Statistique | Anglais (`dev`) | Arabe (`dev`) | Anglais (`train`) | Arabe (`train`) |
|---|---:|---:|---:|---:|
| Mots moyens | 6,10 | 4,64 | 6,26 | 5,08 |
| Médiane (mots) | 5 | 4 | 6 | 4 |
| P5 – P95 (mots) | 3 – 12 | 2 – 10 | 3 – 11 | 2 – 10 |
| Minimum – maximum | 1 – 30 | 1 – 24 | 1 – 205 | 1 – 142 |
| Caractères moyens | 30,6 | 24,1 | 32,5 | 26,6 |
| Textes < 3 mots | 36 (2,78 %) | 199 (15,38 %) | 866 (3,18 %) | 3 026 (11,12 %) |
| Textes > 100 mots | 0 | 0 | 1 (205 mots) | 1 (142 mots) |
| Diacritiques arabes | — | 392 (30,29 %) | — | 9 142 (33,59 %) |
| Ratio moyen de caractères arabes | — | 0,815 | — | 0,813 |

**Diversité lexicale (exhaustive) :** anglais 0,048 (185 481 tokens, 8 903 types) ; arabe 0,1508 (153 988 tokens, 23 216 types). La faible diversité anglaise s’explique par la répétition de phrases courtes et de traductions multiples.

**Typologie :** conversationnel, phrases du quotidien, registre familier ; très éloigné du contenu administratif d’un PDF.

### 6.4 Structure ML

- `train` + `dev` ; pas de test.
- Deux colonnes seulement : très facile à charger.
- Compatible Seq2Seq / MarianMT / T5 / mT5 / NLLB, mais les phrases très courtes limitent l’apprentissage de la traduction documentaire.
- Aucune couverture ar-fr.

### 6.5 Synthèse Tatoeba

**Forces :** léger, simple, propre en apparence, utilisable sur machine modeste, utile pour un modèle conversationnel en-ar.
**Faiblesses :** 4 paires défectueuses, non-traductions, phrases très courtes, 10-23 % de doublons anglais (traductions multiples), 75 phrases arabes partagées entre splits, **aucune paire ar-fr**, registre inadapté aux PDF.

---

## 7. Analyse transverse

### 7.1 Doublons

| Dataset | Doublons intra-fichier | Doublons inter-fichiers/splits |
|---|---|---|
| FLORES-200 | 0 | 0 entre `dev` et `devtest` |
| MultiUN | 126 726 paires (11,69 %) ar-en ; 110 728 (11,15 %) ar-fr | 791 764 phrases arabes uniques communes aux deux fichiers (pas des paires identiques) |
| Tatoeba | 0 paire ; 2 974 phrases anglaises et 902 arabes dupliquées | 75 phrases arabes communes `dev`/`train` ; 0 paire, 0 anglais |

### 7.2 Encodage et caractères

- Aucun `U+FFFD`, aucun caractère de contrôle dans les trois datasets.
- MultiUN contient du HTML (117 et 1 340 lignes), des URL (~3 500 lignes), des espaces insécables (fréquents en français : 22,97 % des cibles ar-fr) et des formes de présentation arabes (981 et 834 lignes).
- FLORES : 4 alertes « mojibake », **faux positifs** confirmés.
- Tatoeba : 15 contrôles RTL et 1 forme de présentation arabes, aucune corruption.

### 7.3 Licences et provenance

Aucun fichier `README`, `LICENSE`, `CITATION` ou notice de provenance n’est présent dans `DATASETS/TRANSLATION/`.

Les métadonnées Parquet de MultiUN contiennent un champ `huggingface` décrivant uniquement les features (`translation` avec langues `ar/en` ou `ar/fr`). Aucune licence ni nom de dépôt n’y figure.

**Statut : licences et provenance exactes = Non vérifié** pour les trois datasets. Avant toute publication ou diffusion d’un modèle entraîné, il faudra retrouver la source (probablement des exports Hugging Face) et vérifier les conditions d’utilisation (FLORES est généralement diffusé sous licence libre, MultiUN est issu de documents ONU, Tatoeba sous licence libre — mais **ces éléments ne sont pas prouvés par les fichiers locaux**).

### 7.4 Adéquation au projet PDF

| Question | Réponse argumentée |
|---|---|
| Meilleur dataset pour traduire des **phrases** | **MultiUN** (volume et registre formel), FLORES en second pour l’évaluation |
| Meilleur dataset pour traduire des **textes longs** | **MultiUN** : phrases longues, blocs documentaires, registre suivi ; mais il faut redécouper les blocs extrêmes. FLORES et Tatoeba sont trop courts |
| Meilleure couverture **ar-fr** | **MultiUN** (992 957 paires) ; FLORES seulement 2 009 paires d’évaluation ; Tatoeba 0 |
| Meilleure couverture **ar-en** | **MultiUN** (1 084 348 paires) ; Tatoeba 28 508 paires conversationnelles ; FLORES 2 009 |
| Plus adapté à un **projet étudiant avec ressources limitées** | **Tatoeba** pour prototyper, **FLORES** pour évaluer ; mais pour un vrai modèle ar-fr, **MultiUN sous-échantillonné** (par exemple 100 000–300 000 paires) est le meilleur compromis |

**Estimation indicative des ressources :** MultiUN représente 2,08 M de paires et 406 Mo compressés. Un fine-tuning complet sur toutes les paires demande plusieurs heures de GPU et plusieurs Go après tokenisation (estimation non mesurée). Un sous-échantillon de 100 000–300 000 paires, équilibré par longueur, permet de rester dans un budget étudiant.

---

## 8. Comparaison notée

Pondération : volume 15 %, couverture ar-fr 20 %, couverture ar-en 15 %, qualité 20 %, diversité 10 %, splits 5 %, facilité 5 %, adaptation au projet 10 %.

| Critère (poids) | MultiUN | FLORES-200 | Tatoeba |
|---|---:|---:|---:|
| Volume (15 %) | **9,5** | 4,0 | 3,0 |
| Couverture ar-fr (20 %) | **9,0** | 6,0 | 0,0 |
| Couverture ar-en (15 %) | **9,0** | 6,0 | 5,0 |
| Qualité (20 %) | 7,0 | **9,5** | 5,5 |
| Diversité linguistique/domaine (10 %) | 3,5 | **9,5** | 5,5 |
| Splits train/val/test (5 %) | 4,0 | **7,0** | 6,0 |
| Facilité d’utilisation (5 %) | 5,0 | 7,5 | **8,0** |
| Adaptation au projet PDF (10 %) | **9,0** | 6,0 | 3,0 |
| **Note finale pondérée /10** | **7,68** | **6,88** | **3,85** |

Justifications détaillées :

- **Volume.** MultiUN écrase la comparaison avec 2,08 M de paires ; FLORES (2 009) et Tatoeba (28 508) sont d’autres ordres de grandeur.
- **Couverture ar-fr.** MultiUN est le seul à fournir un volume exploitable ; FLORES ne permet que l’évaluation ; Tatoeba n’a aucune paire ar-fr.
- **Couverture ar-en.** MultiUN reste devant ; Tatoeba apporte un complément conversationnel réel.
- **Qualité.** FLORES est quasi parfait (0 null, 0 doublon, alignement triplet). MultiUN paie son échelle : doublons de formules, bruit de listes, blocs géants, artefacts de table. Tatoeba cumule non-traductions, contresens et doublons de traduction.
- **Diversité.** FLORES couvre 196 codes de langue et de nombreux domaines ; MultiUN est mono-genre (ONU) ; Tatoeba est conversationnel.
- **Splits.** Aucun dataset n’a les trois splits. FLORES a dev/devtest, Tatoeba train/dev, MultiUN train seul.
- **Facilité.** Tatoeba se charge en une ligne ; FLORES demande de projeter 204 colonnes ; MultiUN demande d’aplatir un struct, de gérer 2 shards et un nettoyage.
- **Adaptation au projet.** MultiUN est le plus proche du registre des PDF administratifs et juridiques ; FLORES est un benchmark général ; Tatoeba est trop familier et trop court.

---

## 9. Problèmes détectés et nettoyage recommandé

### 9.1 MultiUN (priorité haute)

1. **Complétude non vérifiée** : un seul shard sur 9 (ar-en) et un sur 10 (ar-fr). Ne pas présenter le corpus comme complet.
2. **Filtrer les lignes sans lettres** (1 910 + 1 707) et les lignes `Arabic` littérales (55 + 68).
3. **Filtrer ou redécouper** les textes > 200 mots (525 + 414) et surtout > 1 000 mots (46 + 9).
4. **Filtrer les lignes à source majoritairement latine** (20 134 + 18 754) ou, au minimum, les inspecter : elles contiennent les décalages de listes.
5. **Dédupliquer les paires exactes** (126 726 + 110 728) avant de créer les splits, pour éviter de surpondérer les formules.
6. **Normaliser** : espaces insécables → espace, suppression HTML/URL, normalisation des diacritiques arabes (choix à documenter), gestion des formes de présentation.
7. **Créer les splits** train/validation/test (98/1/1) après déduplication, en stratifiant par longueur.
8. **Ne pas joindre ar-en et ar-fr par index** : l’alignement positionnel est de 0,13 % ; une jointure éventuelle doit se faire sur la phrase arabe normalisée.

### 9.2 FLORES-200 (priorité moyenne)

1. **Ne pas entraîner** sur FLORES : c’est un benchmark.
2. **Projeter** les 204 colonnes vers les trois colonnes utiles (`arb_Arab`, `fra_Latn`, `eng_Latn`) et, si besoin, `arb_Latn`.
3. **Décider du traitement des diacritiques arabes** (56 % des phrases) et l’appliquer aussi à l’évaluation.
4. Conserver `dev` comme validation et `devtest` comme test de référence.

### 9.3 Tatoeba (priorité basse si conservé)

1. Supprimer les **4 lignes non arabes** et les non-traductions.
2. Décider du sort des **doublons anglais** (traductions multiples) : les conserver pour la diversité ou n’en garder qu’une par phrase.
3. Retirer du `train` les **75 phrases arabes** présentes dans `dev` si l’on veut une évaluation strictement indépendante.
4. Ne pas l’utiliser pour ar-fr.

---

## 10. Conclusion

- **MultiUN** est le seul dataset capable de fournir un volume d’entraînement crédible pour l’arabe-français et l’arabe-anglais. Il est formel, propre sur le plan de l’encodage, mais doit être **filtré, dédupliqué et découpé**.
- **FLORES-200** est un **jeu d’évaluation** de très haute qualité, à réserver à la mesure de performance et aux comparaisons entre modèles.
- **Tatoeba** est un petit corpus conversationnel en-ar, utile pour des prototypes légers, mais **inadapté** au cœur du projet PDF et **incapable** de couvrir l’arabe-français.

Le choix final, le classement et le plan d’action sont détaillés dans `RECOMMANDATION_FINALE.md`.

---

## Annexe A — Commandes de reproduction

```powershell
$env:PYTHONIOENCODING="utf-8"
py -3.12 ANALYSIS\TRANSLATION\scripts\run_flores.py
py -3.12 ANALYSIS\TRANSLATION\scripts\run_multiun.py
py -3.12 ANALYSIS\TRANSLATION\scripts\run_tatoeba.py
py -3.12 ANALYSIS\TRANSLATION\scripts\build_assets.py
```

## Annexe B — Limites

- Aucune évaluation humaine de la qualité de traduction ligne à ligne n’a été réalisée.
- Les erreurs de traduction fines ne peuvent pas être quantifiées de façon fiable par des heuristiques ; les cas signalés sont des **exemples vérifiés**, pas des taux d’erreur exhaustifs.
- La complétude de MultiUN et les licences restent **Non vérifiées**.
- Les statistiques de vocabulaire MultiUN sont des estimations sur échantillon systématique (100 000 lignes par fichier), pas des mesures exhaustives.
