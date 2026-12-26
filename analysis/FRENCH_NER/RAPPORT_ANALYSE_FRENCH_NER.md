# Audit technique et scientifique des jeux de données NER français

**Projet :** PDF NLP Assistant  
**Date de génération :** 2026-12-11 11:11 UTC  
**Périmètre :** jeux de données NER français présents localement  
**Racine analysée :** `DATASETS/NER`  
**Chemin de mission demandé :** `DATASETS\NER\04_FRENCH` — **absent**  
**Livrables associés :** `COMPARAISON_FRENCH_NER.csv`, `STATISTIQUES_FRENCH_NER.json`, `RECOMMANDATION_FINALE_FRENCH_NER.md`

> **Avertissement méthodologique.** Toutes les valeurs de ce rapport proviennent de l'inspection directe des fichiers Parquet locaux, sauf mention explicite « carte HF » ou « papier ». Les informations qui n'ont pas pu être vérifiées sont marquées **« Non vérifié »**. Aucun fichier original n'a été modifié, supprimé ou téléchargé ; aucun entraînement n'a été lancé.

## 1. Synthèse exécutive

- **Deux datasets français sont réellement présents** : FrenchNER 4 Entities (56 016 lignes locales, 1 427 194 tokens, 95 210 spans) et AdminSet-NER (814 lignes, 52 981 tokens, 2 287 spans). **Europeana Newspapers NER est absent** du disque : il n'est pas évaluable.
- **FrenchNER est incomplet localement** : le split train officiel (328 757 lignes, 9 060 165 tokens) manque. Les fichiers locaux ne couvrent que 14,56 % des lignes et 13,61 % des tokens officiels.
- **AdminSet-NER est le seul dataset réellement administratif et PDF-natif** : 73,0 % des lignes de train+validation contiennent du vocabulaire administratif, 44,6–49,4 % du vocabulaire juridique, et 19,8–25,9 % des lignes conservent des marqueurs de page PDF.
- **La qualité d'annotation est hétérogène** : AdminSet n'a aucune erreur BIO malformée mais 5,8 % de ses spans de train incluent une ponctuation finale ; FrenchNER utilise un schéma plat 0–4, avec 9,33 % d'occurrences de surfaces au label variable.
- **Des fuites résiduelles existent dans FrenchNER** : 61 textes identiques après normalisation entre validation et test (74 lignes à labels différents), 13 paires quasi dupliquées inter-split et 89 paires partageant un 20-gramme. La carte ne signale qu'une seule ligne de test non dédupliquée.
- **AdminSet est beaucoup plus petit** (814 documents, 52 981 tokens) mais **beaucoup mieux aligné sur le domaine** ; FrenchNER est généraliste (Wikipedia/actualité), avec seulement 7,0 % de spans ORG.
- **Classement pondéré :** AdminSet-NER **7,05/10**, FrenchNER 4 Entities **5,80/10**, Europeana **non évalué**.
- **Recommandation :** utiliser AdminSet-NER comme référence métier et jeu d'évaluation/fine-tuning, FrenchNER comme complément généraliste et jeu de robustesse ; ne pas entraîner un modèle from scratch sur ces volumes.

## 2. Périmètre, sources et méthode

### 2.1 Périmètre réel

Le chemin demandé `DATASETS\NER\04_FRENCH` n'existe pas. La racine réellement analysée est `DATASETS\NER`, qui contient : `ANERCorp`, `AdminSet-NER`, `FrenchNER 4 Entities`, `OpenNER 1.0`.

Seuls les dossiers contenant des fichiers NER français exploitables ont été audités : `FrenchNER 4 Entities` et `AdminSet-NER`. Les deux autres dossiers présents (`ANERCorp`, `OpenNER 1.0`) contiennent des données arabes (vérifié par échantillonnage des tokens) et sortent du périmètre français. `Europeana Newspapers NER` n'a aucun fichier local ; il est traité comme **absent**, jamais comme un dataset vide ou de qualité nulle.

### 2.2 Fichiers et intégrité

| Dataset | Fichier | Octets | SHA-256 (12) | Lignes | Row groups | Colonnes | Magic PAR1 | Lecture |
|---|---|---|---|---|---|---|---|---|
| FrenchNER 4 Entities | `0000 (1).parquet` | 2 525 435 | `fc532c04d992…` | 24 131 | 25 | tokens, ner_tags, dataset | Oui | Oui |
| FrenchNER 4 Entities | `0000 (2).parquet` | 3 361 643 | `cb72e0481be8…` | 31 885 | 32 | tokens, ner_tags, dataset | Oui | Oui |
| AdminSet-NER | `0000 (1).parquet` | 166 382 | `bbcc825249b3…` | 729 | 1 | tokens, ner_tags | Oui | Oui |
| AdminSet-NER | `0000 (2).parquet` | 30 798 | `c5b2e22b692d…` | 85 | 1 | tokens, ner_tags | Oui | Oui |

**Total local :** 4 fichiers Parquet, 6 084 258 octets, 56 830 lignes, 1 480 175 tokens, 97 497 spans d'entités. Aucune archive ZIP/TAR, aucun fichier corrompu, aucune ligne nulle, aucun décalage de longueur entre `tokens` et `ner_tags`.

### 2.3 Définitions et précautions

- **Ligne / row** : une séquence tokenisée. Pour FrenchNER, c'est une phrase ou un segment de phrase ; pour AdminSet, c'est un document ou fragment de document.
- **Token** : unité de la liste `tokens`, pas un mot linguistique normalisé.
- **Span / entité** : plus longue séquence contiguë de tokens portant le même label d'entité. Un span n'est pas un token.
- **Token étiqueté** : token appartenant à un span. Le nombre de tokens étiquetés est toujours supérieur ou égal au nombre de spans.
- **O** : classe « outside », majoritaire. Les pourcentages d'entités sont calculés sur les spans, sauf mention contraire.
- **Non vérifié** : information absente, inaccessible ou non mesurable localement ; elle n'est jamais extrapolée.

### 2.4 Inférence des splits

- **FrenchNER** : les noms de fichiers (`0000 (1).parquet`, `0000 (2).parquet`) ne portent pas le nom du split. L'attribution repose sur une correspondance exacte du nombre de lignes avec la carte Hugging Face : 24 131 = validation, 31 885 = test.
- **AdminSet-NER** : la carte HF nomme les fichiers `train` (729) et `validation` (85), mais le papier COLING 2025 découpe 583 train / 146 validation / 85 test. Les 729 lignes locales contiennent exactement 46 195 tokens = 36 082 + 10 113, et exactement 2 246 / 1 856 / 881 tokens ORG/PER/LOC = les mentions train+validation du papier. **Le fichier de 729 lignes est donc la fusion train+validation du papier.** Le fichier de 85 lignes correspond au nombre de documents de test, mais ses volumes ne correspondent pas aux statistiques du papier (voir §4.2).

## 3. FrenchNER 4 Entities

### 3.1 Identité, provenance et licence

- **Identifiant HF :** `CATIE-AQ/frenchNER_4entities`
- **Licence déclarée :** CC-BY-4.0
- **Sources déclarées :** MultiCoNER, MultiNERD, PII-masking-200k, WikiNER
- **Présence locale :** validation + test seulement ; **train absent**
- **Schéma réel :** entiers `0–4` plats, sans préfixes `B-`/`I-`. La carte annonce un format « IOB » ; c'est **inexact** pour les fichiers locaux.
- **Mapping vérifié :** `0 = O`, `1 = PER`, `2 = ORG`, `3 = LOC`, `4 = MISC`.

La licence agrégée CC-BY-4.0 ne suffit pas à sécuriser les sources amont : MultiNERD est en CC-BY-NC-SA-4.0 (non commercial, partage à l'identique), et les fiches HF de PII-masking-200k, MultiCoNER et WikiNER ne déclarent pas de licence. La redistribution commerciale de l'agrégat n'est donc **pas sécurisée** en l'état.

### 3.2 Volumes : lignes, tokens, entités

| Split | Lignes | Tokens | Spans | Tokens étiquetés | Tokens/ligne (moy.) | Médiane | Max |
|---|---|---|---|---|---|---|---|
| Validation | 24 131 | 614 347 | 40 742 | 69 767 | 25,46 | 23 | 166 |
| Test | 31 885 | 812 847 | 54 468 | 92 224 | 25,49 | 23 | 196 |
| **Local total** | **56 016** | **1 427 194** | **95 210** | **161 991** | — | — | — |

**Train officiel absent :** 328 757 lignes, 9 060 165 tokens et 1 520 473 tokens étiquetés selon la carte HF. Ces valeurs sont **externes** et n'ont pas été re-vérifiées sur disque. Le dataset officiel complet compte 384 773 lignes et 10 487 359 tokens ; les fichiers locaux ne représentent donc que **14,56 % des lignes** et **13,61 % des tokens**.

Conséquence directe : **FrenchNER ne peut pas être utilisé pour un entraînement supervisé complet avec les fichiers locaux**. Il peut servir d'ensemble d'évaluation ou de complément, mais pas de corpus d'entraînement principal.

### 3.3 Distribution des entités

| Entité | Spans | % des spans | Tokens étiquetés | % des tokens étiquetés |
|---|---|---|---|---|
| LOC | 36 639 | 38,48 % | 51 268 | 31,65 % |
| PER | 29 699 | 31,19 % | 56 904 | 35,13 % |
| MISC | 22 207 | 23,32 % | 39 981 | 24,68 % |
| ORG | 6 665 | 7,00 % | 13 838 | 8,54 % |

**Lecture :** LOC et PER dominent (69,7 % des spans), MISC représente 23,3 %, mais **ORG ne représente que 7,0 % des spans et 8,5 % des tokens étiquetés**. Pour un assistant documentaire administratif, c'est un déséquilibre critique : les organisations sont précisément les entités les plus utiles (collectivités, sociétés, administrations).

La densité moyenne est de 6,63–6,70 spans pour 100 tokens ; la longueur moyenne d'un span est de 1,71 token en validation et 1,69 en test (médiane 1, maximum 14 et 17). Les entités sont donc majoritairement des mentions courtes, souvent d'un seul token.

### 3.4 Qualité des annotations

- **Erreurs BIO :** 0 par construction, puisque le schéma est plat. Cette apparente propreté cache un problème : sans `B-`/`I-`, deux entités adjacentes de même type (par exemple deux lieux consécutifs) sont fusionnées en un seul span. **Le nombre de 95 210 spans est donc une borne basse**, pas un compte exact de mentions.
- **Spans suspects (heuristique conservatrice) :** 34 en validation (0,083 %) et 12 en test (0,022 %). Principales causes : article/préposition initiale suivie de minuscules, ponctuation finale incluse, ambiguïté LOC/ORG.
- **Cohérence des surfaces :** 410 surfaces (≥ 3 occurrences) ont au moins deux labels, soit 8 886 occurrences (9,33 % des occurrences d'entités). Les cas les plus ambigus concernent les astres et toponymes polysémiques : `terre` (MISC/LOC), `soleil` (LOC/MISC), `jupiter` (LOC/MISC/PER), `lune` (LOC/MISC), `zeus` (PER/MISC), `java` (LOC/MISC).
- **Doublons exacts :** 53 lignes dupliquées en validation (0,22 %) et 1 en test (0,003 %). En validation, 16 lignes dupliquées ont des labels différents ; le même texte peut donc recevoir deux annotations contradictoires.
- **Exemple d'incohérence :** la surface `France` est presque toujours `LOC` (728 occurrences sur 731 dans l'ensemble local, avec 2 `PER` et 1 `ORG`), mais d'autres toponymes sont réellement ambigus : `Europe` reçoit 330 `LOC`, 14 `ORG` et 4 `MISC` ; `Terre` reçoit 87 `MISC` et 45 `LOC`. Une partie de ces variations est légitime (noms propres polysémiques, emplois métaphoriques), mais elle illustre l'hétérogénéité des sources agrégées.

### 3.5 Linguistique française

| Indicateur | Validation | Test |
|---|---|---|
| Couverture stopwords FR | 99,45 % | 99,50 % |
| Lignes fortement non françaises | 3 | 3 |
| Tokens accentués | 14,14 % | 14,04 % |
| Caractères accentués | 3,85 % | 3,79 % |
| Apostrophes ASCII / typographiques | 23 528 / 2 064 | 31 559 / 2 404 |
| Guillemets français « » | 1 056 / 1 042 | 1 171 / 1 158 |
| Lignes avec scripts non latins | 30 | 56 |
| TTR | 8,16 % | 7,00 % |
| Hapax | 54,05 % | 51,65 % |
| Couverture vocabulaire administratif | 14,37 % | 13,96 % |
| Couverture vocabulaire juridique | 4,72 % | 4,66 % |

Le français est très majoritaire, avec des accents, des élisions et des guillemets. Mais la **typographie est hétérogène** : apostrophes ASCII et typographiques coexistent, et l'élision est tantôt collée (`l'`), tantôt détachée (`l` + `'`) — 21 417 tokens avec apostrophe collée contre 3 226 séquences détachées en validation. S'y ajoutent 67 césures potentielles par trait d'union en validation et 156 en test.

La couverture lexicale administrative reste faible (14,4 % / 14,0 % des lignes, 4,7 % / 4,7 % pour le juridique), ce qui confirme que **FrenchNER n'est pas un corpus administratif**.

### 3.6 Sources internes et distribution

| Source | Lignes | % lignes | Tokens | % tokens | Spans | Tokens étiquetés | % tokens étiquetés |
|---|---|---|---|---|---|---|---|
| multinerd | 34 947 | 62,39 % | 900 092 | 63,07 % | 56 318 | 97 507 | 60,19 % |
| wikiner | 19 387 | 34,61 % | 501 382 | 35,13 % | 36 311 | 59 241 | 36,57 % |
| multiconer | 1 682 | 3,00 % | 25 720 | 1,80 % | 2 581 | 5 243 | 3,24 % |

**PII-masking-200k est totalement absent en local** (0 ligne) : la carte indique que cette source n'alimente que le train officiel. Les fichiers locaux sont donc dominés par MultiNERD (62,39 % des lignes), puis WikiNER (34,61 %) et MultiCoNER (3,00 %). Cette répartition diffère de celle du train officiel, où PII-masking-200k est présent (volume exact non vérifié localement) — un biais de distribution à garder en tête pour l'évaluation.

### 3.7 Fuites et duplication

| Contrôle | Validation | Test | Inter-split |
|---|---|---|---|
| Doublons exacts (lignes) | 53 | 1 | 0 |
| Doublons exacts (tokens+tags) | 45 | 1 | 0 |
| Doublons après normalisation | 75 | 13 | 61 textes / 124 lignes |
| Dont labels différents | 43 | 14 | 36 textes / 74 lignes |
| Paires quasi dupliquées (Jaccard ≥ 0,80) | 57 paires internes | 6 paires internes | 13 paires |
| Paires partageant un 8-gramme | — | — | 4 069 |
| Paires partageant un 20-gramme | — | — | 89 |

La carte officielle ne mentionne qu'**une seule ligne de test non dédupliquée** ; le test local contient effectivement 1 doublon exact, ce qui est cohérent. En revanche, la normalisation (casse, ponctuation, accents) révèle **61 textes partagés entre validation et test**, dont 36 avec des labels différents. Les 13 paires quasi dupliquées et les 89 paires partageant un 20-gramme confirment une fuite résiduelle réelle, même si une partie des 8-grammes relève de formules banales.

**Limite majeure :** le train n'étant pas local, les fuites train↔validation et train↔test ne peuvent pas être mesurées. La carte affirme avoir dédupliqué l'ensemble ; cette affirmation n'est **pas vérifiable localement** pour le train.

### 3.8 Compatibilité deep learning

- **Format :** Parquet compatible Hugging Face (`tokens: list<string>`, `ner_tags: list<int64>`, `dataset: string`). Conversion en BIO nécessaire.
- **Conversion :** chaque span plat devient `B-TYPE` au premier token et `I-TYPE` ensuite. Attention : les entités adjacentes de même type fusionnent ; il faut soit accepter cette perte, soit revenir aux sources originales pour récupérer les frontières.
- **Longueur :** 25,46 tokens/ligne en moyenne, médiane 23, p95 51, maximum 166 (validation) et 196 (test) — compatible avec des modèles à 512 tokens.
- **Déséquilibre :** O = 88,64 % (validation) et 88,65 % (test) des tokens ; ORG est très minoritaire. Une simple accuracy serait trompeuse ; privilégier F1 par classe et F1 macro.
- **Pas de train local :** impossible de reproduire l'entraînement officiel ; les fichiers locaux sont adaptés à l'évaluation et au fine-tuning few-shot, pas à un entraînement complet.

## 4. AdminSet-NER

### 4.1 Identité, provenance et licence

- **Identifiant HF :** `taln-ls2n/Adminset-NER`
- **Licence :** CC-BY-NC-SA-4.0 (attribution, non commercial, partage à l'identique)
- **Papier :** Sebbag et al., COLING 2025, « AdminSet and AdminBERT » (`2025.coling-main.27`)
- **Langue :** français, registre administratif
- **Schéma :** BIO explicite `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`, `O`
- **Présence locale :** 729 lignes + 85 lignes

La licence est claire mais **non commerciale et share-alike**. Elle convient à la recherche, à l'évaluation et à un POC interne ; toute exploitation commerciale nécessite une autorisation ou une analyse juridique spécifique. Les documents sources sont des documents administratifs publics, mais la compilation et l'annotation restent couvertes par la licence du dataset.

### 4.2 Volumes et correspondance avec le papier

| Fichier local | Lignes | Tokens | Spans | Tokens étiquetés | Tokens/ligne (moy.) | Médiane | Max |
|---|---|---|---|---|---|---|---|
| 729 lignes (train+validation papier) | 729 | 46 195 | 1 988 | 4 983 | 63,37 | 45 | 379 |
| 85 lignes (test papier, identité non prouvée) | 85 | 6 786 | 299 | 694 | 79,83 | 50 | 352 |
| **Total local** | **814** | **52 981** | **2 287** | **5 677** | — | — | — |

**Correspondance exacte du fichier de 729 lignes avec le train+validation du papier :**

| Indicateur | Papier (train + validation) | Local 729 lignes | Verdict |
|---|---|---|---|
| Documents | 583 + 146 = 729 | 729 | Exact |
| Mots / tokens | 36 082 + 10 113 = 46 195 | 46 195 | Exact |
| Tokens ORG | 1 869 + 377 = 2 246 | 2 246 | Exact |
| Tokens PER | 1 311 + 545 = 1 856 | 1 856 | Exact |
| Tokens LOC | 620 + 261 = 881 | 881 | Exact (881 vs 883 annoncés) |

Cette correspondance sur cinq indicateurs est décisive : le fichier local de 729 lignes est bien **la fusion train+validation du papier**, malgré son nom `train` sur la carte HF.

**Le fichier de 85 lignes n'est pas prouvé comme le test du papier.** Le nombre de documents correspond (85), mais les volumes divergent fortement :

| Indicateur | Papier (test) | Local 85 lignes | Écart |
|---|---|---|---|
| Documents | 85 | 85 | Identique |
| Mots / tokens | 946 | 6 786 | × 7,2 |
| Vocabulaire unique | 491 | 1 961 | × 4,0 |
| Tokens ORG | 75 | 326 | Non concordant |
| Tokens PER | 261 | 262 | Proche (262 vs 261) |
| Tokens LOC | 24 | 106 | Non concordant |

**Incohérences internes du papier.** La colonne « Total » de la Table 2 n'est pas une somme : les mots totalisent 46 195 = train + validation, sans le test (946) ; les mentions ORG/PER totalisent aussi train + validation ; le vocabulaire total (5 070) est **inférieur** au vocabulaire du train seul (7 523), ce qui est impossible pour une union ; seuls les documents (814) incluent le test. Ces incohérences affaiblissent la fiabilité des statistiques de test du papier et expliquent en partie l'écart avec le fichier local.

**Désaccords carte / papier :** la carte HF annonce « 5 non expert annotators » et une annotation « manually annotated » ; le papier parle de **4 annotateurs non experts** et d'une **pré-annotation automatique NERmemBERT-3-entities puis correction manuelle** dans Label Studio. L'accord inter-annotateurs annoncé est de 86 % (correspondance exacte).

### 4.3 Distribution des entités

| Entité | Spans | % des spans | Tokens étiquetés | % des tokens étiquetés |
|---|---|---|---|---|
| ORG | 893 | 39,05 % | 2 572 | 45,31 % |
| PER | 888 | 38,83 % | 2 118 | 37,31 % |
| LOC | 506 | 22,13 % | 987 | 17,39 % |

AdminSet est **beaucoup plus équilibré pour le domaine administratif** : ORG domine (39,1 % des spans, 45,3 % des tokens étiquetés), suivi de PER (38,8 % / 37,3 %) et LOC (22,1 % / 17,4 %). Il n'y a pas de classe MISC, ce qui simplifie le schéma mais empêche de capturer les documents, œuvres, lois ou événements.

La densité est de 4,30 spans pour 100 tokens (train+validation) et 4,41 (test) ; les spans sont plus longs que dans FrenchNER (2,51 et 2,32 tokens en moyenne, médiane 2, maximum 13 et 8).

### 4.4 Qualité des annotations

- **BIO :** 0 erreur malformée. Tous les `I-` sont précédés d'un `B-` ou d'un `I-` du même type. C'est un point fort majeur.
- **Spans suspects :** 116 en train+validation (5,83 % des spans) et 3 en test (1,00 %). La cause dominante est **la ponctuation finale incluse dans le span** : 107 cas en train+validation.
- **Exemples :** `Saint- Etienne ,`, `Dijon ,`, `Boris SOLODKI ,`, `Société Publique Locale « Isère Aménagement ».`, `Mme DORLAND :`. La virgule, le point ou les deux-points sont étiquetés comme partie de l'entité. C'est une source directe de bruit pour un modèle token-level.
- **Doublons :** 9 lignes exactement dupliquées (1,24 %), 15 paires internes, et 6 lignes dont les doublons ont des labels différents. Les quasi-doublons internes sont 16 paires, dont plusieurs occurrences de la formule de procès-verbal « Commentaires , débat … ». Ces répétitions sont typiques des documents administratifs et ne sont pas nécessairement des erreurs, mais elles gonflent artificiellement certains motifs.
- **Cohérence des surfaces :** 5 surfaces ambiguës (≥ 3 occurrences), soit 21 occurrences (0,92 %). Le seul cas à forte ambiguïté est `marmande` (LOC 6 / ORG 2). Les autres sont des variantes rares (`Commune d'Ollioules`, `Picardie des Châteaux`, `Plaisance du Touch`, `Bras Panon`).

**Lecture :** la qualité BIO est bonne, mais la frontière des entités est perfectible. Les 5,8 % de spans avec ponctuation finale sont un signal concret à corriger avant entraînement, même s'ils ne représentent qu'une petite partie des tokens étiquetés.

### 4.5 Linguistique administrative et française

| Indicateur | Train+validation | Test |
|---|---|---|
| Lignes françaises (estimation) | 728 / 729 | 85 / 85 |
| Couverture stopwords FR | 99,73 % | 100,00 % |
| Tokens accentués | 14,02 % | 13,09 % |
| Taux de tokens majuscules | 10,22 % | 12,20 % |
| Dates numériques | 109 | 31 |
| Dates textuelles | 159 | 23 |
| Montants | 162 | 14 |
| Abréviations | 226 | 49 |
| Couverture termes administratifs | 72,98 % | 72,94 % |
| Couverture termes juridiques | 44,58 % | 49,41 % |
| TTR | 16,90 % | 28,90 % |
| Hapax | 59,98 % | 65,53 % |

Le corpus est **massivement français et administratif**. Les termes administratifs couvrent 73,0 % des lignes et les termes juridiques 44,6–49,4 %. Les dates, montants et abréviations sont fréquents, ce qui est exactement le type d'information à extraire dans un assistant PDF administratif.

### 4.6 Spécificités PDF : un atout et un risque

| Artefact | Train+validation | Test |
|---|---|---|
| Lignes avec marqueur `< page > N < / page >` | 144 (19,75 %) | 22 (25,88 %) |
| Blocs de page complets | 155 | 24 |
| Lignes avec en-tête « Page X sur Y » | 18 | 0 |
| Lignes « Copie pour impression » | 7 | 1 |
| Lignes avec au moins un artefact PDF | 145 (19,89 %) | 23 (27,06 %) |
| Numéros de page trouvés / uniques | 155 / 68 | 24 / 11 |
| Numéro de page maximum | 278 | 127 |

**Atout :** les marqueurs de page conservent la structure du PDF, ce qui est précieux pour un assistant qui doit citer une page précise. **Risque :** ces marqueurs sont des tokens comme les autres (`page` apparaît 348 fois, `<` 311 fois, `>` 310 fois dans train+validation) et polluent la séquence. Il faut les détecter et les exclure ou les isoler avant entraînement.

**Incohérence de tokenisation :** le train colle majoritairement les apostrophes (1 902 tokens avec apostrophe collée, seulement 3 séquences détachées), tandis que le test les détache massivement (125 séquences détachées contre 118 tokens collés). Les deux fichiers n'ont donc probablement pas été produits par la même chaîne d'extraction. C'est un risque de distribution shift pour un modèle entraîné sur le train local et évalué sur le test local.

### 4.7 Fuites et duplication

| Contrôle | Train+validation | Test | Inter-split |
|---|---|---|---|
| Doublons exacts | 9 | 0 | 0 |
| Quasi-doublons | 16 paires internes | 0 paire interne | 0 paire |
| Paires partageant un 8-gramme | — | — | 335 |
| Paires partageant un 20-gramme | — | — | 1 |

Le risque de fuite inter-split est **faible** : aucun doublon exact, aucun quasi-doublon, une seule paire partageant un 20-gramme. Les 335 paires partageant un 8-gramme sont probablement des formules administratives banales. En revanche, l'absence d'identifiant de document empêche d'exclure formellement qu'un même document ait été découpé entre les deux fichiers. Les 9 doublons exacts et 16 quasi-doublons internes au train sont, eux, avérés.

### 4.8 Compatibilité deep learning

- **Format :** Parquet HF (`tokens`, `ner_tags` en chaînes BIO), directement convertible en entiers de labels.
- **Longueur :** 63,4 tokens/ligne en moyenne (médiane 45, max 379) pour train+validation ; 79,8 (médiane 50, max 352) pour le test. Compatible avec 512 tokens.
- **Volume :** 814 lignes seulement. Un fine-tuning complet est risqué ; privilégier un modèle pré-entraîné français (CamemBERT, FlauBERT, XLM-R) et une validation croisée ou few-shot.
- **Bruit :** ponctuation finale dans les spans, marqueurs de page, apostrophes détachées, majuscules institutionnelles. Nettoyage nécessaire avant entraînement.
- **Déséquilibre :** O = 89,21 % (train+validation) et 89,77 % (test) ; les trois classes d'entités sont relativement équilibrées entre elles.

## 5. Europeana Newspapers NER

**Statut : absent.** Le dossier `DATASETS/NER/Europeana Newspapers NER` n'existe pas ; aucun fichier, aucune archive, aucun split. Aucune statistique, licence, qualité ou compatibilité ne peut être produite.

Ce dataset est donc **non évalué** et ne doit pas être classé comme mauvais : il est simplement hors périmètre local. S'il est acquis ultérieurement, il faudra refaire l'audit avec les mêmes scripts, en vérifiant notamment : le format (CoNLL/TSV/Parquet), la licence, la langue réelle (néerlandais/français/allemand/anglais selon la sous-collection), la qualité OCR et les splits.

## 6. Comparaison transversale

### 6.1 Indicateurs clés

| Indicateur | FrenchNER 4 Entities | AdminSet-NER |
|---|---|---|
| Lignes locales | 56 016 | 814 |
| Tokens locaux | 1 427 194 | 52 981 |
| Spans d'entités | 95 210 | 2 287 |
| Tokens étiquetés | 161 991 | 5 677 |
| Types d'entités | PER, ORG, LOC, MISC | PER, ORG, LOC |
| Schéma | Entiers plats 0–4 | BIO |
| Erreurs BIO | Non applicable | 0 |
| Part de O | 88,64–88,65 % | 89,21–89,77 % |
| Densité (spans/100 tokens) | 6,63–6,70 | 4,30–4,41 |
| Longueur moyenne d'un span | 1,69–1,71 token | 2,32–2,51 tokens |
| Couverture administrative | 14,0–14,4 % des lignes | 73,0 % des lignes |
| Couverture juridique | 4,7 % des lignes | 44,6–49,4 % des lignes |
| Marqueurs de page PDF | 0 | 19,8–25,9 % des lignes |
| Doublons exacts inter-split | 0 (mais 61 textes normalisés partagés) | 0 |
| Quasi-doublons inter-split | 13 paires | 0 paire |
| Licence | CC-BY-4.0 agrégée, sources amont hétérogènes | CC-BY-NC-SA-4.0 |

### 6.2 Grille de notation /10

La note finale est une moyenne pondérée. Les poids privilégient la **qualité d'annotation** (20 %) et l'**adéquation au domaine administratif/PDF** (20 %), puis le volume (15 %), la couverture du français, le format, les fuites, la licence et la documentation. Cette pondération est un choix de projet, pas une vérité absolue : elle est explicitée pour être contestable.

| Critère | Poids | FrenchNER | AdminSet | Justification FrenchNER | Justification AdminSet |
|---|---|---|---|---|---|
| Volume / puissance statistique | 15 % | 8/10 | 3/10 | 384 773 lignes officielles et 10,49 M tokens, mais seulement 56 016 lignes locales (val+test) : le train (328 757 lignes, 9,06 M tokens, 86,4 % des tokens) est absent. | 814 documents et 52 981 tokens, dont 729 lignes train+validation et 85 lignes test : corpus très petit, insuffisant pour un entraînement supervisé complet. |
| Qualité et cohérence des annotations | 20 % | 6/10 | 6/10 | Schéma plat 0–4 sans BIO ; 9,33 % des occurrences d'entités ont une surface au label variable ; 16 lignes dupliquées ont des labels différents. Peu de spans suspects (34 en validation, 12 en test), mais les entités adjacentes de même type fusionnent. | 0 erreur BIO malformée ; 5,8 % des spans de train incluent une ponctuation finale (virgule, point) ; 9 lignes dupliquées et 6 lignes à labels contradictoires. Accord inter-annotateurs annoncé à 86 %, annotateurs non experts. |
| Couverture du français | 10 % | 9/10 | 10/10 | 99,45–99,50 % des lignes contiennent des stopwords français ; 3 lignes fortement non françaises par split ; accents, apostrophes et scripts non latins présents. | 99,9 % des lignes sont identifiées comme françaises (728/729, 1 indéterminée) ; registre administratif et juridique natif, avec dates, montants, abréviations et majuscules institutionnelles. |
| Adéquation administratif / PDF | 20 % | 4/10 | 10/10 | Wikipedia/actualité, aucun marqueur de page, vocabulaire administratif dans 14 % des lignes et juridique dans 5 % ; ORG ne représente que 7,0 % des spans. | PDF administratifs natifs ; marqueurs de page dans 19,8–25,9 % des lignes ; vocabulaire administratif dans 73 % des lignes et juridique dans 45–49 %. |
| Format et compatibilité deep learning | 10 % | 5/10 | 5/10 | Parquet HF propre, mais tags plats à convertir en BIO, pas de split train local, pas d'identifiant de document ; longueur max 196 tokens. | BIO directement exploitable, mais 814 lignes seulement, split local non conforme au papier, tokenisation du test différente (apostrophes détachées), marqueurs de page à filtrer. |
| Duplication et fuites de données | 10 % | 6/10 | 8/10 | 61 textes identiques après normalisation entre validation et test (74 lignes à labels différents), 13 paires quasi dupliquées inter-split, 89 paires partageant un 20-gramme ; le train, non local, ne peut pas être contrôlé. | 0 doublon exact inter-split, 1 paire partageant un 20-gramme ; 9 doublons exacts et 16 quasi-doublons internes au train ; pas d'identifiant document pour exclure une fuite au niveau document. |
| Licence et provenance | 10 % | 3/10 | 7/10 | CC-BY-4.0 annoncée pour l'agrégat, mais MultiNERD est CC-BY-NC-SA-4.0 et les sources PII, MultiCoNER et WikiNER ne déclarent pas de licence sur leur fiche : usage commercial et redistribution non sécurisés. | CC-BY-NC-SA-4.0 claire : attribution, usage non commercial et partage à l'identique ; adapté à la recherche et au POC, pas à un produit commercial sans autorisation. |
| Documentation et reproductibilité | 5 % | 6/10 | 8/10 | Carte détaillée avec volumes par source, mais schéma annoncé à tort en IOB et déduplication surévaluée ; pas d'identifiants de documents. | Papier COLING 2025 + carte HF, mais désaccord sur le nombre d'annotateurs (4 vs 5), totaux du papier incohérents et splits locaux mal nommés. |
| **Note finale pondérée** | **100 %** | **5,80/10** | **7,05/10** | — | — |

**Classement :** 1. AdminSet-NER (7,05/10) — 2. FrenchNER 4 Entities (5,80/10) — 3. Europeana Newspapers NER (non évalué).

**Sensibilité :** si l'on retirait le critère « adéquation administratif/PDF » (poids 20 %), FrenchNER remonterait mécaniquement, car son volume et sa couverture générale sont meilleurs. Le classement reflète donc le projet **PDF NLP Assistant**, pas une hiérarchie absolue des datasets NER français.

## 7. Adéquation au PDF NLP Assistant

### 7.1 Ce que le projet attend

Un assistant PDF doit : extraire des entités dans des documents administratifs ou techniques, gérer des pages, des en-têtes, des tableaux et des formulaires, citer la source (page, document), et reconnaître en priorité les **organisations**, **personnes** et **lieux**. Il doit aussi résister aux artefacts OCR/extraction et aux mises en page variables.

### 7.2 FrenchNER

- **Forces :** grand volume officiel, quatre types, bonne couverture du français général, format HF propre, longueur adaptée aux transformers.
- **Faiblesses pour le projet :** pas de structure de page, pas de vocabulaire administratif, ORG rare, train absent localement, schéma plat, licences amont non sécurisées.
- **Usage recommandé :** évaluation de robustesse sur du français général, pré-entraînement ou augmentation **si** le train officiel est obtenu et les licences clarifiées ; ne pas l'utiliser comme unique source métier.

### 7.3 AdminSet

- **Forces :** domaine exact, PDF natif, marqueurs de page, ORG dominant, BIO propre, vocabulaire administratif et juridique dense.
- **Faiblesses :** 814 documents seulement, bruit de ponctuation, split local non conforme au papier, tokenisation du test différente, licence non commerciale.
- **Usage recommandé :** jeu de référence métier, évaluation page-aware, fine-tuning few-shot, analyse d'erreurs et conception du schéma cible.

### 7.4 Recommandation opérationnelle

1. **Construire un jeu de validation métier** à partir d'AdminSet (85 lignes de test + un échantillon stratifié du train+validation), avec citation de page.
2. **Fine-tuner un modèle français pré-entraîné** (CamemBERT/FlauBERT) sur AdminSet, en nettoyant les marqueurs de page et la ponctuation finale des spans.
3. **Utiliser FrenchNER comme test de robustesse hors domaine**, pas comme corpus d'entraînement principal, tant que le train et les licences ne sont pas réglés.
4. **Ajouter des règles de post-traitement PDF** : détection des en-têtes/pieds de page, des marqueurs `< page >`, des césures, des tableaux, et normalisation des apostrophes.
5. **Mettre en place une annotation active** sur les documents réels du projet : AdminSet est trop petit pour couvrir la variété des PDF, mais il fournit un schéma et une base de départ.

## 8. Licences et provenance

| Dataset / source | Licence déclarée | Usage commercial | Redistribution | Commentaire |
|---|---|---|---|---|
| FrenchNER 4 Entities (agrégat) | CC-BY-4.0 | Incertain | Incertaine | La licence agrégée ne couvre pas nécessairement les sources amont. |
| MultiNERD | CC-BY-NC-SA-4.0 | Non | Partage à l'identique | Source majoritaire des fichiers locaux (62,4 % des lignes). |
| PII-masking-200k | Non déclarée sur la fiche HF | Non vérifié | Non vérifié | Absent des fichiers locaux ; présent dans le train officiel. |
| MultiCoNER | Non déclarée sur la fiche HF | Non vérifié | Non vérifié | 3,0 % des lignes locales. |
| WikiNER | Non déclarée sur la fiche HF | Non vérifié | Non vérifié | 34,6 % des lignes locales. |
| AdminSet-NER | CC-BY-NC-SA-4.0 | Non (sauf autorisation) | Partage à l'identique | Licence claire ; documents administratifs publics à la source. |
| Europeana Newspapers NER | Non vérifié | Non vérifié | Non vérifié | Dataset absent. |

**Point juridique critique :** FrenchNER agrège des sources aux licences hétérogènes ou non déclarées. La mention CC-BY-4.0 sur la carte de l'agrégat ne suffit pas à autoriser un usage commercial de l'ensemble. Une revue juridique est nécessaire avant toute exploitation industrielle. AdminSet est plus clair, mais sa clause **NC** interdit l'usage commercial sans autorisation et sa clause **SA** impose le partage à l'identique des œuvres dérivées.

## 9. Limites et informations non vérifiées

- **Europeana Newspapers NER :** absent, aucune statistique, aucune licence vérifiable.
- **FrenchNER train :** absent localement ; les volumes de 328 757 lignes / 9 060 165 tokens / 1 520 473 tokens étiquetés viennent de la carte HF et ne sont pas re-vérifiés. Les fuites train↔validation/test ne sont pas mesurables.
- **Licences amont :** MultiCoNER, WikiNER et PII-masking-200k n'ont pas de licence explicite sur les fiches HF consultées. L'analyse juridique est incomplète.
- **AdminSet 85 lignes :** le nombre de documents correspond au test du papier, mais les volumes de tokens, de vocabulaire et d'entités divergent. L'identité exacte du fichier avec le test du papier est **non vérifiée**.
- **Papier AdminSet :** incohérences internes de la Table 2 (totaux qui excluent le test, vocabulaire total inférieur au train, mentions LOC 883 vs 881). Les chiffres du papier ne doivent pas être utilisés comme vérité terrain sans réserve.
- **Identifiants de documents :** absents des deux datasets. Une fuite au niveau document ne peut pas être exclue par construction.
- **Spans suspects :** heuristiques conservatrices (ponctuation, articles, prépositions, termes institutionnels), pas une re-annotation manuelle. Les compteurs sont des signaux à vérifier, pas des erreurs prouvées.
- **Évaluation deep learning :** aucun modèle n'a été entraîné ni évalué. Les conclusions portent sur le format, les volumes, la qualité et l'adéquation, pas sur des F1 réels.

## 10. Conclusion

Pour le PDF NLP Assistant, **AdminSet-NER est le dataset le plus pertinent** (7,05/10) malgré sa petite taille : il est natif du domaine administratif, conserve des marqueurs de page, couvre le vocabulaire juridique et place les organisations au premier plan. **FrenchNER 4 Entities** (5,80/10) est un bon complément généraliste, mais il ne peut pas porter seul le projet : train absent, schéma plat, ORG rare, licences amont hétérogènes et fuites résiduelles.

La stratégie recommandée est donc **hybride** : AdminSet comme référence métier et jeu de fine-tuning/évaluation, FrenchNER comme test de robustesse hors domaine, et annotation active sur les PDF réels du projet. Europeana reste **non évalué** faute de fichiers locaux.

---

*Rapport généré automatiquement à partir de `analysis/FRENCH_NER/output/audit_french_ner.json`. Les scripts sont dans `analysis/FRENCH_NER/scripts/` ; les sorties intermédiaires dans `analysis/FRENCH_NER/output/`.*
