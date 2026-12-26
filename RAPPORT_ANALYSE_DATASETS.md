# Rapport d’analyse des datasets — PDF NLP Assistant

**Date :** 10/12/2026  
**Périmètre :** `DATASETS/Summarization` — 5 datasets, analyse en lecture seule.  
**Environnement :** Python 3.12.10, pandas 3.1.2, pyarrow 26.0.1.  
**Aucun entraînement de modèle n’a été lancé. Aucun fichier original n’a été modifié ou supprimé.**

---

## 0. Synthèse exécutive

- **5 datasets**, tous au format **Parquet**, tous consacrés à la **summarization**.
- **608 149 exemples effectifs** au total (703 853 si l’on charge naïvement le shard CNN dupliqué).
- **1,55 Go** de données utiles (1,79 Go sur disque, dont 247 Mo de copie inutile).
- **3 datasets anglais** (XSum, CNN/DailyMail, arXiv) et **2 datasets arabes** (Arabic Summarization, XL-Sum Arabic).
- **Aucun dataset ne contient de PDF natif, de mise en page, d’OCR, de paires de traduction ou d’annotations QA/entités.**

### Constats majeurs

1. **CNN/DailyMail contient un shard strictement dupliqué.** `train-00002-of-00003.parquet` et `train-00002-of-00003 (1).parquet` ont le même SHA-256. Charger tout le dossier ajoute **95 704 lignes en double** et fausse les splits. Le corpus effectif est de **311 971 lignes**, pas 407 675.
2. **arXiv est très incomplet.** Un seul shard d’entraînement sur 15 est présent (`train-00001-of-00015.parquet`), et il n’y a **aucun split validation**. Le train contient en plus **793 résumés > 400 mots** (dont 298 > 2 000, max 12 139), signe d’enregistrements corrompus ou mal alignés.
3. **Le dataset arabe `02_ARABIC_SUMMARIZATION` est petit et suspect.** 2 594 exemples, des longueurs très uniformes, et **environ 32 % des résumés** (32,2 % dans le train) commencent par une formule méta (« يشرح المقال… »). Cela évoque fortement des résumés générés automatiquement, sans que la provenance puisse être vérifiée ici.
4. **XSum et XL-Sum Arabic sont les deux corpus les plus sains.** Ils sont volumineux, propres et directement exploitables, avec un nettoyage mineur.
5. **La couverture fonctionnelle est partielle.** Les 5 datasets couvrent le résumé, mais pas la traduction, l’extraction d’informations ni le traitement PDF natif promis par le projet.

---

## 1. Méthode et limites de l’analyse

- **Comptage des lignes** : métadonnées Parquet (`num_rows`), puis lecture complète par lots (`iter_batches`) pour les contrôles.
- **Valeurs manquantes** : `NULL` et chaînes vides/espaces sur **toutes les colonnes**, tous splits confondus.
- **Doublons** : hachage exact des documents, des résumés et des paires ; ajout d’un hachage normalisé (minuscules + espaces compactés) pour les documents.
- **Fuite entre splits** : comptage des documents/paires/résumés présents dans plusieurs splits.
- **Langues** : détection par **script Unicode** (arabe vs latin) sur 400 documents par dataset. Ce n’est pas un détecteur statistique de langue : il ne distingue pas les dialectes arabes ni les variétés d’anglais.
- **Abstractivité** : couverture lexicale moyenne du résumé par le document sur 250 paires (indicatif, pas une ROUGE).
- **Fuite résumé→document** : recherche de sous-chaîne exacte sur 300 lignes par fichier ; le taux de phrases retrouvées est indicatif.
- **Non fait** : détection sémantique de quasi-doublons, vérification en ligne de la provenance/licence, revue manuelle de chaque ligne, entraînement.

> Les noms et structures correspondent aux corpus standards XSum, CNN/DailyMail et arXiv, mais **la provenance exacte et les licences n’ont pas été vérifiées** dans le cadre de cette analyse.

---

## 2. `02_ARABIC_SUMMARIZATION`

### Identification

- **Chemin :** `DATASETS/Summarization/02_ARABIC_SUMMARIZATION`
- **Format :** Parquet (3 fichiers) ; colonnes de type `string`.
- **Taille disque :** 4,15 Mo.
- **Nombre d’exemples :** **2 594**.
- **Splits (train / validation / test) :** 2 075 / 259 / 260.
- **Colonnes (4) :** `title, article, summary, topic`.

### Statistiques principales

| Split | Lignes | Mots/doc (moy.) | Mots/résumé (moy.) | Docs vides | Doublons docs |
|---|---|---|---|---|---|
| train | 2 075 | 211,0 | 67,2 | 0 | 0 |
| validation | 259 | 209,5 | 68,2 | 0 | 0 |
| test | 260 | 210,6 | 66,9 | 0 | 0 |

- **Longueur des documents :** moy. 210,8 mots ; médiane 215 ; p95 249 ; max 336.
- **Longueur des résumés :** moy. 67,2 mots ; médiane 70 ; p95 81 ; max 293.
- **Taux de compression global (mots résumé / mots document) :** 31,9 %.
- **Couverture lexicale du résumé par le document (échantillon 250) :** 60,1 %.
- **Thèmes :** علوم (643), تاريخ (556), ثقافة (452), فن (290), تكنولوجيا (237), أدب (172), عمارة (127), جغرافيا (117).

### Exemples réels

**Exemple 1** — 197 mots de document → 63 mots de résumé.

> **Document (extrait) :** السريالية هي حركة ثقافية وفنية انطلقت في باريس في أوائل عشرينيات القرن الماضي، وكان الشاعر أندريه بريتون هو منظرها الرئيسي. تأثرت الحركة بشدة بنظريات سيغموند فرويد حول العقل الباطن والأحلام، وسعت إلى تحرير الفكر والخيال من قيود العقل والمنطق والعادات المجتمعية. الهدف كان الوصول إلى 'واقع فائق' (sur-reality) من خلال دمج عالم الأحلام وعالم اليقظة. استخدم الفنانون والكتاب السرياليون تقنيات مختلفة لإطلاق العنان لعقلهم الباطن. من أشهر هذه التقنيات 'الكتابة الآلية' (Automatism)، حي…
>
> **Résumé :** يعرّف المقال السريالية كحركة فنية وثقافية نشأت في باريس في العشرينيات، متأثرة بنظريات فرويد عن العقل الباطن. يوضح أن هدفها كان تحرير الخيال من قيود المنطق من خلال دمج عالم الحلم بالواقع. يستعرض تقنيات الحركة مثل 'الكتابة الآلية' وأشهر فنانيها مثل سلفادور دالي ورينيه ماغريت. ويخلص إلى أن تأثير السريالية لا يزال قوياً في الفن الحديث من خلال فتحها الباب أمام اس…

**Exemple 2** — 218 mots de document → 82 mots de résumé.

> **Document (extrait) :** يعتبر الكاتب التشيكي الذي كان يكتب بالألمانية، فرانز كافكا (1883-1924)، واحدًا من أكثر الكتاب تأثيرًا وأصالة في القرن العشرين. على الرغم من أنه لم ينشر سوى عدد قليل من الأعمال في حياته، إلا أن رواياته وقصصه القصيرة، التي نشر معظمها بعد وفاته، قد تركت بصمة لا تمحى على الأدب والفلسفة والفكر الحديث، حتى أن صفة 'كافكاوي' (Kafkaesque) أصبحت تستخدم لوصف المواقف العبثية والسريالية والبيروقراطية الخانقة التي تشبه العوالم التي خلقها في كتاباته. تتميز أعمال كافكا، مثل روايات 'المحاكمة'…
>
> **Résumé :** يحلل المقال التأثير العميق والدائم للكاتب فرانز كافكا على الأدب والفكر في القرن العشرين، ويوضح كيف أصبحت صفة 'كافكاوي' مصطلحًا عالميًا لوصف العبثية والبيروقراطية الخانقة. ويستعرض المقال السمات الرئيسية لأعمال كافكا، مثل الأجواء الكابوسية وشعور أبطاله بالاغتراب والعجز أمام سلطات غامضة، معتبرًا إياه رائدًا في تصوير قلق الإنسان الحديث. ويناقش المقال التفسيرات ا…

### Langues

Arabe (100 % de script arabe sur 400 documents échantillonnés). La détection est basée sur les caractères, pas sur un modèle de langue.

### Valeurs manquantes

0 NULL sur toutes les colonnes ; 0 article/résumé vide.

### Doublons

0 document dupliqué ; 12 résumés dupliqués (0,46 %) ; 5 résumés présents dans plusieurs splits.

### Données incorrectes ou inutilisables

14 résumés plus longs que l'article ; environ 32 % des résumés (32,2 % dans le train) commencent par une formule méta (« يشرح المقال… », « يعرّف المقال… ») ; longueurs très uniformes ; provenance non documentée.

### Adéquation réelle à la tâche NLP

Résumé abstractif en arabe ; utile pour évaluation/démo, pas pour un entraînement massif.

### Points forts et limites

**Points forts :** Très propre, 8 thèmes équilibrés, aucune valeur manquante, texte arabe natif.

**Limites :** Petit volume (2 594) ; style des résumés évoquant une génération automatique ; arabe uniquement ; aucun PDF natif.

### Conclusion : **À VÉRIFIER**

**Justification :** dataset très propre techniquement, mais trop petit et trop uniforme pour servir de base d’entraînement principale. Le style méta-descriptif massif doit être confirmé auprès de la source. À utiliser en évaluation, démonstration ou test de robustesse, après vérification de la provenance et de la licence.

---

## 3. `03_XSUM_EN`

### Identification

- **Chemin :** `DATASETS/Summarization/03_XSUM_EN`
- **Format :** Parquet (3 fichiers) ; colonnes de type `string`.
- **Taille disque :** 317,37 Mo.
- **Nombre d’exemples :** **226 711**.
- **Splits (train / validation / test) :** 204 045 / 11 332 / 11 334.
- **Colonnes (3) :** `document, summary, id`.

### Statistiques principales

| Split | Lignes | Mots/doc (moy.) | Mots/résumé (moy.) | Docs vides | Doublons docs |
|---|---|---|---|---|---|
| train | 204 045 | 373,9 | 21,1 | 28 | 199 |
| validation | 11 332 | 369,1 | 21,1 | 5 | 4 |
| test | 11 334 | 376,1 | 21,1 | 1 | 4 |

- **Longueur des documents :** moy. 373,7 mots ; médiane 295 ; p95 926 ; max 29 189.
- **Longueur des résumés :** moy. 21,1 mots ; médiane 21 ; p95 29 ; max 86.
- **Taux de compression global (mots résumé / mots document) :** 5,6 %.
- **Couverture lexicale du résumé par le document (échantillon 250) :** 60,3 %.
- **IDs :** 226 711 uniques pour 226 711 lignes.

### Exemples réels

**Exemple 1** — 400 mots de document → 18 mots de résumé.

> **Document (extrait) :** The full cost of damage in Newton Stewart, one of the areas worst affected, is still being assessed. Repair work is ongoing in Hawick and many roads in Peeblesshire remain badly affected by standing water. Trains on the west coast mainline face disruption due to damage at the Lamington Viaduct. Many businesses and householders were affected by flooding in Newton Stewart after the River Cree overflowed into the town. First Minister Nicola Sturgeon visited the area to inspect t…
>
> **Résumé :** Clean-up operations are continuing across the Scottish Borders and Dumfries and Galloway after flooding caused by Storm Frank.

**Exemple 2** — 155 mots de document → 17 mots de résumé.

> **Document (extrait) :** A fire alarm went off at the Holiday Inn in Hope Street at about 04:20 BST on Saturday and guests were asked to leave the hotel. As they gathered outside they saw the two buses, parked side-by-side in the car park, engulfed by flames. One of the tour groups is from Germany, the other from China and Taiwan. It was their first night in Northern Ireland. The driver of one of the buses said many of the passengers had left personal belongings on board and these had been destroyed.…
>
> **Résumé :** Two tourist buses have been destroyed by fire in a suspected arson attack in Belfast city centre.

### Langues

Anglais (100 % de script latin sur 400 documents échantillonnés). La détection est basée sur les caractères, pas sur un modèle de langue.

### Valeurs manquantes

0 NULL ; 34 documents vides (28 train, 5 validation, 1 test) ; 0 résumé vide.

### Doublons

223 documents dupliqués ; 115 paires dupliquées ; 1 066 résumés dupliqués ; 14 documents présents dans plusieurs splits.

### Données incorrectes ou inutilisables

116 documents < 10 mots ; 54 résumés < 3 mots ; 287 résumés ≥ document ; 4 documents avec balises HTML ; 166 URLs ; 31 754 documents avec espaces multiples ; queue longue jusqu’à 29 189 mots.

### Adéquation réelle à la tâche NLP

Résumé abstractif d’actualités en anglais ; très adapté à un module de résumé court.

### Points forts et limites

**Points forts :** Grand corpus de référence, IDs uniques, résumés réellement abstractifs, qualité globale bonne.

**Limites :** Anglais et actualités uniquement ; résumés très courts (21 mots) ; quelques documents vides et doublons/leakage mineurs ; aucun PDF.

### Conclusion : **ACCEPTÉ**

**Justification :** corpus de référence, volumineux et globalement propre. Les 34 documents vides, les doublons et le léger chevauchement train/test sont faciles à filtrer. Excellent pour un résumé abstractif court en anglais.

---

## 4. `04_CNN_DAILYMAIL_EN`

### Identification

- **Chemin :** `DATASETS/Summarization/04_CNN_DAILYMAIL_EN`
- **Format :** Parquet (6 fichiers, dont 1 copie exacte) ; colonnes de type `string`.
- **Taille disque :** 1 045,60 Mo (798,31 Mo sans le shard dupliqué).
- **Nombre d’exemples :** **311 971** (mais **407 675** si tous les fichiers sont chargés).
- **Splits (train / validation / test) :** 287 113 / 13 368 / 11 490.
- **Colonnes (3) :** `article, highlights, id`.

### Statistiques principales

| Split | Lignes | Mots/doc (moy.) | Mots/résumé (moy.) | Docs vides | Doublons docs |
|---|---|---|---|---|---|
| train | 287 113 | 691,6 | 51,5 | 0 | 3 108 |
| validation | 13 368 | 675,0 | 57,5 | 0 | 0 |
| test | 11 490 | 682,3 | 54,7 | 0 | 2 |

- **Longueur des documents :** train : moy. 691,6 mots ; médiane 632 ; p95 1 363 ; max 2 347.
- **Longueur des résumés :** train : moy. 51,5 mots ; médiane 48 ; p95 90 ; max 1 296 (max validation 1 440).
- **Taux de compression global (mots résumé / mots document) :** 7,5 %.
- **Couverture lexicale du résumé par le document (échantillon 250) :** 79,1 %.
- **IDs :** 311 971 uniques pour 311 971 lignes effectives ; **95 704 doublons d’ID** si tous les fichiers sont chargés.

### Exemples réels

**Exemple 1** — 455 mots de document → 41 mots de résumé.

> **Document (extrait) :** LONDON, England (Reuters) -- Harry Potter star Daniel Radcliffe gains access to a reported £20 million ($41.1 million) fortune as he turns 18 on Monday, but he insists the money won't cast a spell on him. Daniel Radcliffe as Harry Potter in "Harry Potter and the Order of the Phoenix" To the disappointment of gossip columnists around the world, the young actor says he has no plans to fritter his cash away on fast cars, drink and celebrity parties. "I don't plan to be one of th…
>
> **Résumé :** Harry Potter star Daniel Radcliffe gets £20M fortune as he turns 18 Monday . Young actor says he has no plans to fritter his cash away . Radcliffe's earnings from first five Potter films have been held in trust fund .

**Exemple 2** — 698 mots de document → 49 mots de résumé.

> **Document (extrait) :** Editor's note: In our Behind the Scenes series, CNN correspondents share their experiences in covering news and analyze the stories behind the events. Here, Soledad O'Brien takes users inside a jail where many of the inmates are mentally ill. An inmate housed on the "forgotten floor," where many mentally ill inmates are housed in Miami before trial. MIAMI, Florida (CNN) -- The ninth floor of the Miami-Dade pretrial detention facility is dubbed the "forgotten floor." Here, inm…
>
> **Résumé :** Mentally ill inmates in Miami are housed on the "forgotten floor" Judge Steven Leifman says most are there as a result of "avoidable felonies" While CNN tours facility, patient shouts: "I am the son of the president" Leifman says the system is unjust and he's fighting for change .

### Langues

Anglais (100 % de script latin sur 400 documents échantillonnés). La détection est basée sur les caractères, pas sur un modèle de langue.

### Valeurs manquantes

0 NULL ; 0 article/résumé vide.

### Doublons

Après exclusion du shard dupliqué : 3 111 documents dupliqués, 3 101 paires, 5 042 résumés ; 1 document inter-splits. Si tous les fichiers sont chargés : 98 815 documents dupliqués et 95 704 IDs dupliqués.

### Données incorrectes ou inutilisables

Un shard entier est dupliqué à l’identique (SHA-256 identique) ; 33 résumés ≥ document ; 21 caractères de remplacement ; 4 079 URLs ; 14 documents avec HTML ; style « highlights » en puces, souvent extractif ; résumés aberrants jusqu’à 1 440 mots.

### Adéquation réelle à la tâche NLP

Résumé d’articles de presse longs en anglais ; bon pour l’entraînement, avec cibles de style puces.

### Points forts et limites

**Points forts :** Grand volume, articles longs, corpus de référence, IDs uniques après déduplication.

**Limites :** Shard dupliqué à exclure impérativement ; cibles en puces/extractives ; anglais et actualités ; bruit mineur (URLs, caractères de remplacement).

### Conclusion : **ACCEPTÉ**

**Justification :** excellent corpus pour le résumé long en anglais, **à condition d’exclure le shard dupliqué** et de dédupliquer avant tout split. Sans cette action, le train contient 95 704 lignes fantômes et les métriques sont faussées. Les cibles `highlights` sont en style puces, souvent extractives.

---

## 5. `05_ARXIV_EN`

### Identification

- **Chemin :** `DATASETS/Summarization/05_ARXIV_EN`
- **Format :** Parquet (2 fichiers seulement) ; colonnes de type `string`.
- **Taille disque :** 316,39 Mo.
- **Nombre d’exemples :** **19 976**.
- **Splits (train / validation / test) :** 13 536 / absent / 6 440.
- **Colonnes (2) :** `article, abstract`.

### Statistiques principales

| Split | Lignes | Mots/doc (moy.) | Mots/résumé (moy.) | Docs vides | Doublons docs |
|---|---|---|---|---|---|
| train | 13 536 | 6 016,4 | 265,0 | 8 | 7 |
| validation | absent | — | — | — | — |
| test | 6 440 | 5 905,9 | 163,1 | 0 | 0 |

- **Longueur des documents :** global : moy. 5 980,8 mots ; médiane 4 953 ; p95 13 638 ; max 94 655.
- **Longueur des résumés :** global : moy. 232,2 mots ; médiane 162 ; p95 357 ; max 12 139.
- **Taux de compression global (mots résumé / mots document) :** 3,9 % (test : 2,8 %).
- **Couverture lexicale du résumé par le document (échantillon 250) :** 55,8 %.

### Exemples réels

**Exemple 1** — 6 681 mots de document → 201 mots de résumé.

> **Document (extrait) :** helical dirac fermions exist at the surface of a topological insulator . there is an odd number of dirac points in the surface state two dimensional honeycomb lattice brillouin zone which are topologically protected . hasan , qi1,moore , hsieh1,chen spin and angular resolved photoemission ( arpes ) reveals spin - momentum ( @xmath1 ) locking @xcite with in plane spin component perpendicular to @xmath1 . another important feature of the helical dirac fermions observed in topol…
>
> **Résumé :** the topological protected electronic states on the surface of a topological insulator can progressively change their fermi cross - section from circular to a snowflake shape as the chemical potential is increased above the dirac point because of an hexagonal warping term in the hamiltonian . another effect of warping is to change the spin texture which exist…

**Exemple 2** — 6 363 mots de document → 282 mots de résumé.

> **Document (extrait) :** the parker ( or the magnetic buoyancy ) instability arises in a stratified plasma , which is partially supported against gravity by a magnetic field . it was originally proposed by parker that the magnetic buoyancy resulting in this system is a mechanism for the formation of sunspots @xcite . since then the theory of the magnetic buoyancy instability has been developed in numerous papers @xcite and extended to include various effects , such as pressure anisotropy @xcite , dou…
>
> **Résumé :** we analytically and numerically study the analogue of the parker ( magnetic buoyancy ) instability in a uniformly rotating plasma screw pinch confined in a cylinder . uniform plasma rotation is imposed to create a centrifugal acceleration , which mimics the gravity required for the classical parker instability . the goal of this study is to determine how the…

### Langues

Anglais (100 % de script latin sur 400 documents échantillonnés). La détection est basée sur les caractères, pas sur un modèle de langue.

### Valeurs manquantes

0 NULL ; 8 articles vides (train) ; 0 résumé vide.

### Doublons

7 documents dupliqués ; 0 paire dupliquée ; 2 résumés dupliqués ; aucun chevauchement train/test détecté.

### Données incorrectes ou inutilisables

Un seul shard d’entraînement sur 15 (`train-00001-of-00015`) ; aucun split validation ; 793 résumés > 400 mots dans le train, dont 472 > 800 et 298 > 2 000 (max 12 139) ; 338 résumés ≥ document ; 99 % des documents contiennent des jetons LaTeX (`@xmath`, `@xcite`) ; 200 documents train > 20 000 mots ; test beaucoup plus propre (max résumé 290 mots).

### Adéquation réelle à la tâche NLP

Résumé d’articles scientifiques en anglais ; le plus proche d’un usage PDF académique, mais nécessite un nettoyage.

### Points forts et limites

**Points forts :** Domaine scientifique, documents longs, test propre, pertinence forte pour des PDF académiques.

**Limites :** Corpus incomplet (1/15 du train, pas de validation) ; enregistrements corrompus dans le train ; artefacts LaTeX ; contexte très long ; anglais uniquement.

### Conclusion : **À VÉRIFIER**

**Justification :** le domaine scientifique est le plus proche du cas d’usage PDF académique, et le test est propre. Mais le dossier est incomplet (1/15 du train, pas de validation) et le train contient des résumés aberrants. À compléter et nettoyer avant usage ; en l’état, utilisable pour l’évaluation sur le test et pour un prototype, pas pour un entraînement fiable.

---

## 6. `XL_SUM_ARABIC`

### Identification

- **Chemin :** `DATASETS/Summarization/XL_SUM_ARABIC`
- **Format :** Parquet (3 fichiers) ; colonnes de type `string`.
- **Taille disque :** 110,93 Mo.
- **Nombre d’exemples :** **46 897**.
- **Splits (train / validation / test) :** 37 519 / 4 689 / 4 689.
- **Colonnes (5) :** `id, url, title, summary, text`.

### Statistiques principales

| Split | Lignes | Mots/doc (moy.) | Mots/résumé (moy.) | Docs vides | Doublons docs |
|---|---|---|---|---|---|
| train | 37 519 | 428,7 | 25,6 | 0 | 94 |
| validation | 4 689 | 379,7 | 23,8 | 0 | 0 |
| test | 4 689 | 378,8 | 23,8 | 0 | 0 |

- **Longueur des documents :** moy. 418,8 mots ; médiane 314 ; p95 1 101 ; max 8 149.
- **Longueur des résumés :** moy. 25,2 mots ; médiane 24 ; p95 41 ; max 236.
- **Taux de compression global (mots résumé / mots document) :** 6,0 %.
- **Couverture lexicale du résumé par le document (échantillon 250) :** 48,4 %.
- **IDs :** 46 897 uniques pour 46 897 lignes.

### Exemples réels

**Exemple 1** — 525 mots de document → 8 mots de résumé.

> **Document (extrait) :** وكان الرئيس الأوكراني المؤقت، الكسندر تورتشينوف، قد أمر بسحب جميع القوات الأوكرانية من القرم. وسيطرت قوات روسية صباح الاثنين على قاعدة بحرية أوكرانية في فيودوسيا، في ثالث هجوم من نوعه خلال 48 ساعة، وذلك بحسب تصريحات مسؤولين أوكرانيين لبي بي سي . وقال المتحدث باسم وزارة الدفاع الأوكرانية فلاديسلاف سيليزنيوف إن القوات الروسية هاجمت القاعدة وألقت القبض على الجنود الأوكرانيين في قاعدة فيودوسيا وقيدت أيادي ضباطهم. ومن المتوقع أن تسيطر الأزمة الأوكرانية على قمة مجموعة الدول الصناعي…
>
> **Résumé :** بدأت القوات الأوكرانية الانسحاب من شبه جزيرة القرم.

**Exemple 2** — 462 mots de document → 40 mots de résumé.

> **Document (extrait) :** بحلول عام 2050 ستحتاج مصر إلى 21 مليار متر مكعب فوق حصتها الحالية بحسب خبراء وأثار هذا الإعلان ردود فعل غاضبة في مصر وصل بعضها إلى التساؤل عن إمكانية تنفيذ عملية عسكرية ضد إثيوبيا لمنع بناء السد لكن محمد نصر الدين علام، وزير الموارد المائية والرى الأسبق استبعد هذا الخيار مؤكدا أن النزاع حول ملف "مياه النيل" لايمكن حله سوى بالطريق السلمي والمفاوضات. والنيل الأزرق هو أحد فرعي نهر النيل وهو الذي يمد مصر بنحو 60 في المئة من حصتها السنوية من مياه النيل التي تبلغ 55 مليار مليمتر مك…
>
> **Résumé :** "هل سيتم تغيير العبارة الشهيرة للمؤرخ اليوناني هيرودوت أن "مصر هبة النيل"، تساؤل طرحه مدونون وناشطون مصريون على مواقع التواصل الإجتماعي بعد أن اعلنت الحكومة الإثيوبية بدء تحويل مجرى النيل الازرق أحد روافد نهر النيل تمهيدا لبناء سد "النهضة" الإثيوبي.

### Langues

Arabe (100 % de script arabe sur 400 documents échantillonnés). La détection est basée sur les caractères, pas sur un modèle de langue.

### Valeurs manquantes

0 NULL ; 0 texte/résumé vide.

### Doublons

94 documents dupliqués (train) ; 0 paire dupliquée ; 113 résumés dupliqués ; aucun document inter-splits.

### Données incorrectes ou inutilisables

26 résumés < 3 mots ; 22 résumés > 100 mots ; 11 titres identiques au résumé ; 182 URLs dans le texte ; pas de HTML ni de caractère de remplacement.

### Adéquation réelle à la tâche NLP

Résumé abstractif d’actualités en arabe ; bon corpus de référence pour l’arabe.

### Points forts et limites

**Points forts :** Taille correcte, corpus standard, très propre, IDs uniques, résumés abstractifs (couverture lexicale la plus faible des cinq).

**Limites :** Arabe et actualités uniquement ; 94 doublons ; 26 résumés ultra-courts ; URLs ; aucun PDF.

### Conclusion : **ACCEPTÉ**

**Justification :** meilleur choix pour l’arabe : volume correct, corpus standard, texte propre, résumés abstractifs. Le nettoyage est limité (94 doublons, 26 résumés très courts, URLs).

---

## 7. Tableau comparatif des 5 datasets

| Dataset | Format | Lignes | Splits (T/V/Te) | Colonnes | Langue | Manquants | Doublons | Anomalie majeure | Verdict | Intérêt |
|---|---|---|---|---|---|---|---|---|---|---|
| 02_ARABIC_SUMMARIZATION | Parquet | 2 594 | 2 075 / 259 / 260 | title, article, summary, topic | AR | 0 NULL sur toutes les colonnes | 0 document dupliqué | 14 résumés plus longs que l'article | À VÉRIFIER | 2,5/5 |
| 03_XSUM_EN | Parquet | 226 711 | 204 045 / 11 332 / 11 334 | document, summary, id | EN | 0 NULL | 223 documents dupliqués | 116 documents < 10 mots | ACCEPTÉ | 4,5/5 |
| 04_CNN_DAILYMAIL_EN | Parquet | 311 971 | 287 113 / 13 368 / 11 490 | article, highlights, id | EN | 0 NULL | Après exclusion du shard dupliqué : 3 111 documents dupliqués, 3 101 paires, 5 042 résumés | Un shard entier est dupliqué à l’identique (SHA-256 identique) | ACCEPTÉ | 4,5/5 |
| 05_ARXIV_EN | Parquet | 19 976 | 13 536 / absent / 6 440 | article, abstract | EN | 0 NULL | 7 documents dupliqués | Un seul shard d’entraînement sur 15 (`train-00001-of-00015`) | À VÉRIFIER | 3/5 |
| XL_SUM_ARABIC | Parquet | 46 897 | 37 519 / 4 689 / 4 689 | id, url, title, summary, text | AR | 0 NULL | 94 documents dupliqués (train) | 26 résumés < 3 mots | ACCEPTÉ | 4/5 |

### Lecture du tableau

- **Volume :** CNN (311 971) > XSum (226 711) > XL-Sum (46 897) > arXiv (19 976) > Arabic Summarization (2 594).
- **Propreté :** Arabic Summarization et XL-Sum n’ont **aucune valeur NULL ni texte vide** ; XSum et arXiv ont quelques documents vides ; CNN n’a pas de vide mais un shard dupliqué.
- **Adéquation PDF :** arXiv est le plus proche du domaine, mais le plus fragile en l’état ; CNN et XSum sont des actualités, pas des PDF.
- **Langue :** deux corpus arabes, trois anglais ; aucun corpus bilingue aligné.

---

## 8. Couverture fonctionnelle du projet

| Besoin du projet | Couverture | Datasets | Commentaire |
|---|---|---|---|
| Résumé anglais | Oui | XSum, CNN/DailyMail, arXiv | Trois styles : abstractif court, puces/extractif long, scientifique. |
| Résumé arabe | Oui | XL-Sum Arabic, 02_ARABIC_SUMMARIZATION | XL-Sum est la base fiable ; 02 est à vérifier. |
| Traduction | Non | — | Aucune paire parallèle anglais↔arabe ou français↔autre. |
| Analyse / classification | Partielle | 02 (topic), autres | Pas de labels d’analyse ; seuls les thèmes du dataset 02. |
| Extraction d’informations | Non | — | Pas d’annotations entités/relations/QA. |
| PDF natif (layout, OCR, tableaux) | Non | — | Texte déjà extrait ; aucun PDF, aucune annotation de mise en page. |

**Conséquence :** ces 5 datasets permettent de construire et d’évaluer un module de **résumé** (anglais et arabe), mais **pas** les modules de traduction, d’extraction ou de compréhension PDF native. Il faudra ajouter des corpus dédiés pour ces briques.

---

## 9. Recommandations opérationnelles

1. **Exclure immédiatement le shard CNN dupliqué.** Garder un seul des deux fichiers `train-00002-of-00003*.parquet` ; vérifier par SHA-256 avant tout chargement. Construire un manifeste de fichiers autorisés plutôt qu’un `glob('*.parquet')`.
2. **Filtrer avant entraînement / évaluation :** documents vides, résumés < 3 mots, résumés ≥ document, documents < 10 mots, doublons exacts et normalisés, chevauchements train/test.
3. **Compléter arXiv** : télécharger les 14 shards d’entraînement manquants et créer un split validation. En attendant, utiliser le test (6 440 lignes, propre) pour l’évaluation et un sous-ensemble nettoyé du train pour le prototypage.
4. **Nettoyer les 793 résumés aberrants d’arXiv** (seuil > 400 mots) et vérifier les 338 lignes où le résumé dépasse le document. Les artefacts LaTeX (`@xmath`, `@xcite`) doivent être conservés ou normalisés de façon explicite.
5. **Vérifier la provenance de `02_ARABIC_SUMMARIZATION`** avant de l’utiliser en entraînement. Le style des résumés suggère une génération automatique ; l’utiliser plutôt comme jeu d’évaluation/démo.
6. **Prioriser XL-Sum Arabic** pour l’arabe et **XSum + CNN** pour l’anglais. arXiv est un bon candidat pour le domaine académique après complétion.
7. **Ajouter des corpus manquants** : traduction parallèle, QA/extraction, et si possible un corpus PDF avec layout/OCR, pour couvrir les autres promesses du projet.

### Ordre d’intégration suggéré

| Priorité | Dataset | Usage recommandé |
|---|---|---|
| P1 | CNN/DailyMail | Entraînement au résumé long anglais, après exclusion du shard dupliqué et déduplication. |
| P1 | XSum | Entraînement/évaluation au résumé abstractif court anglais. |
| P2 | XL-Sum Arabic | Entraînement/évaluation au résumé arabe. |
| P2 | arXiv | Prototype de résumé scientifique après complétion et nettoyage ; test propre pour l’évaluation. |
| P3 | 02_ARABIC_SUMMARIZATION | Évaluation/démonstration arabe après vérification de la provenance. |

---

## 10. Erreurs rencontrées et corrections

1. **Python absent du `PATH`** : `python` ouvrait l’alias Microsoft Store. Solution : utiliser `py -3.12` (Python 3.12.10 installé localement).
2. **`pyarrow` absent** : installation via pip. Le premier essai a dépassé le timeout ; réinstallation avec `--only-binary=:all:` réussie (pyarrow 26.0.1).
3. **Agrégation CNN erronée dans un premier script** : les statistiques des 3 shards d’entraînement s’écrasaient dans un dictionnaire, donnant 120 562 lignes au lieu de 311 971. Le script a été corrigé et relancé ; les chiffres du rapport sont ceux du recalcul.
4. **Détection de langue statistique impossible** : `langdetect` n’était pas installable dans l’environnement. Solution : détection par script Unicode, suffisante pour distinguer arabe et latin, mais moins fine que spacy/langid/fastText.
5. **Shard CNN dupliqué** : détecté par comparaison SHA-256 ; il gonflait les totaux et les doublons. Tous les chiffres CNN sont donnés après exclusion.

---

## 11. Limites de ce rapport

- Les compteurs de doublons sont **exacts** (hachage), pas sémantiques : des quasi-doublons reformulés peuvent subsister.
- La détection de langue est **fondée sur le script**, pas sur un modèle statistique ; elle ne mesure pas la qualité de l’arabe (MSA vs dialecte).
- La couverture lexicale et la recherche de fuite résumé→document sont **indicatives**, calculées sur des échantillons.
- La provenance, les licences et l’historique de création des datasets **n’ont pas été vérifiés en ligne**.
- Aucun modèle n’a été entraîné ; aucune performance de résumé n’est donc mesurée.

---

## 12. Fichiers produits

- `RAPPORT_ANALYSE_DATASETS.md` : ce rapport détaillé.
- `RAPPORT_ANALYSE_DATASETS.csv` : rapport comparatif structuré (séparateur `;`, UTF-8 BOM, ouvrable dans Excel).
- `analysis/analyze_datasets.py` : profilage principal (schémas, manquants, doublons, longueurs, langues).
- `analysis/deep_checks.py` : vérifications ciblées (shard CNN, outliers arXiv, style arabe, XL-Sum).
- `analysis/cnn_corrected.py` : recalcul CNN hors shard dupliqué.
- `analysis/check_all_columns.py` : contrôle NULL/vides sur toutes les colonnes.
- `analysis/leakage_check.py` : recherche de fuite résumé→document.
- `analysis/generate_report.py` : génération de ce rapport et du CSV.
- `analysis/output/*.json` : résultats bruts reproductibles.
- `analysis/output/LISEZ_MOI.txt` : note sur les fichiers bruts (dont la correction CNN).

**Les fichiers de `DATASETS/` n’ont été ouverts qu’en lecture ; aucun contenu original n’a été modifié.**