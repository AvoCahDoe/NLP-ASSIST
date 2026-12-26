# Recommandation finale — Datasets de traduction

**Projet :** PDF NLP Assistant — Intelligent PDF Processing Platform
**Périmètre :** 3 datasets, 6 fichiers Parquet, 2 107 822 lignes vérifiées, 449,98 Mo
**Date :** 10 décembre 2026

---

## 1. Classement final

| Rang | Dataset | Note pondérée /10 | Rôle recommandé |
|---|---|---:|---|
| **1** | **MultiUN** | **7,68** | **Dataset principal d’entraînement** (ar-fr et ar-en) |
| **2** | **FLORES-200** | **6,88** | **Benchmark d’évaluation** (validation/test) et contrôle de qualité |
| **3** | **Tatoeba Parallel Sentences** | **3,85** | **Écarté du choix principal** ; appoint conversationnel en-ar éventuel |

Pondération utilisée : volume 15 %, couverture ar-fr 20 %, couverture ar-en 15 %, qualité 20 %, diversité 10 %, splits 5 %, facilité 5 %, adaptation au projet 10 %.

---

## 2. Réponses aux questions de décision

### 2.1 Meilleur dataset global

**MultiUN.** C’est le seul dataset qui combine :

- un volume réellement exploitable : **2 077 305 paires** (1 084 348 ar-en + 992 957 ar-fr) ;
- les **deux directions utiles** au projet (ar-fr et ar-en), réversibles ;
- un registre **formel administratif/diplomatique/juridique**, proche des documents PDF à traduire ;
- une excellente propreté d’encodage : **0 null, 0 chaîne vide, 0 `U+FFFD`, 0 caractère de contrôle**.

Ses défauts sont réels mais traitables : dataset vraisemblablement incomplet (1 shard sur 9 et 1 sur 10), ~1,8 % de lignes à source latine avec des décalages de listes, 11-12 % de paires dupliquées (surtout des formules), quelques blocs documentaires géants et des artefacts de table.

### 2.2 Meilleur dataset pour l’arabe → français

**MultiUN**, sans concurrence : **992 957 paires ar-fr**. FLORES-200 n’offre que **2 009 paires** (évaluation), et Tatoeba **aucune**.

### 2.3 Meilleur dataset pour l’arabe → anglais

**MultiUN** : **1 084 348 paires ar-en**. Tatoeba apporte **28 508 paires** en-ar conversationnelles, utiles comme complément de registre mais insuffisantes comme corpus principal.

### 2.4 Dataset à éliminer

**Tatoeba Parallel Sentences** est écarté du choix principal pour quatre raisons :

1. **Aucune paire ar-fr**, alors que c’est la direction centrale du projet.
2. **Volume insuffisant** : 28 508 paires, contre 2,08 M pour MultiUN.
3. **Registre inadapté** : phrases conversationnelles de 4,6 à 6,3 mots en moyenne, très éloignées de la prose documentaire.
4. **Bruit vérifié** : 4 paires non traduites ou mal alignées, dont « Dan believed that Linda was cheating on him. » → « Dan assaulted Linda » (contresens), et « I stayed there for three days. » → « eng I stayed there for three days. ».

Il peut rester un **corpus d’appoint** pour un prototype conversationnel en-ar, après nettoyage, mais il ne doit pas être le socle du projet.

### 2.5 Datasets nécessitant un nettoyage

| Dataset | Priorité | Nettoyage requis |
|---|---|---|
| **MultiUN** | **Haute** | filtrer les lignes sans lettres (1 910 + 1 707), les lignes « Arabic » (55 + 68), les blocs > 200 mots (525 + 414, dont 46 + 9 > 1 000 mots), les sources à majorité latine (20 134 + 18 754), dédupliquer les paires, normaliser les espaces insécables/HTML/URL, créer les splits |
| **Tatoeba** | Moyenne (si conservé) | supprimer les 4 lignes non arabes, décider du sort des 2 974 doublons anglais, retirer les 75 phrases arabes communes entre `dev` et `train` |
| **FLORES-200** | Faible | projeter les 204 colonnes, choisir une politique de diacritiques arabes, ne pas entraîner dessus |

### 2.6 Problèmes de licence et de provenance

**Aucun fichier `README`, `LICENSE` ou `CITATION` n’est présent dans `DATASETS/TRANSLATION/`.**

Les métadonnées Parquet de MultiUN mentionnent seulement un export de type Hugging Face (`translation` avec langues `ar/en` ou `ar/fr`), sans nom de dépôt ni licence.

**Statut : Non vérifié** pour les trois datasets. Avant diffusion d’un modèle ou du dataset transformé, il faudra :

1. retrouver le dépôt d’origine (probablement Hugging Face) ;
2. vérifier la licence de chaque dataset ;
3. conserver la trace de la provenance dans le projet ;
4. vérifier les conditions d’usage des documents ONU pour MultiUN.

---

## 3. Choix final

### Dataset principal : MultiUN

**Justification :** seul dataset couvrant ar-fr **et** ar-en avec un volume d’entraînement crédible, dans un registre proche des PDF administratifs et juridiques.

**Utilisation recommandée :**

- entraînement sur les deux configurations (ar-en et ar-fr), directions inversées par échange des colonnes ;
- sous-échantillonnage optionnel pour les machines modestes (100 000 à 300 000 paires équilibrées par longueur) ;
- validation/test internes créés après déduplication.

### Dataset d’évaluation : FLORES-200

**Justification :** 2 009 phrases par langue, **0 null, 0 doublon, 0 fuite entre splits**, alignement triplet parfait. C’est la référence idéale pour comparer les modèles, à condition de ne pas l’utiliser en entraînement.

**Utilisation recommandée :**

- `dev` (997 phrases) : validation ;
- `devtest` (1 012 phrases) : test ;
- métriques : BLEU, chrF++ et, si disponible, COMET ;
- évaluer les quatre directions : ar→fr, fr→ar, ar→en, en→ar.

### Dataset écarté : Tatoeba

**Justification :** pas d’ar-fr, volume faible, phrases trop courtes, registre conversationnel, bruit d’alignement. Conservation facultative comme corpus d’appoint en-ar après nettoyage.

---

## 4. Plan d’action recommandé

### Étape 1 — Préparation de MultiUN

1. Aplatir la colonne `struct<ar, cible>` en deux colonnes `source` / `target`.
2. Supprimer les lignes sans aucune lettre latine ou arabe (1 910 + 1 707).
3. Supprimer les lignes dont la source vaut littéralement `Arabic` (55 + 68).
4. Exclure les textes > 200 mots (525 + 414) ; redécouper si l’on veut conserver l’information.
5. Exclure les lignes dont la source n’a pas de majorité arabe (20 134 + 18 754), ou les inspecter manuellement.
6. Normaliser : `U+00A0` → espace, suppression HTML/URL, normalisation des espaces, politique unique pour les diacritiques arabes.
7. Dédupliquer les paires exactes (126 726 + 110 728) **avant** de découper.
8. Créer les splits train/validation/test (98 / 1 / 1) en groupant par phrase source normalisée, pour éviter qu’une même phrase apparaisse dans deux splits.

### Étape 2 — Préparation de FLORES-200

1. Projeter les colonnes `arb_Arab`, `fra_Latn`, `eng_Latn` (et éventuellement `arb_Latn`).
2. Appliquer la même politique de diacritiques que pour l’entraînement.
3. Conserver `dev` et `devtest` strictement séparés.

### Étape 3 — Modélisation

| Besoin | Recommandation |
|---|---|
| Baseline rapide et légère | **MarianMT** fine-tuné par direction (ar-fr, fr-ar, ar-en, en-ar) ; disponibilité de modèles pré-entraînés ar-fr à vérifier (Non vérifié) |
| Meilleure qualité multilingue | **mT5** (small/base) ou **NLLB-200-distilled-600M**, avec les codes `arb_Arab`, `fra_Latn`, `eng_Latn` |
| Contrainte matérielle étudiante | commencer sur 100 000–300 000 paires, longueur max 128–256 tokens, précision mixte, évaluation sur FLORES |

### Étape 4 — Évaluation

1. **FLORES `devtest`** : test de référence hors domaine.
2. **Test interne MultiUN** : mesure de la performance en domaine.
3. Comparer les directions et les registres ; documenter les écarts.

### Étape 5 — Intégration PDF

Aucun dataset ne fournit de PDF, de layout, d’OCR ni de contexte long. Le pipeline devra donc :

1. extraire le texte du PDF ;
2. nettoyer et segmenter en phrases ;
3. traduire phrase par phrase (ou par petits groupes) ;
4. réassembler le document en conservant la structure.

---

## 5. Risques et points de vigilance

| Risque | Impact | Mitigation |
|---|---|---|
| MultiUN incomplet (shards manquants) | Volume réel inférieur à 2,08 M | Vérifier la source d’origine avant de conclure à la complétude |
| Doublons de formules | Surpondération de certaines phrases | Déduplication exacte avant splits |
| Bruit d’alignement dans les listes | Traductions fausses | Filtrage par script + contrôle des lignes courtes |
| Blocs documentaires géants | Dépassement de contexte | Exclusion > 200 mots ou redécoupage |
| Diacritiques arabes variables | Incohérence train/éval | Politique de normalisation unique |
| FLORES hors domaine | Score non représentatif des PDF | Compléter par un test interne MultiUN |
| Licences non vérifiées | Risque juridique | Vérifier les licences avant diffusion |
| Pas de contexte documentaire | Traductions de phrases décontextualisées | Segmenter et réassembler avec soin ; envisager un post-traitement |

---

## 6. Ce qu’il faut retenir

- **3 datasets** analysés, **6 fichiers**, **2 107 822 lignes** vérifiées.
- **MultiUN** est le dataset principal : seul à couvrir ar-fr et ar-en avec un volume crédible, malgré un nettoyage nécessaire.
- **FLORES-200** est le benchmark d’évaluation : très propre, mais trop petit pour entraîner.
- **Tatoeba** est écarté du choix principal : pas d’ar-fr, trop petit, trop conversationnel, bruit d’alignement.
- **Licences et provenance : Non vérifiées** — à documenter avant toute diffusion.
