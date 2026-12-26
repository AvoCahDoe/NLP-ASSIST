# MASTER_ISSUES_AND_GAPS
## PDF NLP Assistant — lacunes, contradictions et problèmes mesurés

**Date :** 12/12/2026
**Base :** fichiers réellement présents sur disque au 12/12/2026. Les anciens rapports n'ont pas été modifiés.

---

## 1. Problèmes bloquants ou majeurs

| # | Problème | Preuve mesurée | Impact |
|---|---|---|---|
| 1 | **Aucun dataset de Constituency Parsing** | Aucun treebank syntagmatique sur disque ; UD ne fournit que des dépendances | La technique « Constituency Parsing » ne peut pas être expérimentée |
| 2 | **Aucun dataset TTS dédié** | FLEURS/LibriSpeech/DVOICE sont ASR (audio + transcription), sans phonèmes ni prosodie | La synthèse vocale ne peut pas être entraînée ; ASR ≠ TTS |
| 3 | **Pas d'annotations de layout supervisées** | `DocLayNet_extra.zip` : 81 471 JSON = cellules texte (bbox, texte, police), aucune catégorie de layout dans l'échantillon de 300 | La Document Layout Analysis (tables, figures, titres) ne peut pas être entraînée ; PubLayNet est un dossier vide |
| 4 | **Pas de dataset NER français homogène** | AdminSet : 52 981 tokens ; FrenchNER : 1 427 194 tokens mais agrège multinerd/wikiner/multiconer avec licences hétérogènes | Le NER français est possible mais la qualité/licence doit être validée |
| 5 | **Pas d'anglais natif en classification** | Multilingual : 100 langues × 1 000, aucune colonne `eng_*` ; `translated` est une traduction automatique | La classification anglaise native est absente |
| 6 | **Fuite majeure DVOICE entre splits** | IDs de base recouvrants : train↔dev 1 376, train↔test 1 382, dev↔test 974 (sur 1 891 IDs uniques) | Un split officiel ne protège pas contre la fuite ; re-split par clip de base obligatoire |
| 7 | **Fuite inter-splits English-EWT** | 39 phrases dev↔train, 29 dev↔test, 53 test↔train (2,04 / 1,52 / 2,70 % du plus petit split) | Biais d'évaluation mineur mais réel ; déduplication avant test |
| 8 | **MultiUN incomplet** | 2 shards seulement : 1 sur 9 (ar-en) et 1 sur 10 (ar-fr) | Impossible de savoir si le corpus local est représentatif ; 2 077 305 paires locales seulement |
| 9 | **MultiUN redondant** | 793 285 phrases arabes communes aux 2 shards ; 153 486 et 145 840 doublons arabes internes | Double comptage si les deux configs sont fusionnées naïvement |

## 2. Problèmes modérés

| # | Problème | Preuve mesurée | Impact |
|---|---|---|---|
| 10 | Copie exacte d'un shard CNN/DailyMail | SHA-256 identique pour `train-00002-of-00003.parquet` et `(1)` ; 95 704 lignes | 407 675 lignes chargées au lieu de 311 971 |
| 11 | XSum doublons inter-splits | train↔validation 10 docs, train↔test 6, validation↔test 2 | Fuite mineure |
| 12 | Pas de splits officiels | Arabic News, Multilingual, MIRACL, AdminSet, FrenchNER, DocLayNet, GovDocs1 | Les résultats dépendront de splits construits maison |
| 13 | Pas de français en summarization | Seuls XSum (en), CNN/DM (en), XL-Sum (ar) | Résumé français impossible sans nouvelles données |
| 14 | Arabe = arabe égyptien (`ar_eg`) dans FLEURS | ClassLabel `lang_id` → `ar_eg` | Ne pas confondre avec la Darija (`DVOICE`) ni avec le MSA |
| 15 | Darija uniquement dans DVOICE | DVOICE = darija marocaine ; aucun NER/POS/parsing darija | Darija = speech seulement |
| 16 | DocLayNet : 2 PDF sans JSON | 81 473 PDF vs 81 471 JSON | Impact négligeable |
| 17 | GovDocs1 échantillon : 9 PDF chiffrés / 200 | pypdf `is_encrypted` | Nécessite un traitement des PDF protégés |
| 18 | French-GSD : XPOS absent | 100 % `_` dans la colonne XPOS | UPOS disponible, XPOS non ; ne pas confondre |
| 19 | French-GSD : DEPS vide | 0 token avec dépendances améliorées | Dependency parsing basique possible, enhanced non |
| 20 | FEATS manquants | 22,75 % (ar), 31,01 % (en), 38,11 % (fr) | Morphologie plus pauvre que ce qu'on pourrait croire |
| 21 | Lemmes manquants (en/fr) | 177 tokens (en), 38 (fr), 0 (ar) | Marginal |

## 3. Contradictions avec les anciens rapports

| Ancienne affirmation | Résultat vérifié | Source | Décision |
|---|---|---|---|
| NER : « 3 datasets, 12 fichiers, 95 272 lignes, 1 105 626 tokens, 16,312 Mo » | 13 fichiers Parquet ; **2 327 979 tokens** ; ANERCorp 25 008, AdminSet 52 981, FrenchNER 1 427 194, OpenNER 822 796 ; WikiANN **absent** | `output/ner_stats_v2.json` | Ancienne valeur non reproductible ; retenir la mesure actuelle |
| NER : « OpenNER 7,30 ; WikiANN 5,00 ; ANERCorp 4,65 » | WikiANN n'existe plus sur disque ; les notes ne sont pas recalculées ici | `ANALYSIS/NER/RAPPORT_ANALYSE_NER.md` | Classement provisoire, valable seulement si WikiANN revient |
| Classification : « 3 datasets, 4 fichiers, 129 401 exemples, 256,407 Mo » | **2 datasets, 2 fichiers, 128 000 lignes, 252,569 Mo** ; Silent Witness absent | `output/classification_stats.json` | Silent Witness non reproductible ; corriger les totaux |
| Embeddings : « 1 049 167 triplets » | **1 643 700 lignes MIRACL** (1 641 088 triplets uniques) | `output/embeddings_stats_v2.json` | Corriger |
| POS : « 1180 fichiers CoNLL-U » | 1 177 fichiers EWT dont seulement 3 splits officiels ; 3 + 3 pour ar/fr | `analyze_ud.py` | Compter les fichiers officiels, pas les sources |
| POS : « English-EWT 1,5M+ tokens » | **254 820 tokens** (3 splits officiels) | `output/ud_stats.json` | Corriger |
| POS : « NOUN 78,2 / 54,3 / 48,1 % » | **33,18 % (ar) / 16,90 % (en) / 18,82 % (fr)** | `output/ud_stats.json` | Corriger |
| POS : « English-EWT ~18,5 Mo » | 7,914 Mo (ZIP) | `list_dataset_files.py` | Corriger |
| POS : « doublons anglais ~0,5 % » | 2,04 / 1,52 / 2,70 % du plus petit split (phrases) | `output/ud_stats.json` | Remplacer |
| Summarization : « 5 datasets » (racine `RAPPORT_ANALYSE_DATASETS.md`) | **3 présents** : XSum, CNN/DailyMail, XL-Sum ; arXiv et Arabic Summarization absents | `inventory_broad.py` | Auditer seulement les 3 présents |
| Translation : « Tatoeba 28 508 paires » | Tatoeba **absent** du disque | `analyze_translation.py` | Non reproductible |
| Translation : « MultiUN 2 077 305 paires » | Confirmé : 1 084 348 + 992 957 | `output/translation_stats.json` | Conservé |
| Translation : « 791 764 phrases arabes communes » | 793 285 (écart de normalisation) | `output/translation_stats.json` | Ordre de grandeur confirmé |
| Embeddings : « 13 fichiers » | Confirmé : 7 MIRACL + 2 WikiMatrix + 4 STS17 | `analyze_embeddings_v2.py` | Conservé |
| WikiMatrix : « 100 langues » | Métadonnée déclarée 100 langues ; non vérifiable sur disque (colonne `non_english` mixte) ; heuristique = français dominant dans l'échantillon | `analyze_embeddings_v2.py` | Non vérifié |

## 4. Datasets absents du disque alors qu'ils sont attendus ou anciennement analysés

| Dataset | Attendu dans | Constat |
|---|---|---|
| WikiANN | NER | Absent |
| Europeana Newspapers NER | NER | Absent |
| Silent Witness | Classification | Absent |
| Tatoeba | Translation | Absent |
| Arabic Summarization (02) | Summarization | Absent |
| arXiv | Summarization | Absent |
| PubLayNet | PDF Documents | Dossier vide |
| GovDocs1 PDF Source | PDF DOCUMENTS | Dossier vide (les PDF sont dans `PDF_DOCUMENTS/03_GOVDOCS1_SAMPLE`) |
| RONEC | NER | Absent (et de toute façon roumain, pas français) |

## 5. Lacunes par langue

| Langue | Ce qui existe | Ce qui manque |
|---|---|---|
| **Arabe** | POS/parsing (PADT), NER (OpenNER main, ANERCorp), classification (Arabic News, Multilingual), embeddings (MIRACL ar), summarization (XL-Sum), traduction (MultiUN ar, FLORES), ASR (FLEURS ar_eg) | Résumé français→arabe ? Non ; TTS ; layout arabe ; arabe MSA en ASR (seulement égyptien) |
| **Français** | POS/parsing (GSD), NER (AdminSet, FrenchNER), classification (1 000 lignes), embeddings (MIRACL fr), traduction (FLORES, MultiUN ar-fr partiel), ASR (FLEURS fr_fr) | Summarization ; NER homogène ; classification à grande échelle ; TTS |
| **Anglais** | POS/parsing (EWT), NER (OpenNER (2)), classification (absente), embeddings (MIRACL en), summarization (XSum, CNN), traduction (MultiUN ar-en, FLORES), ASR (LibriSpeech, FLEURS en_us) | Classification documentaire native ; TTS |
| **Darija** | ASR seulement (DVOICE) | Tout le reste : NER, POS, classification, embeddings, summarization, translation, TTS |

## 6. Problèmes de licence et de provenance

| Dataset | Licence | Statut |
|---|---|---|
| UD English-EWT | CC BY-SA 4.0 (texte lu dans le ZIP) | Vérifié (texte présent) |
| UD French-GSD | CC BY-SA 4.0 (texte lu dans le ZIP) | Vérifié (texte présent) |
| UD Arabic-PADT | Termes PADT 1.0 (texte présent, non lu intégralement) | Non vérifié |
| Tous les autres | Aucun fichier de licence sur disque | Non vérifié |

Aucune restriction NonCommercial n'a été vérifiée. Aucun nom de dépôt d'origine n'est présent dans les métadonnées Parquet (seul un champ `huggingface` de features).

## 7. Fichiers en double ou espaces redondants

| Élément | Constat | Action recommandée |
|---|---|---|
| UD ZIP × 2 emplacements | `DATASETS/POS Tagging/...` et `DATASETS/parsing/...` : même SHA-256 pour chaque langue | Ne compter qu'une fois ; garder une seule copie plus tard |
| CNN shard `(1)` | Identique SHA-256 | Exclure du chargement |
| `DATASETS/PDF DOCUMENTS` vs `DATASETS/PDF_DOCUMENTS` | Deux dossiers distincts (DocLayNet vs GovDocs1) | Les fusionner logiquement dans l'organisation cible |
| `inspect_miracl.py`, `inspect_miracl2.py`, `inspect_sts17.py` | Scripts jetables à la racine | À archiver dans `ANALYSIS/MASTER/scripts/` ou supprimer plus tard (pas fait ici : suppression interdite) |

## 8. Risques de fuite (leakage) classés

| Risque | Niveau | Justification |
|---|---|---|
| DVOICE splits | **Élevé** | Même clip de base augmenté dans train/dev/test |
| Silent Witness (ancien) | Élevé mais non reproductible | Dataset absent |
| English-EWT | Faible-moyen | 2-3 % de phrases partagées |
| Arabic-PADT | Faible | 11 phrases test↔train (1,63 % du test) |
| French-GSD | Très faible | 2 phrases au total |
| XSum | Faible | 18 documents inter-splits |
| MultiUN ar-en vs ar-fr | Moyen | 793 285 phrases arabes communes : ce ne sont pas des paires identiques, mais la même source |
| CNN shard dupliqué | Moyen (technique) | Même fichier chargé deux fois |

## 9. Lacunes techniques du projet

1. **Pas d'OCR annoté** : aucun dataset OCR (texte image → texte) n'est présent. GovDocs1 et DocLayNet contiennent des PDF, mais pas de vérité terrain OCR.
2. **Pas de classification de type administratif** (facture, contrat, formulaire) : les labels documentaires existent (Multilingual `doc_type_v2`), mais aucun exemple de facture/contrat/formulaire n'a été démontré.
3. **Pas de dataset de QA documentaire** (question/réponse sur PDF).
4. **Pas de dataset de coreférence ni de RST** pour l'analyse du discours.
5. **Pas de données d'annotation visuelle de tables/figures** : seule la couche texte (cellules) est présente.
6. **Aucun corpus PDF natif en arabe/français vérifié** : la langue des PDF DocLayNet/GovDocs1 n'est pas vérifiée.

## 10. Conclusion

Le disque couvre correctement : POS, parsing de dépendances (3 langues), NER (ar/fr/en partiels), ASR (4 variétés), summarization (en/ar), traduction (ar-en/ar-fr), embeddings (ar/en/fr), classification (ar/fr partiel), et PDF en entrée. Il ne couvre pas : TTS, constituency parsing, layout analysis supervisé, OCR annoté, français en summarization, anglais natif en classification.
