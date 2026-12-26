# MASTER_FINAL_DATASET_DECISIONS
## PDF NLP Assistant — choix définitif ou provisoire par tâche

**Date :** 12/12/2026
**Règle :** un dataset n'est retenu que si son contenu a été inspecté. Les choix marqués « provisoire » dépendent d'une vérification non encore possible (licence, qualité, provenance).

---

## 1. Tableau de décision

| Task | Dataset principal | Secondaire | Training | Validation | Testing | Benchmark | À exclure | Langues | Statut |
|---|---|---|---|---|---|---|---|---|---|
| **Summarization** | XSum | CNN/DailyMail, XL-Sum Arabic | XSum train, CNN/DM train (shard `(1)` exclu) | XSum validation | XSum test | Aucun benchmark externe | CNN `train-00002-of-00003 (1)` | English, Arabic | DÉCIDÉ |
| **Translation** | MultiUN | FLORES-200 | MultiUN shards présents | FLORES `dev` | FLORES `devtest` | FLORES-200 | Tatoeba (absent) | Arabic↔French, Arabic↔English | PROVISOIRE (MultiUN incomplet) |
| **NER** | OpenNER 1.0 | ANERCorp (ar), OpenNER (2) (en), AdminSet-NER (fr), FrenchNER 4 Entities (fr) | OpenNER main train, OpenNER (2) train, AdminSet, FrenchNER | OpenNER dev | OpenNER test | ANERCorp test | WikiANN, Europeana, OpenNER (1) | Arabic, French, English | PROVISOIRE (licences) |
| **Classification** | Multilingual Document Classification | Arabic News Classification | Multilingual (document type/domain) | Split à construire | Split à construire | Aucun | Silent Witness (absent) | Arabic, French (pas d'anglais natif) | PROVISOIRE (pas de split) |
| **Embeddings** | MIRACL | WikiMatrix, STS17 | MIRACL train (ar/en/fr) | Aucun split officiel | STS17 | STS17 | Aucun | Arabic, French, English | DÉCIDÉ |
| **POS Tagging** | UD Arabic-PADT / English-EWT / French-GSD | Aucun | UD train | UD dev | UD test | Aucun | Aucun | Arabic, French, English | DÉCIDÉ |
| **Dependency Parsing** | UD Arabic-PADT / English-EWT / French-GSD | Aucun | UD train | UD dev | UD test | Aucun | Aucun | Arabic, French, English | DÉCIDÉ |
| **Constituency Parsing** | Aucun | Aucun | – | – | – | – | – | – | NON DISPONIBLE |
| **Speech ASR** | FLEURS | LibriSpeech (en), DVOICE (darija) | FLEURS train, LibriSpeech train-clean-100, DVOICE train (re-splitté) | FLEURS validation, LibriSpeech dev-clean | FLEURS test, LibriSpeech test-clean, DVOICE test | LibriSpeech test-clean | Splits DVOICE officiels (fuite) | Arabic (égyptien), Darija, French, English | DÉCIDÉ (re-split DVOICE) |
| **Speech TTS** | Aucun | Réutilisation ASR pour démonstration | – | – | – | – | – | – | NON DISPONIBLE |
| **PDF Documents** | DocLayNet_extra | GovDocs1 sample | Non défini | Non défini | Non défini | Aucun | PubLayNet (vide) | Non vérifié | PROVISOIRE |

## 2. Justification par tâche

### Summarization
- **XSum** est le corpus le plus propre et le plus volumineux des trois (226 711 lignes, 0 doublon inter-split significatif, anglais). Il devient le dataset principal.
- **CNN/DailyMail** apporte des documents longs (médiane 608-643 mots selon le split) mais un shard est dupliqué ; il est gardé en secondaire pour l'entraînement après exclusion du doublon.
- **XL-Sum Arabic** est le seul dataset arabe de résumé (46 897 paires) ; il est indispensable pour l'arabe.
- Aucun dataset français de summarization n'existe : la tâche reste impossible en français.
- Ce sont des corpus d'actualité, **pas** des documents administratifs PDF ; l'adaptation au PDF est une hypothèse à valider, pas un acquis.

### Translation
- **MultiUN** est le seul corpus d'entraînement (2 077 305 paires locales) : ar-en et ar-fr.
- **FLORES-200** est réservé à l'évaluation (2 009 phrases × 204 langues) : ce n'est pas un corpus d'entraînement.
- Le corpus local est **incomplet** (2 shards sur 19) : le volume officiel est plus grand, le volume local seul est vérifié.
- Attention : 793 285 phrases arabes sont partagées entre les deux configs ; il ne faut pas les compter deux fois comme paires.

### NER
- **OpenNER 1.0** est le seul dataset avec des splits complets et plusieurs langues ; sa configuration principale est arabe, `(2)` est anglais, `(1)` est roumain/anglais mixte.
- **ANERCorp** : test arabe externe de haute précision, token-level sans phrases.
- **AdminSet-NER** : français administratif, petit mais pertinent (52 981 tokens).
- **FrenchNER 4 Entities** : gros volume français (1 427 194 tokens) mais sources multiples et licences hétérogènes.
- Les notes de l'ancien rapport (7,30 / 5,00 / 4,65) ne sont pas reprises car WikiANN n'existe plus.

### Classification
- **Multilingual Document Classification** fournit 100 000 documents, 100 langues, 25 champs de labels (type de document, domaine, Bloom…).
- Il n'y a **aucun anglais natif** : `translated` est une traduction automatique.
- **Arabic News Classification** (28 000 documents, 4 classes équilibrées) est le complément thématique arabe.
- Aucun split officiel : les résultats dépendront d'un split construit et documenté par le projet.

### Embeddings
- **MIRACL** = 1 643 700 lignes de triplets (anchor, positive, negative), arabe/anglais/français.
- **WikiMatrix** = 1 025 061 paires parallèles pour l'enrichissement cross-lingual (majoritairement français dans l'échantillon).
- **STS17** = 4 × 250 paires, uniquement pour l'évaluation de similarité.
- Ces corpus servent aux embeddings de phrases/retrieval ; ils ne suffisent pas à eux seuls pour Word2Vec/GloVe/FastText, mais contiennent du texte brut exploitable.

### POS / Parsing
- Les trois treebanks UD couvrent chacun une langue cible (ar, en, fr) avec train/dev/test officiels.
- **Même fichier physique** pour POS et Parsing (SHA-256 identique) : à ne compter qu'une fois.
- French-GSD n'a **ni XPOS ni DEPS** : UPOS seulement, dépendances de base seulement.
- Aucun treebank de constituency : la technique correspondante ne peut pas être expérimentée.

### Speech
- **FLEURS** : ar_eg (8,225 h), fr_fr (13,069 h), en_us (10,311 h), 16 kHz. Attention : `ar_eg` = arabe égyptien, pas MSA, pas darija.
- **LibriSpeech** : 100,591 h train + 5,388 h dev + 5,403 h test, anglais propre, transcriptions 100 %.
- **DVOICE** : darija marocaine, 13,504 h (dont 2,274 h originales et 6 variantes augmentées), 11 346 lignes CSV ; fuite par clip de base entre splits → re-split obligatoire.
- **TTS** : aucun dataset dédié. Les corpus ASR peuvent servir de données audio+texte pour une démonstration, mais **ASR ≠ TTS** et la suffisance n'est pas vérifiée.

### PDF Documents
- **DocLayNet_extra.zip** : 81 473 PDF + 81 471 JSON de cellules texte ; pas de catégories de layout dans l'échantillon ; aucun split.
- **GovDocs1** : 5 000 PDF (2,774 Go), hétérogènes, majoritairement multipages (181/200), 190/200 avec texte extractible.
- **PubLayNet** : dossier vide → rien à auditer.
- Ces données servent l'extraction de texte et l'analyse de structure (cellules), pas l'OCR supervisé ni la détection de tables/figures.

## 3. Datasets écartés et pourquoi

| Dataset | Raison |
|---|---|
| CNN shard `(1)` | Copie exacte vérifiée (SHA-256) |
| Splits DVOICE officiels | Fuite par clip de base entre splits |
| OpenNER config `(1)` | Mélange roumain (train/test) et anglais (dev) ; pas une langue cible |
| Silent Witness | Absent du disque |
| WikiANN | Absent du disque |
| Tatoeba | Absent du disque |
| PubLayNet | Dossier vide |
| Europeana NER | Absent du disque |

## 4. Données nécessitant un nettoyage

| Dataset | Nettoyage |
|---|---|
| CNN/DailyMail | Supprimer le shard dupliqué |
| XSum | Filtrer documents vides, doublons, 18 documents inter-splits |
| MultiUN | Dédupliquer, filtrer lignes sans lettres, HTML/URL, blocs trop longs, normaliser espaces |
| MIRACL | Dédupliquer les triplets (1 643 700 → 1 641 088) |
| DVOICE | Re-split par clip de base ; vérifier les 2 340 WAV non référencés |
| English-EWT | Dédupliquer les phrases partagées entre splits |
| DocLayNet | Utiliser les 81 471 pages appariées ; vérifier la langue |
| GovDocs1 | Traiter les PDF chiffrés (9/200) |

## 5. Données nécessitant une annotation supplémentaire (lacunes)

1. **TTS** : corpus audio-phonèmes/prosodie, ou au minimum une validation d'un modèle TTS pré-entraîné.
2. **Constituency parsing** : treebank syntagmatique (ar/fr/en).
3. **Layout analysis** : annotations de catégories (table, figure, titre, texte) sur les PDF ; PubLayNet ou DocLayNet COCO complet.
4. **OCR** : paires image→texte pour les PDF scannés.
5. **Classification administrative** : exemples étiquetés facture / contrat / formulaire.
6. **Summarization française** : corpus de résumé français.
7. **Anglais natif en classification documentaire**.
8. **Arabe MSA en ASR** : FLEURS ne fournit que `ar_eg`.
