# MODULE_ARCHITECTURE
## PDF NLP Assistant — spécification des 11 modules

**Date :** 12/12/2026 — **Phase :** 06 (conception)
**Format commun :** chaque module est un **adaptateur** derrière l'interface `analyze(request: ModuleRequest) -> ModuleResult`. Le schéma est défini au §0.

---

## 0. Contrat commun

```json
{
  "schema_version": "1.0",
  "run_id": "uuid",
  "doc_id": "uuid",
  "module": "M02_extraction",
  "task": "extract",
  "language": "ar | ar-EG | ary | fr | en | und",
  "model": {"id": "tesseract", "version": "5.x", "licence": "Apache-2.0", "device": "cpu"},
  "params_hash": "sha256:...",
  "input_refs": ["documents/{doc_id}/original.pdf"],
  "output": {},
  "warnings": [{"code": "PAGE_ENCRYPTED", "page": 4}],
  "errors": [],
  "metrics": {"runtime_ms": 0, "pages": 0, "tokens": 0, "peak_ram_mb": 0},
  "created_at": "2026-12-12T00:00:00Z"
}
```

Trois règles non négociables :
1. **`output` ne contient jamais de valeur inventée.** Si une mesure est impossible, le champ vaut `null` et `metric_status = "not_measurable"`.
2. **`warnings` porte la dégradation** : un module partiel ne lève pas d'exception, il renvoie un résultat partiel + avertissement.
3. **`errors` non vide ⇒ `output` vide.** Pas de résultat à moitié fabriqué.

Codes de langue internes : `ar` (MSA), `ar-EG` (arabe égyptien, utilisé pour FLEURS `ar_eg`), `ary` (Darija), `fr`, `en`, `und`.
**Ces codes ne sont jamais confondus** : `ar_eg` de FLEURS = `ar-EG`, pas `ar` et pas `ary`.

---

## Diagramme 3 — Architecture des modules NLP

```mermaid
flowchart TD
    CORE["Noyau commun<br/>contrats, cache, registre, erreurs"]
    CORE --> M01
    CORE --> M02
    CORE --> M03
    CORE --> M04
    CORE --> M05
    CORE --> M06
    CORE --> M07
    CORE --> M08
    CORE --> M09
    CORE --> M11
    CORE --> M10

    M02 --> ST1["StructuredDocument<br/>pages, blocs, bbox"]
    M03 --> ST1
    M04 --> ST2["PreprocessedText<br/>original conserve"]
    ST2 --> M05
    ST2 --> M06
    ST2 --> M07
    ST2 --> M08
    ST2 --> M09
    M05 --> ST3["Annotations<br/>tokens, spans, arcs"]
    M07 --> ST4["Vectors + chunks<br/>ChromaDB"]
    M08 --> ST5["Summary"]
    M09 --> ST6["Translation"]
    ST1 --> M11
    ST3 --> M11
    ST4 --> M11
    ST5 --> M11
    ST6 --> M11
```

---

# MODULE 01 — PDF INGESTION

| Rubrique | Spécification |
|---|---|
| **Responsabilité** | Recevoir, valider, identifier et stocker le PDF original ; refuser proprement ce qui n'est pas un PDF exploitable. |
| **Input** | `multipart/form-data` : fichier + `options{filename, declared_language?, force_ocr?}` |
| **Output** | `{doc_id, sha256, size_bytes, page_count, is_encrypted, metadata, stored_path, validation{...}}` |

**Étapes**
1. Contrôle d'extension (`.pdf`) **et** de signature (`%PDF-` dans les 1 024 premiers octets). Une extension correcte ne suffit pas.
2. Contrôle de taille (défaut 50 Mo) puis de quota global (défaut 2 Go).
3. Calcul du SHA-256 en flux → `doc_id = sha256[:32]`. Deux uploads identiques **réutilisent** le même document (dédoublonnage).
4. Ouverture défensive avec **pypdf** : nombre de pages, `is_encrypted`, métadonnées, `/Metadata`.
5. Détection de caractéristiques actives par recherche de clés dans le brut : `/JavaScript`, `/JS`, `/OpenAction`, `/AA`, `/Launch`, `/EmbeddedFile`, `/RichMedia`, `/XFA`. Présence ⇒ `PDF_ACTIVE_CONTENT` (blocage par défaut, contournable par `options.allow_active=true` en local).
6. Contrôle du ratio de décompression (protection anti-bombe : somme des longueurs de flux / taille du fichier > 200 ⇒ `PDF_DECOMPRESSION_BOMB`).
7. Écriture atomique dans `DATA/documents/{doc_id}/original.pdf` (fichier temporaire + `os.replace`).

**Technologies** : `python-multipart`, `pypdf`, `hashlib`, `pathlib`.
**Modèles** : aucun (traitement déterministe).
**Dépendances** : Aucune (premier module).
**Erreurs** : `UNSUPPORTED_MIME`, `PDF_CORRUPT`, `PDF_TOO_LARGE`, `PDF_TOO_MANY_PAGES`, `PDF_ENCRYPTED` (bloquant pour l'extraction, mais le document est conservé pour information), `PDF_ACTIVE_CONTENT`, `PDF_DECOMPRESSION_BOMB`, `QUOTA_EXCEEDED`, `DISK_FULL`.
**Métriques qualité** : taux d'acceptation, temps de validation (mesuré), nombre de refus par code, taux de dédoublonnage.

**Pourquoi pypdf ici et pas pdfplumber** : la validation ne doit pas coûter 2 secondes ni charger une page entière. pypdf est le bon outil pour l'enveloppe ; pdfplumber est réservé au contenu (M02).

---

# MODULE 02 — PDF EXTRACTION / OCR

| Rubrique | Spécification |
|---|---|
| **Responsabilité** | Produire, pour chaque page, un contenu textuel exploitable avec coordonnées, en choisissant la bonne voie : texte natif, OCR, ou hybride. |
| **Input** | `doc_id`, `options{ocr: auto\|always\|never, lang_hint, dpi=300, max_pages}` |
| **Output** | `StructuredDocument` : `pages[{page_no, width, height, rotation, source, blocks[], words[], tables[], images[], reading_order[]}]` |

**Les trois cas, traités différemment**

| Cas | Détection | Traitement |
|---|---|---|
| **A. Texte natif** | `extract_text()` ≥ 40 caractères **et** ratio de caractères alphabétiques > 55 % sur la page | pdfplumber : mots + `bbox`, tables (`extract_tables`), polices/tailles |
| **B. Scanné** | `extract_text()` < 40 caractères ou page composée d'une image plein cadre | Rendu de la page en image (150-300 dpi) → **OCR Tesseract** `ara+fra+eng` → mots + `conf` |
| **C. Hybride** | Texte natif présent **mais** images couvrant > 30 % de la surface, ou zone image contenant du texte | Extraction native + OCR **uniquement des zones image** (recadrage par bbox) |

**Décision par page, pas par document.** Un PDF de 300 pages peut être natif page 1-50, scanné page 51-60, hybride ailleurs.

**Conservation de l'information (exigence explicite)**
- `text` : texte brut de la page, ordre de lecture logique.
- `page_no` : numéro 1-based, conservé dans **tous** les objets dérivés.
- `bbox` : `[x0, top, x1, bottom]` en points PDF, origine haut-gauche, documentée dans le schéma.
- `tables` : cellules avec coordonnées, `row_span`/`col_span` si détectables ; jamais de tableau « reconstruit » sans mention.
- `titles` : provisoires à ce stade (taille de police + position), affinés par M03.
- `images` : bbox, dimensions, `xref` ; le contenu n'est pas interprété ici.
- `reading_order` : liste d'index de blocs, produite par M03 ; en l'absence de M03, ordre haut→bas puis gauche→droite.

**Arabe et RTL — ce qui est réellement fait**
1. Tesseract avec `-l ara` retourne le texte en **ordre logique** ; le réordonnancement bidi est un problème d'**affichage**, pas d'extraction.
2. Le texte stocké est **toujours logique** (Unicode), jamais visuellement réordonné. Le réordonnancement n'a lieu qu'au rendu (M11).
3. Les formes de présentation arabes (U+FB50–U+FDFF, U+FE70–U+FEFF) sont normalisées vers les formes de base (U+0600–U+06FF).
4. `warnings: ["RTL_ORDER_UNCERTAIN"]` si la page contient plusieurs colonnes arabes (l'ordre logique multi-colonnes n'est pas garanti).
5. **Aucun modèle OCR n'a été entraîné sur nos données** ; nous utilisons les poids publics de Tesseract. Le support des packs `ara`/`fra`/`eng` est **vérifié en existence**, la **qualité n'est pas mesurée**.

**Technologies** : `pdfplumber`, `pypdf`, `pytesseract`, binaire Tesseract 5, `pdf2image` ou `pypdfium2` pour le rendu (licence à vérifier), `Pillow`.
**Modèles** : Tesseract `ara`, `fra`, `eng` (entraînés par des tiers, Apache-2.0) ; PaddleOCR optionnel.
**Dépendances** : M01.
**Erreurs** : `NO_TEXT_LAYER`, `OCR_LANG_MISSING`, `OCR_FAILED`, `RENDER_FAILED`, `PAGE_ENCRYPTED`, `PAGE_TOO_LARGE`.
**Métriques qualité** :
- mesurables : % pages avec texte, caractères/page, temps/page, % mots avec `conf` < 60 ;
- **non mesurables localement** : CER, WER OCR (aucune vérité terrain) → `metric_status="not_measurable"`.

**Limite explicite** : les PDF de DocLayNet_extra et GovDocs1 sont majoritairement en anglais ; **aucun corpus PDF arabe vérifié** n'existe sur disque. La qualité OCR arabe sera donc évaluée sur des documents fournis par l'utilisateur, pas sur un benchmark local.

---

# MODULE 03 — DOCUMENT LAYOUT ANALYSIS

| Rubrique | Spécification |
|---|---|
| **Responsabilité** | Segmenter chaque page en zones typées et produire un ordre de lecture fiable, y compris multi-colonnes. |
| **Input** | `doc_id`, `pages[]` de M02 (+ images de page si nécessaire) |
| **Output** | `blocks[{block_id, page_no, type, bbox, text, order, confidence}]`, `type ∈ {title, paragraph, table, figure, header, footer, list, caption, formula, other}` |

**Deux niveaux, clairement séparés**

| Niveau | Ce qui est disponible | Ce qui ne l'est pas |
|---|---|---|
| **Pré-entraîné (inférence)** | Docling (layout + ordre de lecture), Table Transformer (tables) | — |
| **Supervisé (entraînement)** | **Rien** : DocLayNet_extra local = cellules texte sans catégorie de layout ; PubLayNet vide | mAP layout, IoU par classe : **non calculables** |

**Stratégie en cascade**
1. **Docling** si les poids sont disponibles → blocs typés + ordre.
2. Sinon **heuristiques géométriques** : taille de police (percentile 90 ⇒ titre), position (bande haute répétée sur > 50 % des pages ⇒ header ; bande basse ⇒ footer), largeur (bloc > 80 % ⇒ paragraphe pleine largeur), listes (puces/numéros en début de ligne), tableaux (alignement de colonnes détecté par pdfplumber).
3. **Table Transformer** en complément sur les zones `table` détectées, pour la structure ligne/colonne.

**Détection des en-têtes/pieds** : par **fréquence inter-pages** (un texte identique en haut de ≥ 50 % des pages est un header). C'est robuste et ne nécessite aucun modèle.

**Technologies** : Docling, Table Transformer, heuristiques `pdfplumber`.
**Modèles** : Docling layout (licence des poids **Non vérifiée**), Table Transformer (MIT, 28,8 M).
**Dépendances** : M02. Optionnellement M01 pour la fréquence inter-pages.
**Erreurs** : `LAYOUT_MODEL_UNAVAILABLE` (⇒ repli heuristique + warning), `LAYOUT_LOW_CONFIDENCE`, `NO_BLOCKS`.
**Métriques qualité** : mesurables = taux de pages avec ≥ 1 titre détecté, stabilité de l'ordre (comparaison heuristique vs Docling sur le même document) ; **non mesurables** = mAP/IoU (pas d'annotations).

---

# MODULE 04 — TEXT PREPROCESSING

| Rubrique | Spécification |
|---|---|
| **Responsabilité** | Produire un texte propre et des vues dérivées **sans jamais détruire l'original**. |
| **Input** | `StructuredDocument` + `language` |
| **Output** | `{original_ref, normalized_ref, sentences[], tokens[], transformations[], stats}` |

**Principe cardinal : trois couches de texte coexistent toujours**

| Couche | Contenu | Usage |
|---|---|---|
| `raw` | Sortie exacte de M02 (immuable) | Preuve, audit, comparaison |
| `normalized` | Normalisation réversible documentée | NLP, recherche |
| `model_input` | Vue spécifique au modèle (ex. sans diacritiques pour un classifieur) | Inférence uniquement |

Chaque transformation est enregistrée : `{name, params, chars_before, chars_after, span_map_available}`. Si `span_map_available=false`, les offsets vers l'original sont perdus → **le module le signale**, car cela casse le surlignage.

**Pipeline par langue**

| Étape | ar | fr | en | Remarque |
|---|---|---|---|---|
| Normalisation Unicode | NFC + variantes alef/hamza, tatweel, diacritiques **optionnels** | NFC + espaces insécables | NFC | Les diacritiques ne sont **pas** supprimés par défaut |
| Case folding | sans objet | oui (vue dérivée) | oui (vue dérivée) | Jamais sur `normalized` |
| Ponctuation | conservée par défaut | conservée par défaut | conservée par défaut | La suppression est une **option** |
| Abréviations | `ص.ب`, `د.` | `M.`, `Dr`, `art.` | `Mr.`, `Dr.`, `No.` | Dictionnaires par langue |
| Nombres | chiffres arabes‑indiens ↔ ASCII (vue parallèle) | `1 234,56` | `1,234.56` | La conversion n'écrase pas l'original |
| Emojis | retirés de `model_input` uniquement | idem | idem | Jamais de la couche `raw` |
| Stopwords | liste arabe fournie | liste française | liste anglaise | **Option désactivée par défaut** |
| Stemming | light stemming (préfixes/suffixes) | Snowball FR | Porter / Snowball / Lancaster | Les 3 stemmers anglais du cours restent disponibles |
| Lemmatisation | Stanza | Stanza | Stanza + WordNet | WordNet = ressource externe |
| Regex | dates, montants, numéros | idem | idem | Patrons versionnés |

**Avertissement de conception :** la suppression systématique des accents, des chiffres, de la ponctuation ou des caractères arabes **dégrade** la NER, la traduction et la recherche. Elle est donc **opt-in**, jamais par défaut, et toujours appliquée à `model_input` seulement.

**Technologies** : `unicodedata`, `re`, NLTK (stemmers, WordNet), `spaCy` (tokenisation fr/en), règles arabes maison.
**Modèles** : aucun (algorithmique).
**Dépendances** : M02.
**Erreurs** : `TEXT_TOO_SHORT`, `ENCODING_ERROR`, `RESOURCE_MISSING` (WordNet absent).
**Métriques qualité** : % de U+FFFD, delta de tokens avant/après, % de transformations sans `span_map`, taux de phrases vides.

---

# MODULE 05 — LINGUISTIC ANALYSIS (POS · NER · Parsing)

| Rubrique | Spécification |
|---|---|
| **Responsabilité** | Annoter le texte : catégories grammaticales, entités nommées, dépendances, constituants, morphologie, et matching par patrons. |
| **Input** | texte normalisé + `language` + `tasks[]` |
| **Output** | `tokens[]`, `entities[]`, `dependency[]`, `constituency{}`, `matches[]` |

**Sous-modules et outils par langue**

| Sous-tâche | ar | fr | en | Sortie |
|---|---|---|---|---|
| **POS (UPOS/XPOS/FEATS)** | Stanza (`ar`), UD Arabic-PADT | Stanza (`fr`), UD French-GSD | Stanza (`en`), UD English-EWT | 1 ligne/token |
| **NER** | CAMeLBERT-MSA fine-tuné (données OpenNER/ANERCorp) ; repli XLM-R | CamemBERT (AdminSet/FrenchNER) ; repli XLM-R | XLM-R (OpenNER anglais, 229 676 tokens) | spans BIO |
| **Dependency** | Stanza | Stanza | Stanza | `(id, head, deprel)` |
| **Constituency** | **non disponible** | **non disponible** | Benepar (démo, licence Non vérifiée) | arbre ou `not_available` |
| **Morphologie** | FEATS UD + analyse de surface | FEATS UD | FEATS UD | traits |
| **Rule-based / Regex** | patrons dates/hijri/montants | dates/montants | dates/montants | spans |
| **spaCy Matcher / PhraseMatcher** | **limité** : spaCy `ar` n'a pas de pipeline NER complet | oui (`fr_core_news_sm`) | oui (`en_core_web_sm`) | spans |
| **DependencyMatcher** | via conversion des arcs Stanza en `Doc` spaCy — **Non vérifié** | oui | oui | spans syntaxiques |

**Point d'architecture délicat — DependencyMatcher :** il exige un objet `spaCy.Doc` avec un parse de dépendances. Stanza produit des arcs, pas un `Doc`. Deux options :
- (a) utiliser spaCy pour fr/en (parse natif) et Stanza uniquement pour l'arabe ;
- (b) construire un `Doc` à partir des arcs Stanza (`Doc` + `Token`/`Span` manuels) — faisable mais **non vérifié** et fragile.

**Décision :** option (a) par défaut (spaCy là où il fonctionne, Stanza pour l'arabe), l'option (b) documentée comme expérience. Cela évite de prétendre que DependencyMatcher fonctionne en arabe.

**Format de sortie normalisé**

```json
{
  "tokens": [{"i": 1, "text": "…", "upos": "NOUN", "xpos": "…", "feats": "…", "lemma": "…", "head": 3, "deprel": "nsubj", "page": 1, "char_start": 0, "char_end": 5}],
  "entities": [{"start": 0, "end": 5, "label": "PER", "text": "…", "page": 1, "score": null}],
  "constituency": {"available": false, "reason": "NO_TREEBANK"}
}
```

**Alignement sous-token → token** : les modèles pré-entraînés découpent en sous-mots. Règle unique appliquée partout : **le label est porté par le premier sous-token** ; les sous-tokens suivants reçoivent `-100` (ignorés à la perte) et sont fusionnés au décodage. Cette règle est documentée car son alternative (moyenne des logits) change les scores.

**Technologies** : Stanza, spaCy, `transformers` (token-classification), Benepar (option).
**Modèles** : voir `MODEL_INTEGRATION_DESIGN.md` §4.
**Dépendances** : M04 (texte normalisé) ; M02 pour les offsets de page.
**Erreurs** : `MODEL_NOT_AVAILABLE`, `LANG_UNSUPPORTED`, `TEXT_TOO_LONG` (⇒ chunking), `CONSTITUENCY_UNAVAILABLE`, `SPACY_PIPELINE_MISSING`.
**Métriques qualité** : POS = accuracy + F1 par tag sur le split test UD ; NER = F1 par type (strict) ; dependency = UAS/LAS ; constituency = **non mesurable localement**.

**Rappel de rigueur :** le POS et le dependency parsing partagent **les mêmes fichiers physiques** (SHA-256 identiques entre `POS Tagging/` et `parsing/`). Ils ne doivent **jamais** être comptés deux fois dans un total de tokens. Le système stocke une seule fois le corpus et deux vues d'annotation.

---

# MODULE 06 — CLASSIFICATION

| Rubrique | Spécification |
|---|---|
| **Responsabilité** | Attribuer au document un ou plusieurs labels, avec score et top-k. |
| **Input** | texte (+ option : titre, première page) |
| **Output** | `{labels:[{label, score}], top_k, model, calibration}` |

**Trois problèmes distincts — ne jamais les confondre**

| Type | Question | Données disponibles | Statut |
|---|---|---|---|
| **Document Type** | Est-ce une facture, un contrat, un formulaire, un rapport ? | Multilingual `doc_type_v2` (100 langues × 1 000) — **aucun exemple facture/contrat vérifié** | Partiel |
| **Document Domain** | Domaine métier (finance, juridique, médical…) | Multilingual (champs secondaires) + DocLayNet `document category` (6 catégories, non alignées) | Partiel |
| **Topic** | Sujet du texte | Arabic News (4 classes équilibrées, 28 000) | Solide |

**Pipeline à deux niveaux**
1. **Baseline CPU** : TF-IDF (mots + char n-grams) + SVM linéaire / Logistic Regression / Naive Bayes / Random Forest / Decision Tree. Entraînement en secondes, interprétable (poids des features).
2. **Modèle de production** : XLM-R-base fine-tuné (GPU/Colab) ; repli par langue CAMeLBERT (ar) / CamemBERT (fr).

**Sélection du modèle à l'exécution** : `device=cuda` → XLM-R ; sinon → SVM linéaire chargé depuis le registre. Aucun basculement silencieux : la réponse contient `model.id` et `fallback_reason`.

**Calibration** : le score brut d'un softmax n'est pas une probabilité fiable. Le système expose `calibration: "none"` par défaut et prévoit une calibration de Platt/température **en phase d'évaluation**, pas avant.

**Technologies** : scikit-learn (baselines), `transformers` (XLM-R/CAMeLBERT/CamemBERT).
**Modèles** : voir registre.
**Dépendances** : M04.
**Erreurs** : `NO_LABELS_FOR_LANGUAGE`, `MODEL_NOT_AVAILABLE`, `TEXT_TOO_SHORT`, `LOW_CONFIDENCE` (warning, pas erreur).
**Métriques qualité** : macro-F1, F1 par classe, matrice de confusion, ECE (après calibration). **Aucune mesure locale pour l'instant.**

**Limite** : pas de split officiel dans les deux datasets de classification → le protocole de split doit être **figé et documenté** (stratifié, 70/15/15, graine fixe) avant toute expérience, sinon les scores ne sont pas comparables.

---

# MODULE 07 — EMBEDDINGS & SEMANTIC SEARCH

| Rubrique | Spécification |
|---|---|
| **Responsabilité** | Découper le document en passages, calculer des vecteurs, les stocker, et répondre à une requête par similarité avec les numéros de page. |
| **Input** | `doc_id`, `options{model, chunk_size, overlap, top_k}` / requête texte |
| **Output** | `{chunks[], vectors_meta, results:[{chunk_id, page_no, score, text, bbox}]}` |

**Pipeline d'indexation (7 étapes exigées)**
1. Texte extrait (M02) — jamais l'image.
2. Découpage en passages : **512 tokens** (MiniLM, max 512) ou **1 024-8 192** (bge-m3), chevauchement **15 %**, frontières de phrase respectées quand possible.
3. Chaque chunk porte : `chunk_id`, `doc_id`, `page_no`, `char_start`, `char_end`, `bbox` (si disponible), `section_title` (si M03), `lang`.
4. Embedding (modèle du registre, batch de 8-32 sur CPU).
5. Stockage : ChromaDB, collection par `doc_id` (ou collection globale + filtre `doc_id`).
6. Requête : embed la question → top-k (défaut 8) avec `where={"doc_id": ...}`.
7. Résultats : score, page, texte, bbox → l'UI surligne la zone dans le PDF.

**Hybride** : la recherche combine **dense** (embeddings) + **sparse BM25** (sur les mêmes chunks) avec fusion par rangs (RRF, k=60). Cela corrige la faiblesse des embeddings sur les identifiants, numéros et noms propres — fréquents dans les PDF administratifs. Le BM25 est calculé localement (`rank_bm25` ou implémentation maison), sans dépendance lourde.

**Choix du modèle**

| Contexte | Modèle | Dimension | Justification |
|---|---|---|---|
| CPU (défaut) | MiniLM multilingue | 384 | 118 M, ~1 Go, rapide |
| GPU / Colab | bge-m3 | 1 024 | meilleure qualité attendue, 8 192 tokens |
| Comparaison académique | e5-large, LaBSE | 1 024 / 768 | diversité |

**Bascule de modèle** : changer de modèle **invalide l'index** (dimensions et espace différents). Le système stocke `embedding_model` dans les métadonnées de collection et **refuse** une requête avec un modèle différent sans réindexation explicite. C'est un garde-fou anti-corruption silencieuse.

**Technologies** : `sentence-transformers`, ChromaDB, `rank_bm25`, NumPy.
**Dépendances** : M02, M04.
**Erreurs** : `EMBEDDING_MODEL_MISMATCH`, `INDEX_NOT_FOUND`, `CHUNK_TOO_LONG`, `VECTOR_DIM_MISMATCH`, `OOM`.
**Métriques qualité** : Recall@k, nDCG@10, MRR sur MIRACL ; Spearman sur STS17 (1 000 paires). **Non mesurés.**

**Limites mesurées à respecter** : MIRACL local = 1 643 700 lignes mais **1 641 088 triplets uniques** et **7 492 anchors** seulement ; ce ne sont pas des documents indépendants. STS17 = 1 000 paires, petit benchmark. Aucun split officiel MIRACL → split maison obligatoire.

---

# MODULE 08 — SUMMARIZATION

| Rubrique | Spécification |
|---|---|
| **Responsabilité** | Produire un résumé extractif ou abstractif, avec références de pages, y compris sur documents longs. |
| **Input** | `doc_id`, `options{method: extractive\|abstractive\|both, ratio, max_words, lang}` |
| **Output** | `{summary, method, segments:[{text, page_no, source_chunk}], compression_ratio, model}` |

**Deux pipelines distincts**

| Pipeline | Modèles | Avantages | Limites |
|---|---|---|---|
| **A. Extractif** | TF-IDF, TextRank, LSA, LexRank | Aucun entraînement, aucune hallucination, pages citables | Phrase mal formée, pas de reformulation |
| **B. Abstractif** | BART-CNN (en), mT5-base (ar), mBART-50 (multi) | Fluide, condensé | Hallucination possible, pages non citables directement |

**Documents longs — stratégie hiérarchique obligatoire**
1. Découpage par **section** (issue de M03) ou par paquets de ~800 tokens avec 10 % de chevauchement.
2. Résumé de chaque paquet (abstractif) ou sélection de phrases (extractif).
3. Fusion : deuxième passe de résumé sur les résumés partiels ; si la fusion dépasse encore la fenêtre, répétition jusqu'à convergence (profondeur max 3, puis troncature signalée).
4. **Références de pages** : conservées dans `segments[].page_no` ; pour l'abstractif, la page est celle du chunk source majoritaire — **approximative**, et signalée comme telle.

**Langue** : `en` → BART-CNN ; `ar` → mT5-base ; `fr` → **pas de modèle supervisé** → extractif par défaut, abstractif zéro-shot signalé `ZERO_SHOT_UNVALIDATED`.

**Technologies** : scikit-learn (TF-IDF), `sumy` ou implémentation maison (TextRank/LSA), `transformers`.
**Dépendances** : M02, M03 (optionnel), M04.
**Erreurs** : `TEXT_TOO_SHORT`, `MODEL_NOT_AVAILABLE`, `LANG_UNSUPPORTED`, `SUMMARY_TOO_LONG`.
**Métriques qualité** : ROUGE-1/2/L, BERTScore sur XSum / CNN-DM / XL-Sum test. **Non mesurés** ; aucun ROUGE ne doit être affiché sans exécution réelle.

**Limite forte** : les corpus sont des **actualités** (XSum médiane 295 mots, résumés 21 mots). Un PDF administratif de 100 pages est hors distribution. Le système doit afficher cet avertissement dans l'UI.

---

# MODULE 09 — MACHINE TRANSLATION

| Rubrique | Spécification |
|---|---|
| **Responsabilité** | Traduire le document entre ar/fr/en en conservant la structure des pages. |
| **Input** | `doc_id`, `options{source, target, preserve_layout=true}` |
| **Output** | `{pages:[{page_no, blocks:[{source_text, translated_text}]}], full_text, model, warnings}` |

**Les 6 directions et leur support réel**

| Direction | Données d'entraînement locales | Support production |
|---|---|---|
| ar → fr | MultiUN ar-fr (992 957 paires, 1 shard sur 10) | oui |
| fr → ar | idem (inversé) | oui |
| ar → en | MultiUN ar-en (1 084 348 paires, 1 shard sur 9) | oui |
| en → ar | idem (inversé) | oui |
| fr → en | **aucune** paire locale (FLORES = évaluation seulement) | modèle multilingue zéro-shot uniquement, **non validé** |
| en → fr | **aucune** paire locale | idem |

**Pipeline**
1. **Détection de langue** (M04) → confirmation ou override utilisateur.
2. **Segmentation** : par bloc (M03), puis par phrase, jamais « tout le document en une séquence ». Limite stricte par segment : 400 tokens (mBART) / 512 (NLLB) ; au-delà, découpe sur ponctuation.
3. **Traduction** segment par segment, batch 8.
4. **Reconstruction** : les segments traduits remplacent les segments source **dans le même ordre de blocs et la même page** ; les tableaux sont traduits cellule par cellule.
5. **Contrôle de longueur** : si la sortie est < 40 % ou > 250 % de l'entrée, marquer `TRANSLATION_LENGTH_ANOMALY` (signe fréquent de répétition ou de troncature).

**Gestion de la licence (point critique)** : NLLB-600M est **CC-BY-NC-4.0** (vérifié) ; mBART-50 et opus-mt sont **Non vérifiés**. Le module applique `LICENSE_MODE` :
- `academic` → NLLB-600M autorisé (usage non commercial) ;
- `commercial` → NLLB interdit, seuls les modèles vérifiés permissifs sont utilisables ; si aucun ne l'est, le module renvoie `LICENCE_BLOCKED`.

**Technologies** : `transformers` (M2M100/NLLB/mBART), `sentencepiece`.
**Dépendances** : M02, M03, M04.
**Erreurs** : `LANG_UNSUPPORTED`, `LICENCE_BLOCKED`, `SEGMENT_TOO_LONG`, `MODEL_NOT_AVAILABLE`, `TRANSLATION_LENGTH_ANOMALY` (warning).
**Métriques qualité** : BLEU, chrF, COMET sur FLORES devtest (1 012 phrases, 204 colonnes). **Non mesurés.** Le seul score publié disponible est opus-mt ar-fr BLEU 43,5 / chrF 0,602 (Tatoeba.ar.fr) — **ce n'est pas notre corpus, ni une mesure locale**.

---

# MODULE 10 — SPEECH PROCESSING

## Diagramme 4 — Pipeline Speech

```mermaid
flowchart LR
    subgraph ASR["M10.A — ASR"]
        MIC["Micro navigateur<br/>MediaRecorder"] --> UP["POST /speech/asr"]
        UP --> DEC["Decodage<br/>ffmpeg / soundfile"]
        DEC --> VAD["VAD + decoupage 30 s"]
        VAD --> WH["Whisper-small<br/>faster-whisper int8"]
        WH --> TXT["Transcription<br/>+ timestamps"]
        TXT --> LANG2["Detection langue"]
        LANG2 --> NLP["M04 / M05 / M06 …"]
    end
    subgraph TTS["M10.B — TTS (demo, desactive par defaut)"]
        SEL["Texte selectionne"] --> CHK{"ENABLE_TTS<br/>et LICENSE_MODE"}
        CHK -->|"bloque"| MSG["LICENCE_BLOCKED"]
        CHK -->|"academique"| XT["XTTS-v2<br/>CPML non commercial"]
        CHK -->|"en permissif"| ST["SpeechT5<br/>MIT, anglais"]
        XT --> WAV["Audio WAV"]
        ST --> WAV
        WAV --> PLAY["Player HTML5"]
    end
```

## M10.A — ASR

| Rubrique | Spécification |
|---|---|
| **Responsabilité** | Transcrire un audio en texte, avec segments horodatés. |
| **Input** | fichier audio (wav/webm/mp3) ≤ 25 Mo, ≤ 30 min, `lang_hint?` |
| **Output** | `{segments:[{start, end, text, avg_logprob}], text, language, model}` |

**Pipeline** : décodage → rééchantillonnage 16 kHz mono → VAD (couper les silences) → fenêtres de 30 s → Whisper-small → fusion des segments.

**Modèles** : Whisper-small (244 M, 99 langues, runtime `faster-whisper` int8) ; XLS-R-300m fine-tuné (expérience académique, Apache-2.0) ; MMS (CC-BY-NC, darija **Non vérifié**).

**Langues** : `ar-EG` (FLEURS `ar_eg`) ≠ `ar` (MSA) ≠ `ary` (Darija). **Aucun test MSA local** ; la darija n'est couverte que par DVOICE et le support Whisper/MMS est **Non vérifié**.

**Point de performance honnête** : Whisper-small en int8 sur 8 cœurs CPU est **lent** (RTF > 1 attendu, non mesuré). Pour une expérience interactive, deux options sont documentées : (a) accepter l'attente avec barre de progression, (b) utiliser un modèle plus petit **en développement uniquement** — sans jamais le présenter comme le modèle de production.

**Erreurs** : `AUDIO_TOO_LONG`, `AUDIO_DECODE_FAILED`, `FFMPEG_MISSING`, `MODEL_NOT_AVAILABLE`, `LANG_UNSUPPORTED`.
**Métriques** : WER/CER sur FLEURS (ar-EG, fr-FR, en-US), LibriSpeech (en), DVOICE (ary). **DVOICE doit être re-splitté par clip de base avant toute mesure** (fuite mesurée : 1 382 / 1 376 / 974 chevauchements).

## M10.B — TTS

| Rubrique | Spécification |
|---|---|
| **Responsabilité** | Synthétiser un texte en audio (démonstration). |
| **Input** | texte ≤ 500 caractères, `lang`, `voice?` |
| **Output** | fichier WAV + `{duration, sample_rate, model, licence}` |

**Décision : désactivé par défaut.** Aucun dataset TTS n'existe ; le module ne fait **que de l'inférence zéro-shot** sur des poids publics. Il ne s'agit **pas** d'un entraînement et l'UI l'indique.

**Modèles** : XTTS-v2 (CPML, 17 langues dont ar/fr/en) en mode académique ; SpeechT5 (MIT, anglais uniquement) comme option permissive ; MMS-TTS (CC-BY-NC) en alternative.

**Erreurs** : `LICENCE_BLOCKED`, `TTS_DISABLED`, `TEXT_TOO_LONG`, `LANG_UNSUPPORTED`, `MODEL_NOT_AVAILABLE`.
**Métriques** : MOS humain uniquement (non automatisable, non mesuré) ; aucune métrique automatique crédible sans référence.

---

# MODULE 11 — PDF EXPORT

| Rubrique | Spécification |
|---|---|
| **Responsabilité** | Générer un document de synthèse (PDF/DOCX/MD/JSON) contenant les résultats sélectionnés, correct en RTL. |
| **Input** | `doc_id`, `options{format: pdf\|docx\|md\|json, sections:[...], include_bbox}` |
| **Output** | fichier + `{path, size, pages, format, renderer}` |

**Contenu générable** : texte extrait, résumé, traduction, entités (avec surlignage), classification, annotations linguistiques (tableaux), résultats de recherche, transcription ASR.

**Chaîne de rendu**
1. **Modèle de rapport** (structure logique) : couverture → métadonnées du document → sections demandées → annexes (JSON brut).
2. **Rendu HTML** avec `lang` et `dir` par section (`dir="rtl"` pour l'arabe).
3. **HTML → PDF** via WeasyPrint (Pango/HarfBuzz gère shaping + bidi).
4. Repli : ReportLab + `arabic-reshaper` + `python-bidi`.
5. **Contrôle automatique** : après génération, ré-extraction du texte du PDF produit (pypdf) → vérifier que le texte arabe est présent et non remplacé par des carrés (U+25A1) ; sinon `EXPORT_RTL_CHECK_FAILED`.

**Technologies** : WeasyPrint, Jinja2, ReportLab (repli), `python-docx` (option DOCX).
**Dépendances** : tous les modules produisant du contenu ; M01 pour les métadonnées.
**Erreurs** : `EXPORT_RENDER_FAILED`, `GTK_MISSING` (⇒ repli ReportLab), `FONT_MISSING`, `EXPORT_RTL_CHECK_FAILED`.
**Métriques qualité** : succès de rendu, % de caractères arabes présents après ré-extraction, cohérence du nombre de pages avec l'original.

---

## Récapitulatif des modules

| Module | Modèles | CPU | Licence bloquante ? | Données locales suffisantes ? |
|---|---|---|---|---|
| M01 Ingestion | aucun | oui | non | n/a |
| M02 Extraction/OCR | Tesseract, PaddleOCR | oui | non | PDF oui, **OCR annoté non** |
| M03 Layout | Docling, Table Transformer | oui (lent) | poids Docling **Non vérifié** | **non** pour l'entraînement |
| M04 Preprocessing | aucun | oui | non | oui |
| M05 Linguistique | Stanza, XLM-R, CAMeLBERT, CamemBERT, Benepar | oui (XLM-R lent) | Benepar **Non vérifié** | oui (constituency **non**) |
| M06 Classification | SVM, XLM-R, CAMeLBERT, CamemBERT | oui (SVM) | XLM-R **Non vérifié** | oui (partiel) |
| M07 Embeddings | MiniLM, bge-m3, e5, LaBSE | oui (MiniLM) | non | oui |
| M08 Summarization | TF-IDF/TextRank/LSA, BART, mT5 | partiel | non | oui (en/ar), **fr non** |
| M09 Translation | mBART, NLLB, opus-mt | lent | **NLLB = NC** | partiel (2 shards) |
| M10 Speech | Whisper, XLS-R, MMS, XTTS, SpeechT5 | lent | **MMS/XTTS = NC** | ASR oui, **TTS non** |
| M11 Export | WeasyPrint, ReportLab | oui | non | n/a |
