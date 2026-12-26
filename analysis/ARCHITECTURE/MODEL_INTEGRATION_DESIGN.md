# MODEL_INTEGRATION_DESIGN
## PDF NLP Assistant — intégration des modèles, registre et orchestration

**Date :** 12/12/2026 — **Phase :** 06 (conception)
**Principe :** le code métier ne connaît **aucun nom de modèle**. Tout passe par un registre déclaratif + un adaptateur.

---

## 1. Pourquoi un registre (et pas des `if model == "..."`)

Sans registre, remplacer BART par mT5 impose de modifier le module, l'API, l'UI et les tests. Avec un registre, le changement est **une ligne de configuration**. C'est la condition de la comparaison académique exigée : basculer entre 74 techniques sans réécrire l'application.

---

## Diagramme 5 — Orchestrateur de modèles

```mermaid
flowchart TD
    REQ["ModuleRequest<br/>task + language + options"] --> RES["Resolution de modele"]
    RES --> REG{"Registre<br/>models.yaml"}
    REG -->|"candidats filtres"| FIL["Filtres<br/>licence, device, RAM, langue"]
    FIL -->|"aucun candidat"| ERR["MODEL_NOT_AVAILABLE<br/>ou LICENCE_BLOCKED"]
    FIL -->|"1 candidat"| LOAD
    FIL -->|"n candidats"| PRIO["Priorite :<br/>device > langue > licence"]
    PRIO --> LOAD["Lazy loader"]
    LOAD --> CACHE{"Deja en RAM ?"}
    CACHE -->|"oui"| RUN
    CACHE -->|"non"| MEM{"RAM libre<br/>suffisante ?"}
    MEM -->|"non"| UNLOAD["Unload LRU<br/>+ gc"]
    UNLOAD --> MEM
    MEM -->|"oui"| INIT["Chargement poids<br/>device + dtype"]
    INIT --> RUN["Inference<br/>batch + timeout"]
    RUN --> POST["Post-traitement<br/>normalisation schema"]
    POST --> OUT["ModuleResult"]
    RUN -->|"OOM"| RETRY["Reduction batch<br/>puis CPU fallback<br/>puis echec type"]
    RETRY --> RUN
```

---

## 2. Schéma du registre

```yaml
# models.yaml (extrait — conception, pas encore de fichier réel)
schema_version: "1.0"

models:
  - id: bart-large-cnn
    family: bart
    tasks: [summarize]
    languages: [en]
    runtime: transformers
    hf_id: facebook/bart-large-cnn
    params: 406000000
    dtype: fp32
    licence: MIT
    licence_verified: true
    commercial_use: true
    est_ram_fp32_mb: 1624
    max_input_tokens: 1024
    weight_status: not_downloaded
    source: "MODEL_LICENSES_AND_PROVENANCE.md"

  - id: nllb-200-distilled-600M
    family: nllb
    tasks: [translate]
    languages: [ar, fr, en, ary]
    runtime: transformers
    hf_id: facebook/nllb-200-distilled-600M
    params: 600000000
    licence: CC-BY-NC-4.0
    licence_verified: true
    commercial_use: false
    est_ram_fp32_mb: 2400
    lang_codes: {ar: arb_Arab, fr: fra_Latn, en: eng_Latn, ary: ary_Arab}
    weight_status: not_downloaded

  - id: xlm-roberta-base
    family: xlmr
    tasks: [ner, classify, pos]
    languages: [ar, fr, en]
    runtime: transformers
    hf_id: FacebookAI/xlm-roberta-base
    params: 278000000
    params_verified: false
    licence: "Non vérifié"
    licence_verified: false
    commercial_use: unknown
    weight_status: not_downloaded
```

**Champs obligatoires** : `id`, `family`, `tasks`, `languages`, `runtime`, `licence`, `licence_verified`, `commercial_use`, `est_ram_fp32_mb`, `weight_status`.
**Interdit** : un modèle sans `licence_verified` ne peut pas être sélectionné en `LICENSE_MODE=commercial`.

### Gatage par mode de licence

| `LICENSE_MODE` | Modèles autorisés | Cas d'usage |
|---|---|---|
| `academic` (défaut du projet) | tous, y compris CC-BY-NC (NLLB, MMS, XTTS, LayoutLMv3) | TP, mémoire, soutenance |
| `commercial` | `commercial_use == true` uniquement | interdit NLLB/MMS/XTTS/LayoutLMv3 et tout `licence_verified: false` |

Un refus renvoie `LICENCE_BLOCKED` avec la liste des modèles de remplacement disponibles — l'UI ne propose pas un bouton qui échouera silencieusement.

---

## 3. Adaptateurs (le seul endroit qui connaît un modèle)

```text
adapters/
  base.py            # class ModelAdapter: load(), unload(), run(batch), health()
  transformers_adapter.py      # token-classification, seq2seq, embedding
  stanza_adapter.py            # POS, dependency
  spacy_adapter.py             # Matcher, PhraseMatcher, DependencyMatcher
  sklearn_adapter.py           # TF-IDF + SVM/NB/LR/RF/DT
  sentence_transformers_adapter.py
  whisper_adapter.py           # faster-whisper
  tesseract_adapter.py         # OCR (adaptateur d'outil, pas de modèle neuronal)
  docling_adapter.py
  benepar_adapter.py
```

Chaque adaptateur implémente exactement 5 méthodes : `load(config)`, `unload()`, `run(items, params)`, `health()`, `describe()` (retourne `id`, `version`, `licence`, `device`, `dtype`). `describe()` alimente automatiquement le champ `model` de chaque `ModuleResult` — **aucune provenance ne peut être oubliée**.

---

## 4. Intégration par module

| Module | Modèles du registre | Runtime | Device par défaut | Repli si indisponible |
|---|---|---|---|---|
| M02 | `tesseract-ara/fra/eng`, `paddleocr` | pytesseract | CPU | `PAGE_NO_OCR` + warning |
| M03 | `docling-layout`, `table-transformer` | docling, torch | CPU | heuristiques géométriques |
| M05 POS | `stanza-ar/fr/en` | stanza | CPU | `MODEL_NOT_AVAILABLE` |
| M05 NER | `camelbert-msa`, `camembert-base`, `xlm-roberta-base` | transformers | CPU | XLM-R si langue non couverte |
| M05 Dep | `stanza-*` | stanza | CPU | — |
| M05 Const | `benepar-en` | benepar | CPU | `CONSTITUENCY_UNAVAILABLE` |
| M06 | `tfidf-svm`, `xlm-roberta-base`, `camelbert-msa`, `camembert-base` | sklearn / transformers | CPU (SVM) / GPU (XLM-R) | SVM |
| M07 | `minilm-multilingual`, `bge-m3`, `e5-large`, `labse` | sentence-transformers | CPU / GPU | MiniLM |
| M08 | `tfidf-textrank-lsa`, `bart-large-cnn`, `mt5-base`, `mbart-50` | sklearn / transformers | CPU / GPU | extractif |
| M09 | `nllb-600M`, `mbart-50`, `opus-mt-ar-fr` | transformers | GPU sinon CPU | `LICENCE_BLOCKED` / extractif impossible |
| M10.A | `whisper-small`, `xls-r-300m`, `mms-asr` | faster-whisper / transformers | CPU / GPU | `MODEL_NOT_AVAILABLE` |
| M10.B | `xtts-v2`, `speecht5`, `mms-tts` | TTS | CPU / GPU | `TTS_DISABLED` |

---

## 5. Politique de chargement (contrainte : 15,81 Go RAM, 0 GPU)

| Règle | Valeur |
|---|---|
| Modèles lourds simultanés | **1** (verrou global `heavy_model_lock`) |
| Modèles légers simultanés | 4 (TF-IDF, regex, Stanza small) |
| Seuil de RAM libre avant chargement | 3,0 Go (configurable) |
| Politique d'éviction | LRU, déchargement explicite + `gc.collect()` |
| Timeout de chargement | 180 s (poids locaux) |
| Timeout d'inférence | 300 s par job (configurable) |
| Warm-up | désactivé par défaut (coût RAM) ; option `--warm` pour les démos |
| Téléchargement des poids | **jamais automatique** ; commande explicite `models fetch <id>` (phase 07+) |

**Justification du seuil 3 Go** : sur 15,81 Go mesurés, Windows + UI + SQLite + Chroma consomment déjà plusieurs Go ; garder 3 Go libres évite que le swap ne transforme une inférence de 10 s en 3 minutes. C'est une règle de prudence, pas une mesure.

### Estimation d'empreinte (arithmétique, non mesurée)

Poids fp32 = paramètres × 4 ; overhead d'inférence ≈ +30 %. Sur cette base : MiniLM ≈ 0,6 Go, BART-CNN ≈ 2,1 Go, mT5-base ≈ 3,0 Go, bge-m3 ≈ 3,0 Go, NLLB-600M ≈ 3,1 Go, mBART-50 ≈ 3,1 Go. **Un seul de ces modèles à la fois** est réaliste.

---

## 6. Batching, quantisation, précision

| Contexte | Batch | dtype | Remarque |
|---|---|---|---|
| CPU, texte court (< 256 tokens) | 8 | fp32 | sûr |
| CPU, texte long | 1-2 | fp32 | éviter les pics |
| CPU, Whisper | 1 fenêtre 30 s | int8 (CTranslate2) | seule voie réaliste |
| GPU T4, ≤ 600 M | 8-16 | fp16 | OOM ⇒ batch ÷ 2 |
| GPU T4, seq2seq génératif | 4-8 | fp16 | `max_new_tokens` borné |

**Quantisation** : int8 dynamique pour l'inférence CPU des modèles Transformer est **envisagée mais non vérifiée** sur ces architectures. Elle n'est jamais activée par défaut : elle changerait les scores et rendrait les résultats non comparables aux expériences académiques.

---

## 7. Politique de device

```
si LICENSE_MODE == commercial et non commercial_use : refus
si torch.cuda.is_available() : device = cuda  (Non vérifié : aucun GPU local)
sinon : device = cpu
```

- Aucun modèle n'est chargé en fp16 sur CPU par défaut (support partiel, gain incertain).
- `device` est **toujours** écrit dans `ModuleResult.model.device` : un résultat CPU et un résultat GPU ne sont pas comparables en latence et doivent rester distinguables.

---

## 8. Versioning et reproductibilité

| Élément | Règle |
|---|---|
| Version de modèle | `id@version` (révision HF ou hash de poids local) |
| Version de bibliothèque | figée dans `requirements.lock` (phase 07) |
| Version de schéma | `schema_version` dans chaque résultat |
| Clé de cache | `(doc_hash, task, params_hash, model_id@version)` |
| Reproductibilité | graines fixées (`random`, `numpy`, `torch`) ; `temperature=0` par défaut en génération |

Sans `model_id@version` dans le cache, deux résultats de deux versions différentes seraient confondus — c'est le piège classique à éviter.

---

## 9. Matrice de repli (fallback) et transparence

| Situation | Comportement | Ce que voit l'utilisateur |
|---|---|---|
| Poids absents | `MODEL_NOT_AVAILABLE` | « Modèle non installé » + commande d'installation |
| Licence incompatible | `LICENCE_BLOCKED` | Modèle + raison + alternative légale |
| OOM | réduction batch → CPU → échec | « Mémoire insuffisante, résultat partiel » |
| Langue non couverte | repli multilingue ou échec | Badge « langue non validée pour ce modèle » |
| Modèle non vérifié | exécution autorisée en académique | Badge orange « licence non vérifiée » |
| Résultat partiel | `warnings` | Bandeau + détail |

**Règle d'or :** aucun repli silencieux. Chaque repli produit un `fallback_reason` visible dans l'UI et dans l'export.

---

## 10. Fiches modèles (model cards internes)

Chaque entrée du registre génère une fiche consultable (`GET /models/{id}`) :

| Champ | Contenu |
|---|---|
| Identité | id, version, famille, paramètres (vérifié ou non) |
| Tâches / langues | déclarées, avec mention « Non vérifié » si non testées |
| Licence | texte + statut de vérification + usage commercial oui/non/inconnu |
| Ressources | RAM estimée, device, dtype, taille disque |
| Performance | **champ vide tant qu'aucune mesure n'existe** ; jamais de score publié présenté comme local |
| Données d'entraînement | inconnues pour la plupart → « Non vérifié » |
| Limites connues | reprises de `MODEL_LICENSES_AND_PROVENANCE.md` |

C'est ce document qui protège contre l'affirmation d'une performance non mesurée.

---

## 11. Ce que l'intégration ne fait pas

- Elle ne télécharge pas les poids à l'installation (commande explicite).
- Elle ne « devine » pas la langue d'un modèle (correspondances explicites : `ar`→`arb_Arab`, `fr`→`fra_Latn`, `en`→`eng_Latn`, `ary`→`ary_Arab` pour NLLB ; `ar_AR`, `fr_XX`, `en_XX` pour mBART).
- Elle ne mélange pas ASR et TTS : deux adaptateurs, deux entrées de registre, deux endpoints.
- Elle ne présente pas un modèle zéro-shot comme fine-tuné.
