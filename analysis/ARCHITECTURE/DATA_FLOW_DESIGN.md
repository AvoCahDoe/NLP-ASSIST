# DATA_FLOW_DESIGN
## PDF NLP Assistant — flux de données, artefacts et provenance

**Date :** 12/12/2026 — **Phase :** 06 (conception)

---

## 1. Principe : un document, une source de vérité, des dérivés traçables

```
original.pdf  (immuable, jamais réécrit)
     │
     ├── extraction.json      (M02 : pages, blocs, mots, bbox)
     ├── layout.json          (M03 : zones typées, ordre de lecture)
     ├── preprocessed.json    (M04 : raw / normalized / model_input + transformations)
     ├── language.json        (M04 : langue détectée + confiance)
     ├── annotations.json     (M05 : tokens, entités, arcs)
     ├── classification.json  (M06)
     ├── chunks.json + vecteurs (M07)
     ├── summary.json         (M08)
     ├── translation.json     (M09)
     ├── speech.json          (M10)
     └── export.pdf           (M11)
```

Chaque dérivé contient `source_ref` (chemin de l'original) + `source_sha256` + `run_id`. Un artefact orphelin (source supprimée) est détecté et purgé.

---

## Diagramme 6 — Flux de données complet

```mermaid
flowchart TD
    F["original.pdf<br/>immuable"] --> H["SHA-256<br/>doc_id"]
    H --> DB1[("SQLite<br/>documents")]
    F --> EX["M02 extraction"]
    EX --> A1["extraction.json<br/>pages + bbox + tables"]
    A1 --> LY["M03 layout"]
    LY --> A2["layout.json<br/>blocs types + ordre"]
    A1 --> PP["M04 preprocessing"]
    A2 --> PP
    PP --> A3["preprocessed.json<br/>raw + normalized + spans"]
    A3 --> LG["Detection langue"]
    LG --> A4["language.json"]
    A3 --> AN["M05 annotations"]
    A2 --> AN
    AN --> A5["annotations.json<br/>tokens + entites + arcs"]
    A3 --> CL["M06 classification"]
    CL --> A6["classification.json"]
    A3 --> CK["M07 chunking"]
    A2 --> CK
    CK --> A7["chunks.json"]
    A7 --> VE["Embeddings"]
    VE --> VDB[("ChromaDB<br/>vecteurs + metadonnees")]
    A3 --> SM["M08 summarization"]
    A2 --> SM
    SM --> A8["summary.json"]
    A3 --> TR["M09 translation"]
    A2 --> TR
    TR --> A9["translation.json<br/>alignement pages"]
    AU["audio utilisateur"] --> ASR["M10.A ASR"]
    ASR --> A10["speech.json"]
    A3 --> TTS["M10.B TTS"]
    TTS --> A11["audio.wav"]
    A1 --> XP["M11 export"]
    A5 --> XP
    A6 --> XP
    A8 --> XP
    A9 --> XP
    A10 --> XP
    VDB --> SR["Recherche semantique"]
    SR --> XP
    XP --> PDFOUT["export.pdf / .docx / .md"]
    A5 --> DB2[("SQLite<br/>runs + runs_steps")]
    A6 --> DB2
    A8 --> DB2
    A9 --> DB2
```

---

## 2. Structures de données (conception)

### 2.1 `StructuredDocument` (sortie M02/M03)

```json
{
  "schema_version": "1.0",
  "doc_id": "3f2a…",
  "page_count": 12,
  "pages": [
    {
      "page_no": 1,
      "width": 595.3, "height": 841.9,
      "rotation": 0,
      "source": "native | ocr | hybrid",
      "blocks": [
        {"block_id": "p1b1", "type": "title", "bbox": [72, 60, 523, 95],
         "text": "…", "order": 0, "confidence": null}
      ],
      "words": [{"text": "…", "bbox": [72, 100, 105, 112], "conf": 98}],
      "tables": [{"bbox": [..], "rows": [[{"text": "…", "bbox": [..]}]], "n_rows": 3, "n_cols": 4}],
      "images": [{"bbox": [..], "width": 640, "height": 480, "xref": 12}]
    }
  ],
  "metadata": {"title": null, "author": null, "producer": "…", "creation_date": null},
  "warnings": []
}
```

Unités : **points PDF** (1/72 pouce), origine en haut à gauche, après application de `rotation`. Cette convention doit être identique partout, sinon les surlignages se décalent.

### 2.2 Artefact d'annotation (M05)

```json
{
  "page_no": 1,
  "tokens": [{"i": 1, "text": "…", "upos": "NOUN", "feats": "…",
              "lemma": "…", "head": 0, "deprel": "root",
              "char_start": 0, "char_end": 6}],
  "entities": [{"start": 0, "end": 6, "label": "PER", "text": "…", "score": null,
                "token_start": 1, "token_end": 1}],
  "constituency": {"available": false, "reason": "NO_TREEBANK"}
}
```

Double ancrage **caractères + tokens** : indispensable pour survivre à un changement de tokenizer sans réindexer tout le document.

### 2.3 Chunk (M07)

```json
{
  "chunk_id": "3f2a-p3-c02",
  "doc_id": "3f2a…",
  "page_no": 3,
  "char_start": 1204, "char_end": 3011,
  "token_count": 487,
  "text": "…",
  "bbox": [72, 210, 523, 690],
  "section_title": "2. Conditions générales",
  "lang": "fr",
  "embedding_model": "minilm-multilingual",
  "embedding_dim": 384
}
```

---

## 3. Flux de transformation du texte (M04) — le point le plus sensible

```
raw_text            ← M02, jamais modifié
   │  normalisation (NFC, espaces, formes arabes de présentation)
   ▼
normalized_text     ← sert au NLP, conserve la ponctuation et les chiffres
   │  vue spécifique au modèle (diacritiques, casse, emojis)
   ▼
model_input_text    ← uniquement pour l'inférence
```

Chaque flèche produit :
```json
{"name": "strip_arabic_diacritics", "params": {}, "chars_before": 12043,
 "chars_after": 11890, "span_map_available": true}
```

**Règle de traçabilité** : si `span_map_available=false`, alors le surlignage des entités sur le PDF est **désactivé** pour ce run et l'UI affiche « offsets non alignés ». On ne devine pas une position.

---

## 4. Flux de la recherche sémantique

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant UI as Streamlit
    participant API as FastAPI
    participant EMB as MiniLM/bge-m3
    participant DB as ChromaDB
    U->>UI: question "quels sont les délais de paiement ?"
    UI->>API: POST /documents/{id}/search
    API->>EMB: encode(question)
    EMB-->>API: vecteur 384
    API->>DB: query(vecteur, where doc_id, top_k=8)
    DB-->>API: chunks + scores + page_no
    API->>API: fusion dense + BM25 (RRF)
    API->>API: deduplication par page
    API-->>UI: resultats classes + bbox
    UI->>U: passages + page + surlignage
```

---

## 5. Flux de la traduction (conservation de la structure)

```
pages[] → blocs[] → segments (phrases) → traduction → segments traduits
                                        ↓
        reconstruction : meme page, meme ordre de bloc, meme bbox
```

Si un bloc contient 3 phrases et que la traduction fusionne les phrases, le bloc est marqué `MERGE_LOSS` et le texte traduit est rattaché au bloc **sans** prétendre à un alignement phrase à phrase.

---

## 6. Flux de l'export

```
sections demandees
   → modele de rapport (structure logique)
   → HTML + CSS (dir=rtl si ar)
   → WeasyPrint (Pango)
   → PDF
   → controle : re-extraction pypdf, presence des caracteres arabes
   → OK : fichier servi  |  KO : repli ReportLab + bidi
```

---

## 7. Cycle de vie et rétention

| Phase | Durée par défaut | Action |
|---|---|---|
| Upload | immédiat | fichier + ligne SQLite |
| Traitement | session | artefacts écrits, `run_id` |
| Résultat chaud | 24 h | cache actif |
| Purge | 24 h après dernier accès (configurable) | suppression fichiers + vecteurs + lignes |
| Suppression manuelle | immédiate | `DELETE /documents/{id}` cascade complète |

**Cascade de suppression** (ordre imposé pour éviter les orphelins) :
1. vecteurs Chroma (par `where doc_id`) ;
2. artefacts JSON du dossier document ;
3. exports ;
4. lignes `runs`, `results`, `chunks`, `pages` ;
5. ligne `documents` ;
6. fichier `original.pdf` ;
7. entrée `audit_log` (conservée, sans contenu).

---

## 8. Flux entre environnements (CPU local ↔ Colab)

| Données | Sens | Méthode | Remarque |
|---|---|---|---|
| Datasets d'entraînement | local → Colab | archive ou montage Drive | **27,6 Go** : ne pas tout envoyer, sélectionner par tâche |
| Poids fine-tunés | Colab → local | fichier `.safetensors` + `config.json` | vérifier la taille (≤ 2,5 Go pour rester chargeable en CPU) |
| Résultats d'expérience | Colab → local | JSON de métriques | à archiver dans `ANALYSIS/` |
| PDF utilisateurs | **jamais** vers Colab | — | confidentialité |

**Règle de confidentialité** : les PDF téléversés ne sortent **jamais** du poste local. Seuls les datasets publics et les poids de modèles circulent.

---

## 9. Provenance et journal d'audit

Chaque opération écrit dans `audit_log` : `timestamp`, `doc_id`, `action`, `module`, `model_id@version`, `actor` (local), `outcome`, `error_code`, **sans contenu textuel**.

Objectif : pouvoir répondre à « avec quel modèle et quelle version ce résumé a-t-il été produit ? » — question systématique en soutenance.

---

## 10. Volumétrie estimée (arithmétique, non mesurée)

| Élément | Estimation | Base de calcul |
|---|---|---|
| PDF original | 0,1-10 Mo | GovDocs1 médiane 157 575 octets |
| `extraction.json` | 0,5-5 Mo/document | ~2-6 Ko/page × 100 pages |
| `annotations.json` | 1-10 Mo/document | ~100 octets/token × 100 k tokens |
| Chunks + vecteurs | 1,5 Mo / 1 000 chunks (384 dims fp32) | 384 × 4 octets × 1 000 |
| Chunks + vecteurs (bge-m3) | 4 Mo / 1 000 chunks (1 024 dims) | 1 024 × 4 × 1 000 |
| Export PDF | 0,2-3 Mo | — |

Conséquence : sur 106,69 Go libres, un usage mono-utilisateur de plusieurs centaines de documents reste confortable. Les annotations sont le poste le plus lourd → compression gzip obligatoire au-delà de 2 Mo.
