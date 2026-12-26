# API_DESIGN
## PDF NLP Assistant — contrats d'API REST

**Date :** 12/12/2026 — **Phase :** 06 (conception, aucun endpoint implémenté)
**Base URL :** `http://127.0.0.1:8000/api/v1` (local uniquement par défaut)
**Format :** JSON UTF-8 (`application/json`) ; upload `multipart/form-data`
**Auth :** aucune en local (mono-utilisateur) ; jeton `X-API-Key` optionnel si `API_AUTH=on`
**Versionnage :** préfixe `/api/v1` + `schema_version` dans chaque objet

---

## 1. Conventions transverses

### 1.1 Enveloppe d'erreur unique

```json
{
  "error": {
    "code": "PDF_ENCRYPTED",
    "message": "Le document est protege par mot de passe.",
    "detail": {"page": null, "recoverable": false},
    "request_id": "req_01H…",
    "retryable": false,
    "doc_url": "https://…/errors/PDF_ENCRYPTED"
  }
}
```

### 1.2 Codes HTTP

| Code | Usage |
|---|---|
| 200 | succès synchrone |
| 201 | ressource créée (upload) |
| 202 | job accepté (asynchrone) — renvoie `job_id` |
| 204 | suppression réussie |
| 400 | requête invalide (validation Pydantic) |
| 404 | document / job / artefact inconnu |
| 409 | état incompatible (ex. job déjà en cours, modèle non indexé) |
| 413 | fichier trop volumineux |
| 415 | type non supporté |
| 422 | PDF lisible mais inexploitable (chiffré, corrompu) |
| 423 | module désactivé (TTS, licence) |
| 429 | quota / concurrence dépassée |
| 500 | erreur interne |
| 503 | modèle indisponible / mémoire insuffisante |

### 1.3 Catalogue des codes d'erreur métier

| Code | HTTP | Signification | Récupérable |
|---|---|---:|---|
| `UNSUPPORTED_MIME` | 415 | Ce n'est pas un PDF | non |
| `PDF_CORRUPT` | 422 | Structure PDF illisible | non |
| `PDF_ENCRYPTED` | 422 | Mot de passe requis | non (sauf mot de passe fourni) |
| `PDF_TOO_LARGE` | 413 | > 50 Mo | non |
| `PDF_TOO_MANY_PAGES` | 413 | > 500 pages | non |
| `PDF_ACTIVE_CONTENT` | 422 | JavaScript / Launch / EmbeddedFile | oui (`allow_active`) |
| `PDF_DECOMPRESSION_BOMB` | 422 | Ratio suspect | non |
| `QUOTA_EXCEEDED` | 429 | Quota disque | oui (purge) |
| `NO_TEXT_LAYER` | 422 | Page sans texte | oui (OCR forcé) |
| `OCR_LANG_MISSING` | 503 | Pack Tesseract absent | non (installation) |
| `OCR_FAILED` | 500 | Échec OCR | oui |
| `LANG_UNDETERMINED` | 422 | Langue non détectée | oui (forcer `lang`) |
| `LANG_UNSUPPORTED` | 422 | Langue hors périmètre | non |
| `MODEL_NOT_AVAILABLE` | 503 | Poids absents | oui (installation) |
| `LICENCE_BLOCKED` | 423 | Modèle non commercial en mode commercial | non |
| `TTS_DISABLED` | 423 | TTS désactivé | oui (config) |
| `CONSTITUENCY_UNAVAILABLE` | 503 | Pas de treebank / modèle | non |
| `MODEL_OOM` | 503 | Mémoire insuffisante | oui (batch réduit) |
| `TEXT_TOO_LONG` | 422 | Dépasse la fenêtre | oui (chunking) |
| `JOB_BUSY` | 409 | Un job lourd tourne déjà | oui (attente) |
| `JOB_CANCELLED` | 409 | Annulé | oui |
| `TIMEOUT` | 504 | Dépassement | oui |
| `EXPORT_RENDER_FAILED` | 500 | Échec rendu | oui (repli) |
| `GTK_MISSING` | 503 | WeasyPrint indisponible | oui (repli ReportLab) |

### 1.4 Pagination

`?limit=50&offset=0` ; réponse : `{"items": [...], "total": 123, "limit": 50, "offset": 0}`.

### 1.5 Asynchronisme

Toute opération de plus de ~2 s renvoie **202** :

```json
{"job_id": "job_01H…", "status": "queued",
 "poll_url": "/api/v1/jobs/job_01H…",
 "events_url": "/api/v1/jobs/job_01H…/events"}
```

Objet job :
```json
{"job_id": "job_01H…", "doc_id": "3f2a…", "task": "summarize",
 "status": "queued|running|succeeded|failed|cancelled",
 "progress": 0.42, "current_step": "M08 summarization",
 "steps": [{"name": "M02 extraction", "status": "succeeded", "runtime_ms": 1840}],
 "result_ref": "results/res_01H….json",
 "error": null, "created_at": "…", "started_at": "…", "finished_at": null}
```

**Annulation** : `DELETE /jobs/{job_id}` positionne un drapeau coopératif ; le job s'arrête entre deux pages ou deux segments, jamais au milieu d'une écriture.

### 1.6 Idempotence

En-tête `Idempotency-Key` sur les POST. Rejouer la même clé renvoie la **même** réponse sans recalcul. À défaut, la clé de cache interne `(doc_hash, task, params_hash, model@version)` évite de recalculer.

---

## 2. Documents

### `POST /documents` — upload

| | |
|---|---|
| **Input** | multipart : `file` (obligatoire), `options` (JSON string, optionnel : `{force_ocr, allow_active, declared_language}`) |
| **Validation** | extension + magic bytes `%PDF-`, taille ≤ 50 Mo, pages ≤ 500, quota, scan de contenu actif |
| **Output 201** | voir ci-dessous |
| **Erreurs** | `UNSUPPORTED_MIME`, `PDF_TOO_LARGE`, `PDF_TOO_MANY_PAGES`, `PDF_ACTIVE_CONTENT`, `PDF_CORRUPT`, `QUOTA_EXCEEDED` |

```json
{"doc_id": "3f2a9c…", "sha256": "…", "size_bytes": 842133,
 "page_count": 12, "is_encrypted": false, "duplicate": false,
 "metadata": {"title": null, "author": null},
 "validation": {"active_content": false, "decompression_ratio": 3.1},
 "created_at": "2026-12-12T10:00:00Z"}
```

### `GET /documents` — liste

`?limit&offset&q&lang&created_after` → liste paginée (`doc_id`, `filename`, `pages`, `created_at`, `tasks_done[]`).

### `GET /documents/{doc_id}` — détail

Retourne métadonnées + état des traitements + artefacts disponibles (`available: ["extraction","layout","summary"]`).

### `GET /documents/{doc_id}/file` — original

`Content-Type: application/pdf`, `Content-Disposition: inline`. Sert au viewer natif du navigateur.

### `DELETE /documents/{doc_id}` — suppression

204. Cascade complète (vecteurs → artefacts → exports → lignes → fichier). `404` si inconnu.

### `GET /documents/{doc_id}/pages/{page_no}` — page structurée

`?include=words,blocks,tables,images` → `StructuredDocument.pages[n]`. `416` si page hors bornes.

---

## 3. Traitements (asynchrones)

### `POST /documents/{doc_id}/extract`

| | |
|---|---|
| **Input** | `{ocr: "auto"|"always"|"never", lang_hint: "ar"|"fr"|"en", dpi: 300, max_pages: null, pages: [1,2,3]}` |
| **Validation** | `dpi ∈ [100, 400]`, `max_pages ≤ 500`, pages existantes |
| **Output 202** | `job_id` ; résultat `extraction.json` |
| **Erreurs** | `PDF_ENCRYPTED`, `NO_TEXT_LAYER`, `OCR_LANG_MISSING`, `OCR_FAILED`, `TIMEOUT` |

### `POST /documents/{doc_id}/ocr`

Identique mais **force** l'OCR (utile pour comparer OCR vs natif). `options{dpi, psm, lang}`. Erreurs : `OCR_LANG_MISSING`, `RENDER_FAILED`.

### `POST /documents/{doc_id}/layout`

`{engine: "docling"|"heuristic"|"auto", detect_tables: true}` → blocs typés + ordre. Si Docling absent → `engine=heuristic` + warning `LAYOUT_MODEL_UNAVAILABLE`.

### `POST /documents/{doc_id}/preprocess`

`{normalize: true, strip_diacritics: false, lowercase: false, remove_stopwords: false, stem: null|"porter"|"snowball"|"lancaster", lemmatize: true}` → trois couches de texte + trace des transformations. **Aucune option ne modifie `raw`.**

### `POST /documents/{doc_id}/language`

`{sample_pages: 3, force: null|"ar"|"ary"|"fr"|"en"}` → `{lang, script, confidence, method}`. Darija : `confidence: null, warning: "ARY_UNDETERMINED"`.

### `POST /documents/{doc_id}/ner`

`{model: "auto"|"camelbert-msa"|"camembert-base"|"xlm-roberta-base", labels: null, min_score: 0.5}` → entités + offsets + pages. Erreurs : `MODEL_NOT_AVAILABLE`, `LANG_UNSUPPORTED`, `TEXT_TOO_LONG`.

### `POST /documents/{doc_id}/pos`

`{model: "stanza"|"xlm-roberta-base", tagset: "upos"|"xpos"|"both"}` → tokens annotés. Rappel : French-GSD n'a **pas** de XPOS (100 % `_`) → `xpos_available: false` pour le français.

### `POST /documents/{doc_id}/parse`

`{type: "dependency", model: "stanza"}` → arcs `head/deprel` + indicateurs de validité (`cycles: 0`, `multi_root: false`). Erreurs : `MODEL_NOT_AVAILABLE`.

### `POST /documents/{doc_id}/constituency`

`{model: "benepar-en"}` → 200 si disponible, sinon **503 `CONSTITUENCY_UNAVAILABLE`** avec `reason: "NO_TREEBANK_AND_NO_LANG_SUPPORT"`. Ce endpoint existe pour être **honnête** : il ne renvoie jamais un arbre inventé.

### `POST /documents/{doc_id}/classify`

`{taxonomy: "doc_type"|"doc_domain"|"topic", model: "auto", top_k: 3}` → labels + scores + `calibration: "none"`.

### `POST /documents/{doc_id}/embeddings`

`{model: "minilm-multilingual"|"bge-m3"|"e5-large"|"labse", chunk_size: 512, overlap: 0.15}` → `{chunks: 412, dim: 384, collection: "doc_3f2a", reindexed: true}`. Erreurs : `VECTOR_DIM_MISMATCH` (si l'index existait avec un autre modèle → 409), `OOM`.

### `POST /documents/{doc_id}/search`

| | |
|---|---|
| **Input** | `{query: "…", top_k: 8, mode: "dense"|"hybrid", page_filter: null}` |
| **Validation** | `1 ≤ top_k ≤ 50`, `query.length ≤ 500`, index existant |
| **Output 200** | résultats classés |
| **Erreurs** | `INDEX_NOT_FOUND`, `EMBEDDING_MODEL_MISMATCH` |

```json
{"query": "delais de paiement", "mode": "hybrid",
 "results": [{"chunk_id": "3f2a-p3-c02", "page_no": 3, "score": 0.812,
              "dense_score": 0.79, "bm25_score": 6.4,
              "text": "…", "bbox": [72, 210, 523, 690]}]}
```

### `POST /documents/{doc_id}/summarize`

`{method: "extractive"|"abstractive"|"both", ratio: 0.15, max_words: 200, lang: "auto"}` → résumé + segments + pages. Erreurs : `MODEL_NOT_AVAILABLE`, `LANG_UNSUPPORTED`, `TEXT_TOO_SHORT`. Pour `fr` + `abstractive` : warning `ZERO_SHOT_UNVALIDATED`.

### `POST /documents/{doc_id}/translate`

| | |
|---|---|
| **Input** | `{source: "auto", target: "fr", preserve_layout: true, domains: null}` |
| **Validation** | `source ≠ target`, langues ∈ {ar, ar-eg, ary, fr, en}, segments ≤ 512 tokens |
| **Output 202 → 200** | pages/blocs traduits + `length_anomalies` |
| **Erreurs** | `LANG_UNSUPPORTED`, `LICENCE_BLOCKED`, `MODEL_NOT_AVAILABLE`, `SEGMENT_TOO_LONG` |

---

## 4. Speech

### `POST /documents/{doc_id}/speech/asr`

| | |
|---|---|
| **Input** | multipart `audio` (wav/webm/mp3, ≤ 25 Mo, ≤ 30 min), `{language: "auto"}` |
| **Output** | `{text, language, segments:[{start,end,text}], duration_s, model}` |
| **Erreurs** | `AUDIO_TOO_LONG`, `AUDIO_DECODE_FAILED`, `FFMPEG_MISSING`, `MODEL_NOT_AVAILABLE` |

Note : l'ASR peut aussi fonctionner **sans document** via `POST /speech/asr` (commande vocale de l'UI).

### `POST /documents/{doc_id}/speech/tts`

`{text: "…", lang: "ar", voice: null}` → `200 audio/wav` **si** `ENABLE_TTS=true` et licence compatible ; sinon **423** `TTS_DISABLED` ou `LICENCE_BLOCKED`. `text.length ≤ 500`.

---

## 5. Export

### `GET /documents/{doc_id}/export`

| | |
|---|---|
| **Query** | `format=pdf|docx|md|json`, `sections=extraction,summary,ner,classification,translation,search,asr`, `include_bbox=false` |
| **Validation** | au moins une section avec résultat disponible |
| **Output** | fichier binaire + `Content-Disposition` |
| **Erreurs** | `EXPORT_RENDER_FAILED`, `GTK_MISSING`, `EXPORT_RTL_CHECK_FAILED`, `404` si aucune section |

Variante asynchrone `POST /documents/{doc_id}/export` pour les gros documents (> 100 pages).

---

## 6. Jobs, modèles, système

| Méthode | Chemin | Description |
|---|---|---|
| GET | `/jobs/{job_id}` | état + étapes + progression |
| GET | `/jobs/{job_id}/events` | flux SSE (`text/event-stream`) : `progress`, `step`, `log`, `done` |
| DELETE | `/jobs/{job_id}` | annulation coopérative |
| GET | `/jobs?doc_id=&status=` | liste filtrée |
| GET | `/models` | registre (id, tâches, langues, licence, `weight_status`) |
| GET | `/models/{id}` | fiche modèle (model card interne) |
| POST | `/models/{id}/load` | préchargement explicite (admin) |
| POST | `/models/{id}/unload` | libération mémoire |
| GET | `/health` | `{status:"ok", version}` |
| GET | `/health/ready` | vérifie disque, SQLite, Tesseract, ffmpeg, RAM libre |
| GET | `/health/deep` | vérifie chaque dépendance + modèles chargés |
| GET | `/stats` | nombre de documents, taille disque, jobs, temps moyens |
| GET | `/settings` / `PATCH /settings` | `LICENSE_MODE`, `ENABLE_TTS`, TTL, limites |

`/health/ready` renvoie 503 si une dépendance critique manque (ex. Tesseract absent), avec la liste exacte — l'UI affiche alors un écran de configuration au lieu d'échouer à l'usage.

---

## 7. Exemple de flux complet (curl conceptuel)

```
1. POST /documents                      → 201 doc_id=3f2a
2. POST /documents/3f2a/extract         → 202 job_1
3. GET  /jobs/job_1                     → succeeded
4. POST /documents/3f2a/summarize       → 202 job_2  (prérequis preprocess+language auto)
5. GET  /jobs/job_2/events              → progress … done
6. POST /documents/3f2a/translate       → 202 job_3 {target:"fr"}
7. GET  /documents/3f2a/export?format=pdf&sections=summary,translation
```

---

## 8. Sécurité de l'API

| Mesure | Détail |
|---|---|
| Écoute | `127.0.0.1` uniquement par défaut ; `0.0.0.0` exige `API_AUTH=on` + clé |
| CORS | origines locales seulement (`http://localhost:8501`) |
| Taille de requête | limitée par le serveur (55 Mo) **et** par l'application (50 Mo) |
| Noms de fichiers | jamais utilisés comme chemins ; stockage par `doc_id` |
| Path traversal | rejet de `..`, `/`, `\`, caractères de contrôle dans tout paramètre de chemin |
| Injection SQL | requêtes paramétrées uniquement |
| Contenu actif PDF | bloqué par défaut |
| Journalisation | jamais le texte du document, seulement `doc_id` + hash |
| Documents sensibles | aucun envoi externe ; `allow_external_processing=false` verrouillé |
| Suppression | endpoint dédié, cascade vérifiée |

---

## 9. Ce que l'API n'expose pas (volontairement)

- Aucun endpoint d'**entraînement** : l'API sert l'inférence, pas le training (réservé aux notebooks/scripts).
- Aucun endpoint d'**upload de dataset**.
- Aucun endpoint d'exécution de code arbitraire.
- Aucun accès direct au système de fichiers (les artefacts passent par `result_ref` + endpoints dédiés).
