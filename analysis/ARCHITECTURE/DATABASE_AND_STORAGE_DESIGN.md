# DATABASE_AND_STORAGE_DESIGN
## PDF NLP Assistant — schéma SQLite, stockage fichiers et vecteurs

**Date :** 12/12/2026 — **Phase :** 06 (conception ; aucune base créée)
**Choix :** SQLite (index et état) + filesystem (artefacts) + ChromaDB (vecteurs). Justification dans `TECHNOLOGY_STACK_DECISIONS.md` §5-6.

---

## 1. Règle de répartition

| Type de donnée | Où | Pourquoi |
|---|---|---|
| Métadonnées, état, jobs, liens | **SQLite** | requêtes, transactions, intégrité |
| Texte extrait, annotations, bbox | **Fichiers JSON (gzip)** | volume, non requêtable utilement |
| Vecteurs | **ChromaDB** | recherche ANN + filtres |
| PDF originaux | **Filesystem** | immuable, servi tel quel |
| Exports | **Filesystem** | binaires |
| Logs | **Fichiers** | rotation, pas de requête |
| Registre de modèles | **YAML** dans le dépôt | versionné avec le code |

**Seuil :** une colonne SQLite ne stocke jamais plus de ~4 Ko de texte. Au-delà → artefact + `artifact.path`.

---

## 2. Schéma relationnel (DDL de conception)

```sql
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE documents (
  doc_id          TEXT PRIMARY KEY,          -- sha256 tronque 32
  sha256          TEXT NOT NULL UNIQUE,
  filename        TEXT NOT NULL,
  size_bytes      INTEGER NOT NULL,
  page_count      INTEGER,
  is_encrypted    INTEGER NOT NULL DEFAULT 0,
  language        TEXT,                      -- ar | ar-EG | ary | fr | en | und
  language_conf   REAL,
  status          TEXT NOT NULL,             -- uploaded | extracting | ready | failed
  storage_path    TEXT NOT NULL,
  validation_json TEXT,                      -- rapport M01
  created_at      TEXT NOT NULL,
  last_access_at  TEXT,
  expires_at      TEXT
);

CREATE TABLE pages (
  doc_id      TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
  page_no     INTEGER NOT NULL,
  width       REAL, height REAL, rotation INTEGER DEFAULT 0,
  source      TEXT,                          -- native | ocr | hybrid | encrypted
  char_count  INTEGER,
  has_text    INTEGER,
  artifact_id TEXT,                          -- page JSON (blocs, mots, bbox)
  PRIMARY KEY (doc_id, page_no)
);

CREATE TABLE artifacts (
  artifact_id  TEXT PRIMARY KEY,
  doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
  kind         TEXT NOT NULL,                -- extraction|layout|preprocess|annotation|chunks|summary|translation|speech|export
  rel_path     TEXT NOT NULL,
  bytes        INTEGER, compressed INTEGER DEFAULT 0,
  sha256       TEXT,
  created_at   TEXT NOT NULL
);

CREATE TABLE runs (
  run_id        TEXT PRIMARY KEY,
  doc_id        TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
  module        TEXT NOT NULL,               -- M02 .. M11
  task          TEXT NOT NULL,               -- extract|ocr|layout|ner|pos|parse|classify|embed|search|summarize|translate|asr|tts|export
  params_hash   TEXT NOT NULL,
  model_id      TEXT,
  model_version TEXT,
  licence       TEXT,
  device        TEXT,
  status        TEXT NOT NULL,               -- queued|running|succeeded|partial|failed|cancelled
  params_json   TEXT,
  metrics_json  TEXT,                        -- runtime_ms, pages, tokens, peak_ram_mb
  warnings_json TEXT,
  error_code    TEXT,
  artifact_id   TEXT,
  created_at    TEXT NOT NULL,
  finished_at   TEXT
);
CREATE INDEX idx_runs_cache ON runs(doc_id, task, params_hash, model_id, model_version);
CREATE INDEX idx_runs_status ON runs(status, created_at);

CREATE TABLE jobs (
  job_id        TEXT PRIMARY KEY,
  doc_id        TEXT REFERENCES documents(doc_id) ON DELETE CASCADE,
  tasks_json    TEXT NOT NULL,
  options_json  TEXT,
  priority      INTEGER DEFAULT 5,
  status        TEXT NOT NULL,
  progress      REAL DEFAULT 0,
  current_step  TEXT,
  cancel_flag   INTEGER DEFAULT 0,
  idempotency_key TEXT UNIQUE,
  created_at    TEXT NOT NULL,
  started_at    TEXT, finished_at TEXT,
  error_json    TEXT
);
CREATE INDEX idx_jobs_status ON jobs(status, priority, created_at);

CREATE TABLE job_steps (
  job_id      TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
  step_no     INTEGER NOT NULL,
  module      TEXT NOT NULL,
  status      TEXT NOT NULL,
  runtime_ms  INTEGER,
  error_code  TEXT,
  PRIMARY KEY (job_id, step_no)
);

CREATE TABLE chunks (
  chunk_id        TEXT PRIMARY KEY,
  doc_id          TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
  page_no         INTEGER NOT NULL,
  char_start      INTEGER, char_end INTEGER,
  token_count     INTEGER,
  section_title   TEXT,
  artifact_id     TEXT,
  embedding_model TEXT NOT NULL,
  embedding_dim   INTEGER NOT NULL,
  UNIQUE (doc_id, page_no, char_start, embedding_model)
);
CREATE INDEX idx_chunks_doc ON chunks(doc_id);

CREATE TABLE collections (
  collection_name TEXT PRIMARY KEY,          -- doc_<doc_id> ou global_<model>
  doc_id          TEXT REFERENCES documents(doc_id) ON DELETE CASCADE,
  embedding_model TEXT NOT NULL,
  embedding_dim   INTEGER NOT NULL,
  n_chunks        INTEGER,
  created_at      TEXT NOT NULL
);

CREATE TABLE model_usage (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  model_id    TEXT NOT NULL,
  version     TEXT,
  loaded_at   TEXT, unloaded_at TEXT,
  load_ms     INTEGER,
  device      TEXT,
  peak_ram_mb INTEGER,
  oom         INTEGER DEFAULT 0
);

CREATE TABLE settings (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE audit_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  actor TEXT NOT NULL DEFAULT 'local',
  action TEXT NOT NULL,
  doc_id TEXT,
  module TEXT,
  model_id TEXT,
  outcome TEXT,
  error_code TEXT,
  request_id TEXT
);
CREATE INDEX idx_audit_ts ON audit_log(ts);
```

### Diagramme ER

```mermaid
erDiagram
    DOCUMENTS ||--o{ PAGES : contient
    DOCUMENTS ||--o{ ARTIFACTS : produit
    DOCUMENTS ||--o{ RUNS : execute
    DOCUMENTS ||--o{ CHUNKS : decoupe
    DOCUMENTS ||--o{ COLLECTIONS : indexe
    DOCUMENTS ||--o{ JOBS : planifie
    RUNS ||--o| ARTIFACTS : ecrit
    JOBS ||--o{ JOB_STEPS : contient
    DOCUMENTS {
      text doc_id PK
      text sha256
      text filename
      int page_count
      text language
      text status
    }
    RUNS {
      text run_id PK
      text task
      text model_id
      text model_version
      text params_hash
      text status
    }
    CHUNKS {
      text chunk_id PK
      int page_no
      int char_start
      text embedding_model
    }
```

---

## 3. Index vectoriel (ChromaDB)

| Paramètre | Valeur | Justification |
|---|---|---|
| Mode | `PersistentClient` local | pas de serveur à maintenir |
| Collection | `doc_<doc_id>` par document | suppression atomique par document |
| Métriques | `cosine` | normalisé, standard pour texte |
| Métadonnées par vecteur | `doc_id`, `page_no`, `chunk_id`, `lang`, `section_title` | filtrage et citation |
| `hnsw:space` | `cosine` | explicite |
| Taille max visée | ~50 000 chunks par collection | au-delà, latence CPU à surveiller (non mesurée) |

**Point de vigilance documenté** : une collection est liée à **un** modèle d'embedding (dimension et espace). Un changement de modèle ⇒ nouvelle collection ou réindexation forcée. Aucune requête croisée entre deux modèles n'est autorisée (le score n'aurait aucun sens).

**Télémétrie** : à désactiver explicitement (`anonymized_telemetry=false`) car elle est activée par défaut dans Chroma. **Non vérifiée** dans la version cible.

---

## 4. Arborescence disque

```
DATA/                                  (hors dépôt git, .gitignore)
├── app.db                             SQLite (WAL + shm)
├── documents/
│   └── {doc_id}/
│       ├── original.pdf               immuable
│       ├── extraction.json.gz
│       ├── layout.json.gz
│       ├── preprocessed.json.gz
│       ├── annotations.json.gz
│       ├── language.json
│       ├── pages/
│       │   ├── 0001.json              blocs + mots + bbox
│       │   └── 0002.json
│       └── runs/
│           └── {run_id}.json
├── exports/
│   └── {doc_id}/{run_id}.pdf
├── vectors/
│   └── chroma/                        persist directory
├── models/                            cache de poids (jamais dans le dépôt)
│   ├── hf/                            HF_HOME
│   └── stanza/
├── tmp/
│   └── {job_id}/                      nettoyé en fin de job
└── logs/
    ├── app.log
    └── audit.log
```

**Règles**
- `DATA/` n'est jamais versionné.
- `models/` est configurable par `MODELS_DIR` (peut pointer vers un autre disque).
- `tmp/{job_id}` est créé avec un nom aléatoire et supprimé dans un `finally`, même en cas d'erreur.
- Les chemins ne contiennent **jamais** le nom de fichier utilisateur (risque de traversée et de collision Unicode).

---

## 5. Cache et revalidation

```
clé = sha256(doc_sha256 | task | params_json_normalise | model_id | model_version)
```

| Cas | Comportement |
|---|---|
| Même clé, `succeeded` | renvoie l'artefact existant, `cached: true` |
| Même clé, `partial` | renvoie l'artefact + warnings |
| Même clé, `failed` | relance (une panne transitoire ne doit pas empoisonner le cache) |
| Modèle mis à jour | clé différente ⇒ recalcul |
| Paramètres modifiés | clé différente ⇒ recalcul |

Pas de TTL sur les résultats : ils vivent tant que le document vit. C'est la purge document qui les supprime.

---

## 6. Intégrité et concurrence

| Sujet | Décision |
|---|---|
| Transactions | une transaction par écriture d'état (run + artefact) |
| WAL | activé (lecture pendant écriture) |
| Concurrence | 1 écrivain SQLite + N lecteurs ; les workers n'écrivent que de courtes transactions |
| Fichiers | écriture atomique (`tmp` + `os.replace`) |
| Orphelins | job de démarrage : artefacts sans document, runs `running` > 2× timeout → `failed` |
| Vérification | `PRAGMA integrity_check` au démarrage (option `--check`) |
| Sauvegarde | copie de `app.db` + `documents/` ; les vecteurs sont **reconstructibles** depuis les chunks |

**Décision importante** : l'index vectoriel n'est **pas** sauvegardé prioritairement — il est dérivable des chunks et du modèle. Sauvegarder les chunks suffit. Cela réduit fortement le coût de sauvegarde.

---

## 7. Migrations

- Table `schema_migrations(version INTEGER PRIMARY KEY, applied_at TEXT)`.
- Migrations numérotées, idempotentes, appliquées au démarrage.
- Aucune suppression de colonne destructive : ajout + dépréciation.

---

## 8. Volumétrie et limites (estimations, non mesurées)

| Table | Lignes attendues (usage étudiant) | Taille estimée |
|---|---|---|
| `documents` | 10² – 10³ | < 1 Mo |
| `pages` | 10⁴ – 10⁵ | ~10 Mo |
| `runs` | 10⁴ – 10⁵ | ~50 Mo |
| `chunks` | 10⁵ – 10⁶ | ~200 Mo |
| `audit_log` | 10⁵ | ~30 Mo |
| Chroma (384 dims) | 10⁶ chunks | ~1,5 Go |

Sur 106,69 Go libres, la marge est large ; le facteur limitant est la **RAM** au chargement de l'index, pas le disque.

---

## 9. Chiffrement et données personnelles

| Sujet | Décision |
|---|---|
| Chiffrement au repos | non par défaut (SQLite en clair) ; option documentée si besoin |
| Données personnelles | les PDF peuvent en contenir → aucune diffusion externe, purge TTL, logs sans contenu |
| Anonymisation | hors périmètre de cette phase |
| Suppression | cascade + `audit_log` conservé sans contenu |
| Export | l'utilisateur télécharge, rien n'est poussé |

**Limite assumée** : un poste local non chiffré n'offre pas de protection contre un accès physique. C'est acceptable pour un projet académique, à signaler explicitement dans le rapport final.
