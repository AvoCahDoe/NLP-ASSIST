# RESOURCE_AND_DEPLOYMENT_ARCHITECTURE
## PDF NLP Assistant — environnements, mémoire, déploiement

**Date :** 12/12/2026 — **Phase :** 06 (conception)
**Base mesurée :** Windows 11, 8 processeurs logiques, **15,81 Go RAM**, **aucun GPU NVIDIA**, 106,69 Go libres, Python 3.12.10, torch 2.15.0+cpu.

---

## 1. Les trois environnements (rôles disjoints)

| | **A — Local CPU** | **B — Colab GPU** | **C — Production locale** |
|---|---|---|---|
| **Rôle** | développement, extraction, prétraitement, algorithmes classiques, tests, inférence légère | fine-tuning, deep learning, modèles lourds | usage final, UI, traitement par lots, cache |
| **Matériel** | 8 cœurs, 15,81 Go, 0 GPU | T4 16 Go / A100 40 Go — **Non vérifié** | même machine que A |
| **Ce qui tourne** | sklearn, Stanza, MiniLM, Tesseract, pdfplumber | XLM-R, mT5, mBART, NLLB, bge-m3, Whisper | API + UI + 1 modèle lourd à la fois |
| **Ce qui ne tourne pas** | fine-tuning Transformer, Whisper-medium | service permanent, UI | plusieurs gros modèles simultanés |
| **Persistance** | `DATA/` local | éphémère (sessions coupées) | `DATA/` local |
| **Réseau** | hors-ligne après installation | nécessaire | hors-ligne |

**Règle :** l'environnement B ne reçoit **jamais** de PDF utilisateur. Il ne reçoit que des datasets publics et renvoie des poids fine-tunés.

---

## 2. Budget mémoire (le facteur limitant)

### 2.1 Consommation de base estimée

| Poste | Estimation | Statut |
|---|---|---|
| Windows 11 + services | 3,0 – 4,5 Go | ordre de grandeur usuel |
| Python + FastAPI + Streamlit | 0,4 – 0,7 Go | à mesurer |
| SQLite + Chroma (métadonnées) | 0,2 – 0,6 Go | dépend du nombre de chunks |
| pdfplumber sur 1 page complexe | 0,1 – 0,5 Go (pic) | à mesurer |
| **Sous-total sans modèle** | **≈ 4 - 6 Go** | — |
| **Marge de sécurité exigée** | **3 Go** | choix de conception |
| **Disponible pour un modèle** | **≈ 6 - 9 Go** | calcul |

### 2.2 Empreinte des modèles (arithmétique, non mesurée)

| Modèle | Poids fp32 | + overhead ≈ 30 % | Verdict sur cette machine |
|---|---:|---:|---|
| MiniLM multilingue (118 M) | 0,47 Go | 0,62 Go | confortable |
| CAMeLBERT / CamemBERT (110 M) | 0,44 Go | 0,57 Go | confortable |
| Whisper-small (244 M) | 0,98 Go | 1,27 Go | OK (lent) |
| BART-large-CNN (406 M) | 1,62 Go | 2,11 Go | OK, seul |
| mT5-base (~580 M) | 2,32 Go | 3,02 Go | limite |
| bge-m3 (569 M) | 2,28 Go | 2,96 Go | limite |
| NLLB-600M (600 M) | 2,40 Go | 3,12 Go | limite |
| mBART-50 (~611 M) | 2,44 Go | 3,18 Go | limite |
| MMS ASR (~1 B) | 4,00 Go | 5,20 Go | déconseillé |
| XTTS-v2 | ≥ 1,8 Go + vocoder | ~3 Go | démo uniquement |

**Conclusion :** un seul modèle de la classe 600 M à la fois, avec la marge de 3 Go respectée. Les modèles ≥ 1 B sont techniquement chargeables mais exposent à un swap sévère → refus par défaut.

---

## 3. Politique de gestion mémoire (Environment C)

| Mécanisme | Règle |
|---|---|
| **Lazy loading** | un modèle n'est chargé qu'au premier appel de sa tâche |
| **Verrou lourd** | 1 seul modèle > 300 M en RAM ; les autres jobs attendent |
| **Unloading** | après `idle_timeout` (défaut 10 min) ou pression mémoire |
| **LRU** | éviction du modèle le moins récemment utilisé |
| **Seuil de refus** | si RAM libre < 3 Go → `MODEL_OOM` **avant** de charger (pas après le crash) |
| **Batch adaptatif** | OOM pendant l'inférence → batch ÷ 2 → nouvelle tentative (max 3) → échec typé |
| **CPU fallback** | si CUDA demandé mais absent → CPU avec `device=cpu` explicite |
| **Quantisation** | int8 CPU **optionnelle**, jamais par défaut (change les scores) |
| **gc** | `gc.collect()` + `torch.cuda.empty_cache()` (si GPU) après déchargement |

---

## 4. Traitement par lots

| Contexte | Lot | Contrainte |
|---|---|---|
| Upload multiple | fichier par fichier, jamais en parallèle sur l'extraction | mémoire |
| Extraction | page par page | pics pdfplumber |
| Embeddings | 8-32 chunks par batch | 512-1024 tokens |
| Traduction | 8 segments | 512 tokens max |
| Résumé | 1 chunk à la fois | fenêtre modèle |
| ASR | 1 fenêtre de 30 s | temps CPU |
| Nuit (« batch mode ») | file séquentielle, reprise après crash | 1 job lourd |

Le **mode batch nocturne** est l'usage recommandé pour traiter 100 PDF d'un coup : il évite de bloquer l'UI et exploite le cache.

---

## 5. Diagramme 7 — Architecture de déploiement

```mermaid
flowchart TB
    subgraph HOST["Poste Windows 11 — 8 CPU, 15,81 Go RAM, 0 GPU"]
        subgraph PROC1["Processus 1 — uvicorn"]
            API["FastAPI<br/>127.0.0.1:8000"]
            ORCH["Orchestrateur<br/>+ ThreadPool"]
            HEAVY["Pool lourd<br/>1 worker"]
            LIGHT["Pool leger<br/>4 workers"]
            API --> ORCH
            ORCH --> HEAVY
            ORCH --> LIGHT
        end
        subgraph PROC2["Processus 2 — Streamlit"]
            UI["UI<br/>127.0.0.1:8501"]
        end
        subgraph STORE["Stockage local"]
            SQL[("SQLite WAL<br/>DATA/app.db")]
            FS["DATA/documents<br/>originaux + artefacts"]
            CH[("ChromaDB<br/>DATA/vectors")]
            MOD["DATA/models<br/>poids (hors depot)"]
        end
        subgraph NATIVE["Dependances natives"]
            TES["Tesseract 5<br/>ara/fra/eng"]
            FF["ffmpeg"]
            GTK["GTK / Pango<br/>WeasyPrint"]
        end
        UI -->|"HTTP JSON"| API
        API --> SQL
        ORCH --> FS
        HEAVY --> MOD
        LIGHT --> MOD
        HEAVY --> CH
        HEAVY --> TES
        HEAVY --> FF
        API --> GTK
    end
    subgraph COLAB["Environment B — Colab GPU (Non verifie)"]
        NB["Notebooks<br/>fine-tuning"]
        GPU["T4 16 Go / A100 40 Go"]
        NB --> GPU
    end
    COLAB -->|"poids fine-tunes .safetensors"| MOD
```

**Un seul hôte.** Pas de conteneur obligatoire ; Docker reste une option documentée pour la reproductibilité, pas une exigence.

---

## 6. Topologie des processus

| Processus | Port | Rôle | Redémarrage |
|---|---|---|---|
| `uvicorn app.main:app` | 8000 | API + orchestration + workers in-process | manuel / script |
| `streamlit run ui/app.py` | 8501 | interface | manuel / script |
| Tesseract | — | sous-processus par page | — |
| ffmpeg | — | sous-processus par audio | — |

**Pourquoi les workers dans le processus API ?** Les modèles ne sont pas sérialisables de façon fiable ; un pool de threads partage les poids chargés. Un processus séparé multiplierait la RAM par le nombre de workers — impossible avec 15,81 Go.

**Limite :** le GIL limite le parallélisme CPU des calculs Python purs, mais les opérations lourdes (torch, NumPy, Tesseract) libèrent le GIL. Acceptable pour un usage mono-utilisateur.

---

## 7. Démarrage et arrêt

### Séquence de démarrage
1. Vérification des dépendances natives (`/health/ready` interne) : Tesseract, ffmpeg, GTK, disque.
2. Migration SQLite (`schema_migrations`).
3. Nettoyage : `tmp/` orphelins, jobs `running` expirés → `failed`.
4. Purge TTL.
5. Chargement du registre `models.yaml` + vérification de l'existence des poids (sans les charger).
6. Ouverture de Chroma.
7. Mise à disposition de l'API ; l'UI affiche l'état réel, y compris les manques.

### Arrêt propre
- Refus des nouveaux jobs, attente des jobs en cours (timeout 30 s), flush SQLite, fermeture Chroma.
- Les jobs interrompus sont marqués `failed` avec `INTERRUPTED` et **relançables**.

---

## 8. Observabilité

| Signal | Où | Contenu |
|---|---|---|
| Logs applicatifs | `DATA/logs/app.log` (rotation 10 Mo × 5) | niveau, module, `doc_id`, `run_id`, `error_code` — **jamais le texte du document** |
| Audit | table `audit_log` | action, modèle, résultat |
| Métriques runtime | `runs.metrics_json` | `runtime_ms`, `peak_ram_mb`, pages, tokens |
| Santé | `/health/ready` | état des dépendances |
| Erreurs | code typé + `request_id` | corrélation log ↔ réponse |

**Ce qui n'est pas collecté :** contenu des PDF, requêtes de recherche, textes traduits. Aucune télémétrie sortante.

---

## 9. Sauvegarde et restauration

| Élément | Sauvegarde | Restaurable |
|---|---|---|
| `DATA/app.db` | copie à froid (WAL checkpoint) | oui |
| `DATA/documents/` | copie | oui |
| `DATA/vectors/` | **non prioritaire** | reconstructible depuis les chunks |
| `DATA/models/` | non (re-téléchargeable) | oui |
| Code + `models.yaml` | git | oui |

Procédure : arrêt → `PRAGMA wal_checkpoint(TRUNCATE)` → copie → redémarrage. Aucune sauvegarde à chaud sans précaution WAL.

---

## 10. Dimensionnement disque

| Poste | Estimation | Base |
|---|---|---|
| Code + venv | 2 – 4 Go | torch CPU inclus |
| Poids de tous les modèles de la sélection | 10 – 25 Go | somme des fp32 (calcul) |
| Datasets (existants) | 27,62 Go | **mesuré** |
| Données applicatives (10³ docs) | 5 – 20 Go | artefacts + vecteurs |
| Marge | **≥ 30 Go** | — |
| **Total sur 106,69 Go libres** | **≈ 75 – 100 Go** | **serré mais faisable** |

**Alerte :** si tous les modèles sont téléchargés **et** tous les datasets conservés, la marge devient faible. Recommandation : ne télécharger que les poids réellement utilisés (`models fetch <id>` à la demande).

---

## 11. Scénarios de charge (qualitatifs, non mesurés)

| Scénario | Comportement attendu | Risque |
|---|---|---|
| 1 PDF de 10 pages, MiniLM + Stanza | fluide | faible |
| 1 PDF de 200 pages, extraction seule | lent mais stable (page par page) | pic mémoire pdfplumber |
| 1 PDF de 500 pages + résumé abstractif | très long, résumé hiérarchique | timeout |
| Whisper-small sur 10 min d'audio | longue attente CPU | frustration utilisateur |
| 3 utilisateurs simultanés | file d'attente | 1 seul job lourd |
| Traduction NLLB d'un document de 100 pages | plusieurs heures sur CPU | à réserver au batch nocturne |

**Aucune de ces durées n'est mesurée** : elles sont déduites de la taille des modèles, pas d'un benchmark.

---

## 12. Sécurité du déploiement

| Mesure | État |
|---|---|
| Écoute loopback uniquement | par défaut |
| Exposition réseau | interdite sans `API_AUTH=on` + TLS (non configuré ici) |
| Compte système | utilisateur non-administrateur recommandé |
| Accès disque | `DATA/` avec permissions utilisateur |
| Mises à jour | `pip` depuis PyPI officiel uniquement |
| Poids de modèles | sources officielles (HF) uniquement, hash vérifié à l'installation (phase 07) |
| Aucun service externe | sauf consentement explicite |

---

## 13. Ce qui rendrait le déploiement plus confortable (hors périmètre)

| Amélioration | Gain | Coût |
|---|---|---|
| GPU ≥ 8 Go VRAM | 10-50× sur l'inférence Transformer | matériel |
| 32 Go RAM | 2-3 modèles simultanés | matériel |
| SSD NVMe dédié | chargement des poids | matériel |
| Docker + image figée | reproductibilité | apprentissage |
| Reverse proxy + TLS | accès distant sécurisé | configuration |

Aucune de ces options n'est supposée disponible.
