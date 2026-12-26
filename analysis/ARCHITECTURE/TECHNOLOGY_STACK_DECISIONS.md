# TECHNOLOGY_STACK_DECISIONS
## PDF NLP Assistant — choix technologiques comparés et justifiés

**Date :** 12/12/2026 — **Phase :** 06 (conception)
**Méthode :** comparaison sur 6 critères pondérés pour un projet **étudiant solo**, CPU-only, Windows 11.
**Échelle :** 1 (mauvais) à 5 (excellent). Les notes sont des **jugements d'architecture**, pas des benchmarks mesurés.

Critères et poids (adaptés au contexte réel) :
- **Adéquation fonctionnelle** 30 % — la techno fait-elle vraiment le travail demandé ?
- **Coût d'apprentissage / maintenance** 25 % — un étudiant seul doit pouvoir la maintenir.
- **Empreinte CPU/RAM** 20 % — 15,81 Go RAM, aucun GPU.
- **Installation Windows** 15 % — pas de dépendance native ingérable.
- **Licence** 10 % — compatible avec un dépôt académique public.

> ⚠️ Les notes de licence ne sont attribuées que pour les licences **vérifiées** en phase 05. Les autres sont notées « Non vérifié » et pénalisées par prudence.

---

## 1. Framework d'interface et d'API

| Option | Adéquation | Apprentissage | RAM | Windows | Licence | **Total** |
|---|---:|---:|---:|---:|---:|---:|
| **FastAPI + Streamlit** | 5 | 5 | 4 | 5 | 5 (MIT / Apache-2.0) | **4,85** |
| FastAPI + React (SPA) | 5 | 2 | 5 | 4 | 5 | 3,85 |
| FastAPI + Jinja2/HTMX | 4 | 3 | 5 | 5 | 5 | 4,05 |
| Streamlit seul (sans API) | 3 | 5 | 4 | 5 | 5 | 3,95 |
| Angular + FastAPI | 5 | 1 | 5 | 3 | 5 | 3,35 |
| Django (monolithe) | 4 | 3 | 4 | 5 | 5 | 3,90 |

**Décision : FastAPI (backend) + Streamlit (frontend).**

Justification :
- **FastAPI** donne gratuitement : validation Pydantic, OpenAPI/Swagger (utile pour la soutenance), `BackgroundTasks`, SSE, séparation nette module/API qui rend les modules testables sans UI.
- **Streamlit** permet de livrer les 18 sections sans écrire de JavaScript, sans toolchain Node, et avec un polling de job trivial (`st.rerun` + `session_state`). C'est le meilleur rapport fonctionnalités/effort pour un projet académique solo.
- **React et Angular rejetés** : ils apporteraient un meilleur rendu mais imposent Node, un build, un routage, une gestion d'état et deux langages à maintenir — coût non justifié ici. L'API restant stable, une SPA React pourra être ajoutée plus tard **sans modifier le backend** (critère de réversibilité).
- **Streamlit seul rejeté** : impossible d'exposer des endpoints documentés et de tester les modules indépendamment de l'UI.

Limites assumées : Streamlit recharge le script à chaque interaction (état à gérer via `session_state`) ; pas de routage profond ; l'aperçu PDF se fait via le viewer natif du navigateur (iframe) et non un moteur de rendu Python.

---

## 2. Extraction PDF

| Option | Adéquation | Apprentissage | RAM | Windows | Licence | **Total** |
|---|---:|---:|---:|---:|---:|---:|
| **pypdf** (validation, pages, métadonnées) | 4 | 5 | 5 | 5 | 4 (BSD-3 probable, non vérifié) | 4,60 |
| **pdfplumber** (mots + bbox + tables) | 5 | 4 | 3 | 4 | 3 (Non vérifié) | 4,25 |
| PyMuPDF | 5 | 4 | 4 | 5 | **1 (AGPL-3.0)** | 3,90 |
| pdfminer.six | 4 | 3 | 3 | 5 | 4 (MIT, non revérifié) | 3,80 |
| Docling (extraction complète) | 5 | 3 | 3 | 3 | 5 (MIT) | 4,05 |

**Décision : pypdf (validation/ métadonnées) + pdfplumber (contenu et coordonnées) ; PyMuPDF exclu par défaut.**

Justification :
- Séparation des rôles : **pypdf** est léger et suffit pour `len(pages)`, `is_encrypted`, métadonnées, et la validation initiale ; **pdfplumber** est le seul à exposer les caractères avec `bbox`, les mots et les tables — indispensable pour le layout et les surlignages.
- **PyMuPDF rejeté** malgré ses performances : AGPL-3.0 contaminerait le dépôt. Il reste documenté comme **alternative explicitement activable** si l'utilisateur accepte l'AGPL (`EXTRACTION_BACKEND=pymupdf`), jamais par défaut.
- Coût mémoire de pdfplumber : il charge une page à la fois, mais une page de 2 000+ objets peut peser ; d'où la règle « une page en mémoire, jamais le document ».

---

## 3. OCR

| Option | Adéquation | Apprentissage | RAM | Windows | Licence | **Total** |
|---|---:|---:|---:|---:|---:|---:|
| **Tesseract** (pytesseract) | 4 | 4 | 5 | 3 (installeur tiers) | 5 (Apache-2.0) | 4,20 |
| **PaddleOCR** | 5 | 3 | 3 | 2 (paddle natif) | 5 (Apache-2.0) | 3,80 |
| EasyOCR | 4 | 4 | 2 | 4 | 5 (Apache-2.0) | 3,65 |
| docTR | 4 | 2 | 3 | 3 | 4 (Apache-2.0, non revérifié) | 3,25 |
| ocrmypdf | 4 | 3 | 3 | 2 | **2 (dépend de Ghostscript AGPL)** | 3,15 |

**Décision : Tesseract en moteur primaire ; PaddleOCR en second recours configurable ; EasyOCR et ocrmypdf écartés.**

Justification :
- Tesseract : licence Apache-2.0 vérifiée, packs `ara`, `fra`, `eng` existants (existence vérifiée, **qualité non mesurée**), sortie avec `conf` par mot et `tsv` avec bbox → exploitable pour le surlignage.
- PaddleOCR : meilleure robustesse attendue sur scènes complexes, mais installation `paddlepaddle` plus lourde sous Windows et support arabe **partiellement vérifié** → option, pas défaut.
- EasyOCR écarté : tire `torch` (déjà présent en CPU) + OpenCV + téléchargements au premier appel ; empilement redondant pour un gain non démontré.
- ocrmypdf écarté : Ghostscript (AGPL) est un risque de licence évitable.

**Limite majeure conservée :** aucune vérité terrain OCR n'existe localement ⇒ **le CER/WER OCR n'est pas calculable**. Le système expose donc des indicateurs de substitution (taux de pages vides, ratio de caractères non latins/arabes valides, taux de mots hors dictionnaire) et **n'affiche jamais un CER inventé**.

---

## 4. Analyse de layout

| Option | Adéquation | Apprentissage | RAM | Windows | Licence | **Total** |
|---|---:|---:|---:|---:|---:|---:|
| **Docling** (pipeline + modèle de layout) | 5 | 3 | 3 | 3 | 5 (code MIT) | 4,05 |
| **Table Transformer** (tables) | 4 | 3 | 4 | 4 | 5 (MIT) | 4,10 |
| LayoutLMv3 (fine-tuning) | 5 | 2 | 2 | 3 | **2 (CC-BY-NC-SA)** | 3,05 |
| Heuristiques géométriques maison | 3 | 5 | 5 | 5 | 5 | 4,05 |
| PubLayNet entraîné localement | – | – | – | – | – | **impossible : dossier vide** |
| DocLayNet supervisé localement | – | – | – | – | – | **impossible : pas de catégories layout** |

**Décision : Docling (inférence) + Table Transformer pour les tables + heuristiques géométriques en repli. Aucun entraînement de layout.**

Justification :
- Les données locales **interdisent** l'entraînement supervisé : les 81 471 JSON de DocLayNet_extra contiennent des cellules texte (bbox, police, couleur) et des métadonnées de document, **sans catégorie de layout** dans l'échantillon de 300 ; PubLayNet est un dossier vide. C'est une contrainte factuelle, pas un choix.
- Docling fournit un pipeline prêt (layout + ordre de lecture + tables) sous licence MIT pour le **code** ; la licence des **poids** du modèle de layout est **Non vérifiée** → à confirmer avant diffusion.
- Table Transformer (28,8 M, MIT) est spécialisé détection/structure de tables et peu coûteux.
- Heuristiques (taille de police, position, espacement, répétition en en-tête/pied) assurent un fonctionnement **sans aucun poids** — utile en mode dégradé et pour les expériences académiques.

---

## 5. Base de données et stockage

| Option | Adéquation | Apprentissage | RAM | Windows | Licence | **Total** |
|---|---:|---:|---:|---:|---:|---:|
| **SQLite** (métadonnées, jobs, résultats) | 5 | 5 | 5 | 5 | 5 (domaine public) | **5,00** |
| Fichiers JSON par document | 4 | 5 | 5 | 5 | – | 4,70 |
| PostgreSQL | 5 | 2 | 3 | 3 | 5 | 3,50 |
| MongoDB | 4 | 2 | 3 | 3 | 4 (SSPL) | 3,05 |

**Décision : SQLite pour l'index et l'état ; JSON sur disque pour les artefacts volumineux ; les deux, pas l'un ou l'autre.**

Justification :
- SQLite : zéro serveur, transactionnel, requêtable (liste des documents, état des jobs, cache), un seul fichier sauvegardable. PostgreSQL serait surdimensionné et imposerait un service à maintenir sous Windows.
- Les sorties lourdes (POS token par token, bbox de 500 pages) ne doivent **pas** vivre dans des colonnes : elles vont en JSON compressé sur disque, référencées par `artifact.path`. SQLite garde ce qui doit être filtré/trié.
- Règle : une ligne SQLite ne dépasse jamais quelques Ko ; un artefact JSON peut peser des dizaines de Mo.

---

## 6. Base vectorielle

| Option | Adéquation | Apprentissage | RAM | Windows | Licence | **Total** |
|---|---:|---:|---:|---:|---:|---:|
| **ChromaDB** (persistant) | 5 | 5 | 4 | 4 | 4 (Apache-2.0) | **4,60** |
| FAISS | 5 | 3 | 5 | 3 (wheels) | 4 (MIT) | 4,05 |
| Qdrant | 5 | 2 | 3 | 3 | 4 (Apache-2.0) | 3,50 |
| NumPy brut (cosine) | 3 | 5 | 5 | 5 | 5 | 4,05 |

**Décision : ChromaDB (mode embarqué/persistant) ; FAISS documenté comme alternative « expériences » ; NumPy pour les tests unitaires.**

Justification :
- Chroma stocke **vecteur + métadonnées + id de chunk** dans un seul magasin persistant, avec filtres (`doc_id`, `page_no`, `lang`). Avec FAISS il faudrait maintenir soi-même la table id→métadonnées, ce qui est une source de bugs.
- Sur quelques dizaines de milliers de chunks, Chroma en mode local tient largement en RAM ; au-delà, l'index HNSW reste le goulot — acceptable à l'échelle d'un projet étudiant.
- FAISS reste pertinent pour les **expériences comparatives** (mesure de recall@k, brut de performance) et pour un basculement si Chroma devient un frein.
- **Non vérifié :** télémétrie Chroma activée par défaut (à désactiver explicitement) et comportement sous Windows avec chemins non-ASCII.

---

## 7. Génération PDF (export)

| Option | Adéquation | RTL arabe | Apprentissage | Windows | Licence | **Total** |
|---|---:|---:|---:|---:|---:|---:|
| **WeasyPrint** (HTML/CSS → PDF) | 5 | 5 (Pango/HarfBuzz) | 3 | **2 (GTK requis)** | 5 (BSD-3) | 3,95 |
| **ReportLab** + arabic-reshaper + python-bidi | 4 | 4 | 3 | 5 | 4 (BSD-3) | 4,15 |
| fpdf2 | 3 | 3 | 4 | 5 | 3 (LGPL) | 3,55 |
| Impression navigateur (`window.print`) | 3 | 5 | 5 | 5 | – | 4,10 |
| PyMuPDF (écriture) | 5 | 3 | 3 | 5 | **1 (AGPL)** | 3,35 |

**Décision : chaîne principale HTML → WeasyPrint (RTL natif) ; repli ReportLab + reshaper/bidi ; repli ultime impression navigateur.**

Justification :
- L'arabe exige un **shaping** (liaisons contextuelles) et un **algorithme bidi** : WeasyPrint s'appuie sur Pango/HarfBuzz, ce qui donne un RTL correct sans code de reshaping. C'est le critère décisif pour un projet trilingue.
- Le point faible est l'installation GTK sous Windows (dépendance native) → repli obligatoire : ReportLab avec `arabic-reshaper` + `python-bidi` (shaping manuel, mise en page programmatique), moins beau mais sans dépendance système.
- fpdf2 écarté (LGPL + shaping manuel équivalent à ReportLab sans avantage).
- **La qualité du rendu arabe n'est pas vérifiée** : elle doit être validée visuellement sur un PDF de test avant d'être considérée comme acquise.

---

## 8. Détection de langue

| Option | Adéquation | Apprentissage | RAM | Windows | Licence | **Total** |
|---|---:|---:|---:|---:|---:|---:|
| **Script Unicode + lingua** | 4 | 4 | 4 | 5 | 4 (Apache-2.0) | 4,15 |
| fastText `lid.176` | 5 | 3 | 3 | 3 (wheel) | 4 (MIT) | 4,05 |
| langdetect | 3 | 5 | 5 | 5 | 4 (Apache-2.0) | 4,05 |
| Modèle dédié Darija | – | – | – | – | – | **aucun modèle vérifié** |

**Décision : détection de script (Unicode) → puis modèle statistique pour distinguer `fr`/`en` ; Darija signalée comme non détectable automatiquement.**

Justification :
- L'étape 1 (script) est **déterministe et gratuite** : un texte à majorité de caractères arabes est `ar`-script. Cela élimine l'ambiguïté majeure à coût nul.
- L'étape 2 ne concerne que le latin : `fr` vs `en` (et `es`, `de` éventuels) — lingua est précis sur les textes courts, ce qui compte pour des en-têtes de PDF.
- **Darija (`ary`) : impossible à séparer de l'arabe par script.** Aucun modèle vérifié sur disque. Décision : ne jamais deviner — l'utilisateur peut forcer `ary`, sinon `warnings: ["LANG_ARY_UNDETERMINED"]`.
- fastText reste une alternative si le volume de pages rend lingua trop lent (non mesuré).

---

## 9. Prétraitement linguistique

| Besoin | Choix | Alternative écartée | Raison |
|---|---|---|---|
| Tokenisation / phrases (ar) | `stanza` ou `sentencepiece`-free : regex + règles arabes | NLTK `word_tokenize` (anglais) | NLTK ne gère pas l'arabe |
| Tokenisation (fr/en) | `spaCy` (fr `fr_core_news_sm`, en `en_core_web_sm`) | NLTK | spaCy fournit aussi Matcher/PhraseMatcher/DependencyMatcher exigés par le cours |
| Stemming en | NLTK Porter, Snowball, Lancaster | — | Les 3 sont exigés par le cours, aucune raison d'en retirer |
| Stemming fr | Snowball French | Porter (anglais seulement) | Correction linguistique |
| Stemming ar | **Aucun stemmer standard fiable** → règle : light stemming (préfixes/suffixes) + lemme Stanza | ISRI (non vérifié) | Ne pas prétendre à un stemmer arabe évalué |
| Lemmatisation | Stanza (ar/fr/en) | WordNet (en seulement) | Couverture 3 langues |
| WordNet | NLTK WordNet (en) | — | Exigé par le cours ; ressource externe à télécharger (Non vérifié) |
| Regex / rule-based | `re` + patrons administratifs | — | Aucune dépendance |

---

## 10. Speech

| Besoin | Choix | Justification |
|---|---|---|
| ASR runtime | **faster-whisper** (CTranslate2, int8) sur les poids Whisper-small | Même modèle que la sélection, mais 3-4× plus rapide en CPU et ~2× moins de RAM que `openai-whisper` (ordres de grandeur de la littérature, **non mesurés ici**). Choix de **runtime**, pas de modèle. |
| ASR alternatif | `openai-whisper` (référence), XLS-R fine-tuné (académique) | Comparaison |
| Capture micro | **MediaRecorder du navigateur** → upload WAV/WebM | Évite `sounddevice`/PortAudio sous Windows, et la permission micro est gérée par le navigateur |
| Décodage audio | `ffmpeg` (si WebM) ou `soundfile` (si WAV) | ffmpeg = dépendance native → à détecter au démarrage |
| Lecture audio | Player HTML5 côté UI | Zéro dépendance Python |
| TTS | **XTTS-v2 en mode démo uniquement** (CPML non commercial) ; SpeechT5 (MIT) pour l'anglais | Respect strict des licences |

**Décision structurante :** le TTS est **désactivé par défaut** (`ENABLE_TTS=false`). Il n'est activable qu'en mode académique/démonstration, avec un bandeau explicite « non commercial ». Aucun dataset TTS n'existe : le module ne fait que de l'**inférence zéro-shot**, ce qui n'est pas un entraînement.

---

## 11. Orchestration et files de jobs

| Option | Adéquation | Apprentissage | RAM | Windows | Licence | **Total** |
|---|---:|---:|---:|---:|---:|---:|
| **ThreadPool + SQLite (maison)** | 4 | 4 | 5 | 5 | – | 4,45 |
| Celery + Redis | 5 | 2 | 2 | 2 | 3 (Redis : licence à vérifier selon version) | 3,05 |
| RQ + Redis | 4 | 3 | 3 | 2 | 3 (idem) | 3,15 |
| APScheduler | 3 | 4 | 5 | 5 | 4 | 3,85 |

**Décision : file de jobs persistée en SQLite + `ThreadPoolExecutor` avec sémaphores par classe de modèle.**

Justification :
- Les modèles Python ne sont **pas** picklables de façon fiable et le GPU est absent : un worker distribué (Celery/Redis) apporte de la complexité (broker à maintenir, sérialisation, Windows mal supporté) sans bénéfice.
- Un seul processus, deux pools : `heavy` (1 worker : Whisper, BART, mT5, mBART, bge-m3) et `light` (4 workers : parsing, regex, classification SVM). Les jobs sont des lignes SQLite → survivent à un redémarrage.
- **Limite assumée :** pas de scale-out horizontal. Acceptable pour un usage mono-utilisateur.

---

## 12. Journalisation et observabilité

| Besoin | Choix | Raison |
|---|---|---|
| Logs | `logging` structuré JSON sur fichier + console | Zéro dépendance |
| Traçage des runs | table `runs` + `run_steps` en SQLite | Audit académique |
| Métriques runtime | latence par étape, RAM (`psutil`), taille d'artefact | Mesures **système**, pas des performances de modèle |
| Erreurs | codes typés + `detail` | Exploitation par l'UI |
| Pas de télémétrie sortante | `DO_NOT_TRACK=1`, télémétrie Chroma désactivée | Confidentialité des PDF |

---

## 13. Versions et compatibilité (à figer en phase 07)

| Composant | Version cible | Statut |
|---|---|---|
| Python | 3.12 (mesuré : 3.12.10) | **Mesuré** |
| torch | 2.x CPU (mesuré : 2.15.0+cpu) | **Mesuré** |
| FastAPI / Pydantic | 2.x / 2.x | À figer |
| Streamlit | 1.x | À figer |
| pdfplumber / pypdf | dernières stables (pypdf 7.3.1 présent) | pypdf **mesuré** |
| ChromaDB | 0.5.x+ | À figer |
| Stanza | 1.x | À figer |
| transformers | 4.x | À figer |
| faster-whisper | 1.x | À figer |
| Tesseract | 5.x | À figer |

**Règle :** un `requirements.lock` sera produit en phase 07 ; aucune version n'est affirmée compatible avant installation réelle.

---

## 14. Décisions rejetées — récapitulatif

| Rejeté | Motif principal |
|---|---|
| React / Angular | Coût d'apprentissage et de maintenance disproportionné pour un développeur solo |
| Streamlit seul | Pas d'API testable ni documentée |
| PyMuPDF | AGPL-3.0 |
| ocrmypdf | Dépend de Ghostscript (AGPL) |
| LayoutLMv3 en production | CC-BY-NC-SA-4.0 |
| Entraînement layout sur DocLayNet local | Pas d'annotations de catégories |
| Celery/Redis | Complexité sans bénéfice sur un seul poste |
| PostgreSQL / MongoDB | Surdimensionnés |
| Embeddings uniquement TF-IDF en production | Qualité multilingue insuffisante face aux modèles denses |
| TTS activé par défaut | Licences non commerciales |
