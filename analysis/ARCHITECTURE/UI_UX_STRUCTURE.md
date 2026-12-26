# UI_UX_STRUCTURE
## PDF NLP Assistant — structure de l'interface (18 sections)

**Date :** 12/12/2026 — **Phase :** 06 (conception, aucun écran implémenté)
**Techno :** Streamlit (multipage) parlant à l'API FastAPI. Aucun accès direct à la base ni aux fichiers.

---

## 1. Principes d'interface

| # | Principe | Traduction concrète |
|---|---|---|
| U1 | **Le document est le contexte central** | Un sélecteur de document persistant en haut de chaque page |
| U2 | **L'utilisateur choisit les tâches** | Cases à cocher + bouton « Lancer la sélection » ; rien n'est calculé implicitement |
| U3 | **Toujours montrer la provenance** | Chaque résultat affiche le modèle, sa version, le device et les avertissements |
| U4 | **Ne jamais afficher une métrique non mesurée** | Score absent ⇒ « Non mesuré » explicite, jamais 0 |
| U5 | **Le RTL est un état de premier ordre** | Bascule `dir=auto/ltr/rtl` par panneau, testée sur l'arabe |
| U6 | **La page est la référence spatiale** | Tout résultat textuel est cliquable → saut à la page + surlignage |
| U7 | **Dégradation visible** | Bandeau orange si modèle absent / licence bloquée / résultat partiel |
| U8 | **Interface simple d'abord** | Les options avancées sont repliées (`expander`) |

---

## 2. Navigation

```
Sidebar
├── 📄 Documents            (liste, upload, suppression)
├── 🔍 Traitement           (sélection des tâches + progression)
├── 📑 Aperçu du document
├── 🧾 Extraction / OCR
├── 🧱 Structure (layout)
├── 🧹 Prétraitement
├── 🏷️ NER
├── 🔤 POS
├── 🌳 Parsing (dépendances / constituants)
├── 🗂️ Classification
├── 🧠 Embeddings
├── 🔎 Recherche sémantique
├── 📝 Résumé
├── 🌍 Traduction
├── 🎙️ Speech (ASR / TTS)
├── ⚖️ Comparaison de modèles
├── 📤 Export
└── ⚙️ Paramètres
```

Chaque page suit la même structure en 4 zones : **contexte** (document + langue) → **paramètres** → **action** → **résultats**.

---

## 3. Section 1 — Dashboard

| Élément | Contenu |
|---|---|
| Cartes d'état | Documents, pages traitées, jobs en cours, espace disque, RAM libre |
| Santé système | Badges : Tesseract, ffmpeg, GTK, SQLite, Chroma, poids de modèles (`/health/ready`) |
| Derniers documents | table (nom, pages, langue, date, tâches faites) |
| Derniers jobs | statut + durée + lien |
| Alertes | licence non vérifiée, modèle absent, PDF chiffrés rencontrés |

But : savoir en 5 secondes si l'environnement est utilisable.

---

## 4. Section 2 — Upload PDF

| Composant | Détail |
|---|---|
| Zone de dépôt | `st.file_uploader`, multi-fichiers (traité un par un) |
| Options | OCR auto/forcé/jamais, langue déclarée (auto/ar/fr/en), autoriser contenu actif (case rouge) |
| Validation visuelle | taille, pages, chiffrement, contenu actif → avant l'envoi |
| Après upload | carte document : `doc_id` court, hash, pages, bouton « Ouvrir » |
| Erreurs | message clair + code (`PDF_ENCRYPTED`, `PDF_TOO_LARGE`…) |

---

## 5. Section 3 — Document Preview

| Composant | Détail |
|---|---|
| Viewer | PDF natif du navigateur dans une iframe (`GET /documents/{id}/file`) |
| Navigation | saut à la page demandée par un autre module (`?page=7`) |
| Calques | superposition SVG des bbox (blocs, entités, résultats de recherche) |
| Panneau latéral | métadonnées, langue détectée, avertissements |
| Contrôles | zoom, `dir` (ltr/rtl/auto), afficher/masquer les calques |

**Pourquoi le viewer natif** : zéro dépendance de rendu Python (pas de PyMuPDF AGPL, pas de génération d'images), navigation et zoom gratuits, et le navigateur gère déjà le RTL.

---

## 6. Section 4 — Text Extraction

| Composant | Détail |
|---|---|
| Onglets | « Texte par page » / « Texte complet » / « Tableaux » |
| Affichage | `st.text_area` ou `st.dataframe` (page, chars, source native/ocr) |
| Indicateurs | pages avec texte, pages OCR, pages chiffrées, `conf` moyenne OCR |
| Actions | copier, télécharger JSON, relancer avec OCR forcé |
| Erreur typique | `NO_TEXT_LAYER` → bouton « Lancer l'OCR » |

---

## 7. Section 5 — OCR

| Composant | Détail |
|---|---|
| Sélecteur de pages | plage + cases |
| Options | DPI (150/300), PSM, langue (`ara`, `fra`, `eng`, combinaisons) |
| Comparaison | texte natif vs texte OCR côte à côte (mise en évidence des différences) |
| Qualité | histogramme des `conf` par mot ; **CER affiché « Non mesurable — aucune vérité terrain »** |
| Alerte | bandeau si pack de langue absent |

---

## 8. Section 6 — Structure (Layout)

| Composant | Détail |
|---|---|
| Moteur | `auto` / `docling` / `heuristique` |
| Vue | liste des blocs typés (titre, paragraphe, table, figure, en-tête, pied, liste) avec bbox |
| Ordre de lecture | numérotation visible sur la page |
| Tables | aperçu structuré (lignes × colonnes) |
| Avertissement | « Aucune annotation de layout locale : pas de mAP calculable » |
| Repli | badge si heuristique utilisée à la place de Docling |

---

## 9. Section 7 — Prétraitement

| Composant | Détail |
|---|---|
| Options | normalisation, diacritiques, casse, ponctuation, stopwords, stemming (aucun/Porter/Snowball/Lancaster), lemmatisation |
| Aperçu triple | `raw` / `normalized` / `model_input` côte à côte |
| Trace | table des transformations (chars avant/après, `span_map`) |
| Garde-fou | si `span_map_available=false` → bandeau « surlignage désactivé pour ce run » |
| Réinitialisation | bouton « revenir au texte brut » |

---

## 10. Section 8 — NER

| Composant | Détail |
|---|---|
| Modèle | auto / CAMeLBERT (ar) / CamemBERT (fr) / XLM-R (multi) |
| Filtres | type d'entité, score minimum, page |
| Résultats | table (texte, type, page, offsets) + surlignage coloré sur le PDF |
| Statistiques | comptage par type, densité par page |
| Export | CSV/JSON |
| Alerte | « anglais : données modérées (229 676 tokens OpenNER) » |

---

## 11. Section 9 — POS Tagging

| Composant | Détail |
|---|---|
| Modèle | Stanza (défaut) / XLM-R token classification |
| Jeu d'étiquettes | UPOS / XPOS / les deux |
| Affichage | tokens colorés par catégorie, tableau `token/UPOS/XPOS/FEATS/lemme` |
| Indicateur | `xpos_available` (faux en français : 100 % `_`) |
| Phrase | navigation phrase par phrase |

---

## 12. Section 10 — Parsing

Deux onglets **distincts**, jamais fusionnés :

| Onglet | Contenu |
|---|---|
| **Dépendances** | arbre (rendu SVG ou liste indentée), arcs `head→deprel`, indicateurs `cycles=0`, `single_root=true` |
| **Constituants** | si indisponible : carte explicative « Aucun treebank syntagmatique local ; Benepar = anglais, licence non vérifiée » + bouton désactivé |

Afficher un onglet « Constituants » vide mais **expliqué** est un choix pédagogique : la lacune est documentée dans l'outil, pas cachée.

---

## 13. Section 11 — Classification

| Composant | Détail |
|---|---|
| Taxonomie | `doc_type` / `doc_domain` / `topic` |
| Modèle | SVM (CPU) / XLM-R / modèle par langue |
| Résultats | classe principale + barres de score top-k |
| Transparence | `calibration: none` → « scores non calibrés » |
| Explication | pour le SVM : mots les plus contributifs |
| Alerte | « pas d'exemples facture/contrat vérifiés localement » |

---

## 14. Section 12 — Embeddings

| Composant | Détail |
|---|---|
| Modèle | MiniLM (CPU) / bge-m3 / e5 / LaBSE |
| Paramètres | taille de chunk, chevauchement |
| Résultat | nombre de chunks, dimension, temps, taille d'index |
| Avertissement | changer de modèle invalide l'index → confirmation explicite obligatoire |
| Visualisation | projection 2D optionnelle (UMAP non installé → désactivée) |

---

## 15. Section 13 — Recherche sémantique

| Composant | Détail |
|---|---|
| Barre de requête | texte libre, `top_k` (1-50), mode dense/hybride |
| Résultats | cartes : extrait, page, score, bouton « voir sur la page » |
| Surlignage | bbox du chunk sur le viewer |
| Historique | requêtes de la session |
| Vide | « Index non construit » + bouton « Créer l'index » |

---

## 16. Section 14 — Résumé

| Composant | Détail |
|---|---|
| Méthode | extractif / abstractif / les deux |
| Paramètres | ratio (5-40 %), longueur max |
| Résultat | résumé + ratio de compression + liste des segments sources avec pages |
| Comparaison | extractif vs abstractif côte à côte |
| Alerte | « corpus d'entraînement = actualités, pas PDF administratifs » ; `fr` abstractif = zéro-shot non validé |
| Métrique | ROUGE **uniquement si un résumé de référence est fourni par l'utilisateur** ; sinon « Non mesuré » |

---

## 17. Section 15 — Traduction

| Composant | Détail |
|---|---|
| Sélecteurs | source (auto/ar/fr/en), cible |
| Modèle | auto / NLLB / mBART / opus-mt |
| Mode | préserver la mise en page (bloc par bloc) |
| Affichage | deux colonnes source/traduit, alignées par page |
| Alertes | `LICENCE_BLOCKED`, anomalies de longueur, direction fr↔en non validée |
| Export | PDF bilingue possible (section Export) |

---

## 18. Section 16 — Speech

Deux onglets séparés, jamais confondus :

| Onglet | Contenu |
|---|---|
| **ASR (Speech-to-Text)** | bouton d'enregistrement (MediaRecorder), upload audio, langue, transcription + timestamps, bouton « envoyer au NLP » |
| **TTS (Text-to-Speech)** | zone de texte, langue, voix ; **désactivé par défaut** avec bandeau « non commercial (CPML) » ; lecteur HTML5 |

Bandeau permanent : « ASR ≠ TTS. Le TTS n'a fait l'objet d'aucun entraînement ».
Avertissement Darija : « support Whisper/MMS non vérifié ».

---

## 19. Section 17 — Comparaison de modèles

| Composant | Détail |
|---|---|
| But | comparer 2-3 modèles sur **le même document** (académique vs production) |
| Sélection | deux modèles + une tâche |
| Affichage | side-by-side : sortie, temps, RAM, warnings, licence |
| Métriques | uniquement si une référence existe (ex. traduction avec référence fournie) ; sinon latence et taille seulement |
| Interdiction | aucun classement automatique basé sur un score non mesuré |

---

## 20. Section 18 — Export

| Composant | Détail |
|---|---|
| Format | PDF / DOCX / Markdown / JSON |
| Sections | cases à cocher (extraction, résumé, traduction, NER, classification, POS, parsing, recherche, ASR) |
| Options | inclure les bbox, inclure les avertissements, inclure les fiches modèles |
| Aperçu | rendu HTML avant génération |
| Contrôle RTL | badge « contrôle arabe : OK / échec » après génération |
| Téléchargement | bouton natif Streamlit |

---

## 21. Section 19 — Paramètres

| Groupe | Réglages |
|---|---|
| Licence | `LICENSE_MODE` academic/commercial (impact immédiat sur les modèles proposés) |
| Modèles | télécharger/libérer, voir l'empreinte RAM estimée, `weight_status` |
| Ressources | seuil de RAM libre, concurrence, timeout, taille max PDF |
| Données | TTL, purge manuelle, export de la base |
| Interface | langue de l'UI (fr/en), thème, `dir` par défaut |
| Avancé | activer TTS, activer PyMuPDF (AGPL), moteur de layout |

Chaque réglage sensible affiche sa conséquence (« activer PyMuPDF change la licence du projet »).

---

## 22. États et messages (composants transverses)

| État | Composant | Message type |
|---|---|---|
| Chargement | spinner + étape courante | « M02 extraction — page 34/120 » |
| Succès partiel | bandeau orange | « 3 pages chiffrées ignorées » |
| Échec | carte rouge + code | « `MODEL_NOT_AVAILABLE` : poids mBERT absents » |
| Bloqué licence | carte grise + lien | « NLLB est non commercial ; passez en mode académique » |
| Vide | illustration + action | « Aucun index — créez-le » |
| Non mesuré | texte neutre | « Non mesuré » (jamais « 0 ») |

---

## 23. Accessibilité et internationalisation

- Contraste conforme, navigation clavier sur les contrôles Streamlit natifs.
- `lang` et `dir` explicites par panneau ; police avec couverture arabe (Noto Naskh/Sans) pour les zones HTML custom.
- Aucune information portée par la couleur seule (les types d'entités ont aussi un libellé).
- Textes d'interface en français par défaut, anglais en option ; le contenu traité reste dans sa langue.

---

## 24. Ce que l'UI ne fait pas

- Elle n'expose pas d'écran d'entraînement (les expériences académiques vivent dans des notebooks).
- Elle n'affiche pas de score de performance non calculé.
- Elle ne propose pas de modèle dont la licence est incompatible avec le mode courant.
- Elle n'envoie aucun document vers un service externe.
