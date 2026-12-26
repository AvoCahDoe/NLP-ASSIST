# Phase 4 — Interface et API

**But :** une interface qui suit le cours, et une API qui dit la vérité.

## 4.1 Streamlit

Passer de 10 onglets à 5 :

| Onglet | Contenu |
|---|---|
| **Document** | Importer un PDF ou coller un texte. Ce texte sert dans tous les autres onglets |
| **Chapitre 2 — Prétraitement** | Tokens, normalisation, stemming, POS, NER, matchers, syntaxe |
| **Chapitre 3 — Représentation** | BoW, N-grams, TF-IDF, Word2Vec, GloVe, FastText, similarité |
| **Chapitre 4 — Deep Learning** | CNN, RNN / LSTM / GRU, Bi-LSTM-CRF, génération, Seq2Seq |
| **Bonus** | Classification, résumé, traduction, OCR, et les modules gelés s'ils sont installés |

- [ ] Réutiliser les fonctions `_section_*` existantes au lieu de les réécrire.
- [ ] Placer les nouveaux onglets dans des fichiers séparés : `streamlit_app.py` fait déjà plus de 1 900 lignes.
- [ ] Dans chaque section : une phrase d'explication, un exemple prérempli, un bouton, le résultat.
- [ ] Modèle absent : afficher « modèle non installé » et comment l'installer. Jamais de faux résultat.
- [ ] Déplacer les écrans techniques (licences, ressources, graphe) dans un volet « Technique » fermé par défaut.

## 4.2 API FastAPI

L'API existe et n'est pas au programme. On corrige seulement ce qui est faux :

- [ ] **`/layout`** renvoie toujours `real_inference: False` et `engine: "pdfplumber_heuristics"`, même avec Docling ou Table Transformer. Renvoyer le moteur réellement utilisé (`api/documents.py`).
- [ ] **`OcrRequest`** n'a pas de champ `engine`, alors que Streamlit propose un choix de moteur. L'ajouter, avec Tesseract par défaut.
- [ ] **`LayoutRequest` et `ProcessRequest`** n'acceptent pas PyMuPDF. L'ajouter seulement si le pipeline le gère déjà ; sinon, le noter comme limite.
- [ ] Une seule nouvelle route au maximum, par exemple `/api/course/vectorize` pour BoW et TF-IDF. Pas de route pour chaque notion.

Streamlit et l'API appellent les mêmes services Python : aucune logique copiée dans l'interface.

## 4.3 Fonctions annoncées mais absentes

- [ ] **Export PDF :** `PDF_EXPORT` est déclaré dans `configs/tasks.yaml`. Vérifier s'il y a une implémentation ; sinon le retirer. Bonus possible : un rapport simple avec `reportlab`, déjà dans les dépendances.
- [ ] **Question Answering :** rien trouvé dans `src/` ni `configs/tasks.yaml`. Vérifier la documentation et retirer toute mention.

## Terminé quand

- [ ] On peut suivre le cours dans l'ordre, onglet par onglet, avec un seul PDF.
- [ ] Aucun bouton ne provoque d'erreur technique affichée à l'écran.
- [ ] Les informations de l'API correspondent au moteur utilisé.
