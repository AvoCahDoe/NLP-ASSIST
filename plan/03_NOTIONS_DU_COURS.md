# Phase 3 — Notions du cours

**But :** pouvoir montrer chaque notion du cours sur un texte ou un PDF. C'est la phase qui compte le plus.

Règle : utiliser les mêmes outils que le prof (NLTK, spaCy, Stanza, scikit-learn, Gensim, NumPy, Keras). Code court et lisible, dans un nouveau dossier `src/pdf_nlp_assistant/course/`, avec un fichier par notion.

## 3.1 Chapitre 2 — Prétraitement

Presque tout existe dans `m04` à `m08`. Il faut surtout le montrer clairement.

- [ ] **Pipeline étape par étape :** texte brut → minuscules → ponctuation → tokens → stopwords → stem / lemme, avec le résultat de chaque étape.
- [ ] **Tokenisation :** NLTK et spaCy côte à côte, sur la phrase du cours « A 5km NYC cab ride costs $10.30 ».
- [ ] **Nombres :** ajouter le masquage `<NUM>`. **Abréviations :** vérifier U.S.A. → USA, Dr. → Doctor.
- [ ] **Stemming ou lemmatisation :** tableau Porter / Snowball / Lancaster / WordNet.
- [ ] **POS :** étiquettes et comptage par catégorie.
- [ ] **NER :** entités surlignées en couleur.
- [ ] **Matchers :** `Matcher`, `PhraseMatcher`, `DependencyMatcher`, un exemple chacun, dont l'exemple arabe du cours (كتب).
- [ ] **Syntaxe :** arbre de dépendances et arbre de constituants de « Marie mange une pomme ». Pour les constituants, une petite grammaire `nltk.CFG` suffit.

Modèles : `en_core_web_sm`, `fr_core_news_sm`, Stanza (ar, fr, en).

Attention : le cours charge `ar_core_news_sm`, mais spaCy ne fournit pas, à notre connaissance, de modèle arabe officiel de ce nom. Utiliser `spacy.blank("ar")` pour les tokens et Stanza pour le reste.

## 3.2 Chapitre 3 — Représentation du texte

Utiliser partout le petit corpus du cours (« Je mange une pomme rouge »...), puis le texte du PDF.

- [ ] **Bag-of-Words :** à la main, puis avec `CountVectorizer`. Afficher la matrice.
- [ ] **N-grams :** `ngram_range=(1, 2)`.
- [ ] **TF-IDF :** à la main, puis avec `TfidfVectorizer`. Afficher les mots les plus importants du PDF.
- [ ] **Word2Vec :** Gensim, CBOW (`sg=0`) et Skip-gram (`sg=1`). Garder l'expérience arabe existante en PyTorch comme complément.
- [ ] **GloVe :** version NumPy du cours : matrice de co-occurrence, puis descente de gradient.
- [ ] **FastText :** Gensim, avec un mot jamais vu (« traitements ») pour montrer la différence avec Word2Vec.
- [ ] **Similarité :** cosinus entre mots, puis entre phrases par moyenne des vecteurs.

Points à savoir expliquer :
- Les exemples du cours mélangent log base 10 et log népérien. Indiquer la base utilisée.
- `TfidfVectorizer` lisse l'IDF et normalise les vecteurs : ses valeurs diffèrent du calcul à la main.
- Avec 5 phrases, les similarités Word2Vec, GloVe et FastText n'ont pas de vrai sens. C'est une démonstration du mécanisme.

## 3.3 Chapitre 4 — Deep Learning

Petits modèles, entraînés sur CPU, une seule fois, puis sauvegardés.

| Modèle | Données | Architecture |
|---|---|---|
| CNN sentiment | IMDB | Embedding → Conv1D (tailles 2, 3, 4) → max pooling → Dense |
| SimpleRNN, LSTM, GRU sentiment | IMDB | Embedding → RNN → Dropout → Dense (sigmoïde) |
| Bi-LSTM-CRF NER | OpenNER anglais | Embedding → Bi-LSTM → scores → CRF |
| Génération de texte | Petit corpus libre de droits | Embedding → LSTM → softmax |
| Seq2Seq | Quelques milliers de phrases courtes en → fr | Encodeur LSTM → contexte → décodeur LSTM |

Ordre conseillé :

1. [ ] **LSTM corrigé** (phase 2), avec SimpleRNN et GRU.
2. [ ] **CNN**, sur les mêmes données : cela donne un tableau comparatif des quatre modèles.
3. [ ] **Bi-LSTM**, puis ajout du **CRF**. Montrer une suite impossible (`O I-LOC`) corrigée par le CRF.
4. [ ] **Génération de texte**, version courte.
5. [ ] **Seq2Seq**, version jouet. Les résultats seront faibles : le dire et l'expliquer par le vecteur de contexte unique, comme dans le cours.

Avant chaque entraînement : tester sur un petit échantillon, mesurer la durée d'une époque, annoncer le temps total et **attendre l'accord**.

Enregistrer pour chaque modèle : seed, taille du vocabulaire, longueur maximale, époques, score de test.

## 3.4 Bonus (si le cœur est fini)

- [ ] Traduction avec un seul modèle pré-entraîné, par exemple `Helsinki-NLP/opus-mt-en-fr` (0,3 Go), à comparer au Seq2Seq jouet. Il faudra l'ajouter au service, qui ne connaît que M2M100 et NLLB.
- [ ] Résumé extractif TF-IDF : il existe déjà et réutilise le chapitre 3.

## Terminé quand

- [ ] Chaque notion du tableau de couverture a une démonstration qui fonctionne.
- [ ] Les exercices du cours (BoW, bigrammes, TF-IDF, Word2Vec, GloVe) donnent un résultat vérifiable.
- [ ] Chaque membre du groupe sait expliquer le code qu'il présente.
