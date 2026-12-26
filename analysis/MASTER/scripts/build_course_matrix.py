# -*- coding: utf-8 -*-
"""MASTER_COURSE_COVERAGE_MATRIX.csv: every technique listed in the mission."""
import os, csv

ROOT = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT"
MASTER = os.path.join(ROOT, "ANALYSIS", "MASTER")

C, P, N, R, V = "COVERED", "PARTIALLY COVERED", "NOT COVERED", "DATASET NOT REQUIRED", "NEEDS VALIDATION"

rows = [
# Chapitre 1
["1. NLP Fundamentals", "Natural Language Understanding (NLU)", "Compréhension du PDF (POS, NER, parsing, classification)", "UD, OpenNER, Arabic News, Multilingual", "ar/fr/en", "Texte annoté", C, "Pas de benchmark NLU unifié"],
["1. NLP Fundamentals", "Natural Language Generation (NLG)", "Résumé, traduction, export PDF", "XSum, CNN/DailyMail, XL-Sum, MultiUN", "ar/fr/en", "Paires texte→texte", P, "Génération évaluable mais pas de corpus de génération de PDF"],
["1. NLP Fundamentals", "Statistical NLP", "Toutes les expériences classiques (n-grams, HMM, CRF)", "Tous les corpus texte", "ar/fr/en", "Texte", C, ""],
["1. NLP Fundamentals", "N-Grams", "Modèles de langue, TF-IDF", "XSum, MultiUN, UD, MIRACL", "ar/fr/en", "Texte brut", C, ""],
["1. NLP Fundamentals", "Hidden Markov Models", "Étiquetage de séquences (POS), alignement", "UD (POS gold)", "ar/fr/en", "Séquences étiquetées", C, ""],
["1. NLP Fundamentals", "Machine Translation", "Traduction du document PDF", "MultiUN (ar-en, ar-fr), FLORES-200", "ar/fr/en", "Paires parallèles", C, "MultiUN local = 2 shards seulement"],
["1. NLP Fundamentals", "Text Summarization", "Résumé du PDF", "XSum, CNN/DailyMail, XL-Sum", "en/ar", "Paires document→résumé", C, "Pas de résumé de documents administratifs/PDF"],
["1. NLP Fundamentals", "Information Extraction", "Extraction d'entités et de champs du PDF", "OpenNER, ANERCorp, AdminSet, FrenchNER", "ar/fr/en", "Texte + étiquettes", C, ""],
["1. NLP Fundamentals", "Phonetics", "Analyse des commandes vocales / ASR", "FLEURS, LibriSpeech, DVOICE (audio)", "ar/darija/fr/en", "Audio", P, "Aucune annotation phonétique; audio seul"],
["1. NLP Fundamentals", "Phonology", "Étude des variantes dialectales", "DVOICE (darija), FLEURS ar_eg", "ar/darija", "Audio + transcription", P, "Pas d'annotation phonologique"],
["1. NLP Fundamentals", "Morphology", "POS, FEATS, lemmatisation", "UD Arabic-PADT (FEATS riches), French-GSD, English-EWT", "ar/fr/en", "Tokens + traits morphologiques", C, ""],
["1. NLP Fundamentals", "Syntax", "Parsing de dépendances", "UD (3 langues)", "ar/fr/en", "Arbres de dépendances", C, "Constituency absente"],
["1. NLP Fundamentals", "Semantics", "Recherche sémantique, similarité", "STS17, MIRACL, WikiMatrix", "ar/fr/en", "Paires/triplets", C, ""],
["1. NLP Fundamentals", "Pragmatics", "Compréhension des documents administratifs réels", "Aucun dataset dédié", "–", "Annotations pragmatiques", V, "Aucune donnée annotée en pragmatique"],
["1. NLP Fundamentals", "Discourse Analysis", "Structure du document, résumé", "XSum/CNN (documents longs)", "en", "Documents + résumés", P, "Pas d'annotations discursives (RST, coref)"],
["1. NLP Fundamentals", "Speech Recognition", "Commande vocale, ASR", "FLEURS, LibriSpeech, DVOICE", "ar/darija/fr/en", "Audio + transcription", C, "arabe égyptien, pas MSA"],
["1. NLP Fundamentals", "Speech Synthesis", "Sortie vocale (TTS)", "Aucun dataset TTS dédié", "–", "Audio + phonèmes/prosodie", N, "ASR ≠ TTS; aucun corpus TTS"],
# Chapitre 2
["2. Preprocessing", "Word Tokenization", "Découpage du texte PDF", "UD CoNLL-U (gold tokens)", "ar/fr/en", "Texte + frontières", C, ""],
["2. Preprocessing", "Sentence Tokenization", "Découpage en phrases", "UD CoNLL-U (gold sentence boundaries)", "ar/fr/en", "Texte + frontières", C, ""],
["2. Preprocessing", "Normalization", "Nettoyage du texte extrait", "Tous les corpus", "ar/fr/en", "Texte", C, ""],
["2. Preprocessing", "Case Folding", "Prétraitement en/fr", "Tous les corpus", "fr/en", "Texte", C, "Sans objet pour l'arabe"],
["2. Preprocessing", "Punctuation Removal", "Prétraitement", "Tous les corpus", "ar/fr/en", "Texte", C, ""],
["2. Preprocessing", "Abbreviation Normalization", "PDF administratifs (M., Dr, etc.)", "AdminSet-NER, GovDocs1 (texte)", "fr/en", "Texte", P, "Pas d'annotations d'abréviations gold"],
["2. Preprocessing", "Number Normalization", "Montants, dates des PDF", "MultiUN, XL-Sum, GovDocs1", "ar/fr/en", "Texte", C, ""],
["2. Preprocessing", "Emoji Processing", "PDF et texte web", "Corpus présents (peu d'emojis)", "ar/fr/en", "Texte", P, "Aucun corpus dédié aux emojis; fréquence non mesurée"],
["2. Preprocessing", "Stopword Removal", "Prétraitement classique", "Aucun dataset requis (règles)", "ar/fr/en", "–", R, "Ressource de listes à fournir"],
["2. Preprocessing", "Porter Stemmer", "Racines anglaises", "Corpus anglais (XSum, EWT, LibriSpeech textes)", "en", "Texte", C, ""],
["2. Preprocessing", "Snowball Stemmer", "Racines multilingues", "Corpus fr/en/ar", "fr/en", "Texte", C, "Pas de stemmer arabe standard évaluable ici"],
["2. Preprocessing", "Lancaster Stemmer", "Racines anglaises", "Corpus anglais", "en", "Texte", C, ""],
["2. Preprocessing", "Lemmatization", "Lemmes POS", "UD (gold lemmas)", "ar/fr/en", "Tokens + lemmes", C, ""],
["2. Preprocessing", "WordNet Lemmatizer", "Lemmatisation en", "Corpus anglais + WordNet", "en", "Texte + WordNet", C, "WordNet lui-même non présent sur disque"],
["2. Linguistic Analysis", "POS Tagging", "Étiquetage grammatical du PDF", "UD Arabic-PADT, English-EWT, French-GSD", "ar/fr/en", "Tokens + UPOS/XPOS", C, ""],
["2. Linguistic Analysis", "Named Entity Recognition", "Extraction d'entités du PDF", "OpenNER, ANERCorp, AdminSet, FrenchNER", "ar/fr/en", "Tokens + BIO", C, "Pas d'anglais NER natif abondant"],
["2. Linguistic Analysis", "Rule-based Matching", "Patterns administratifs (dates, montants)", "Aucun dataset requis", "ar/fr/en", "–", R, "Patterns à écrire"],
["2. Linguistic Analysis", "spaCy Matcher", "Patterns token-level", "Aucun dataset requis", "ar/fr/en", "–", R, "spaCy arabe limité"],
["2. Linguistic Analysis", "PhraseMatcher", "Expressions administratives", "Aucun dataset requis", "ar/fr/en", "–", R, ""],
["2. Linguistic Analysis", "DependencyMatcher", "Patterns syntaxiques", "UD (arbres gold)", "ar/fr/en", "Arbres de dépendances", C, ""],
["2. Linguistic Analysis", "Dependency Parsing", "Structure syntaxique du PDF", "UD (3 langues)", "ar/fr/en", "Arbres de dépendances", C, ""],
["2. Linguistic Analysis", "Constituency Parsing", "Groupes syntaxiques", "Aucun treebank de constituency", "–", "Arbres syntagmatiques", N, "Lacune: aucun corpus disponible"],
# Chapitre 3
["3. Text Representation", "One-Hot Encoding", "Représentation de base", "Tout texte", "ar/fr/en", "Texte", R, "Pas de dataset spécifique"],
["3. Text Representation", "Bag of Words", "Classification de documents", "Arabic News, Multilingual", "ar/fr/en", "Texte", C, ""],
["3. Text Representation", "Unigram", "Modèles de langue", "Tous les corpus texte", "ar/fr/en", "Texte", C, ""],
["3. Text Representation", "Bigram", "Modèles de langue", "Tous les corpus texte", "ar/fr/en", "Texte", C, ""],
["3. Text Representation", "Trigram", "Modèles de langue", "Tous les corpus texte", "ar/fr/en", "Texte", C, ""],
["3. Text Representation", "N-Grams", "TF-IDF de n-grams", "Tous les corpus texte", "ar/fr/en", "Texte", C, ""],
["3. Text Representation", "TF-IDF", "Classifieur de base", "Arabic News, Multilingual", "ar/fr/en", "Texte", C, ""],
["3. Text Representation", "Word2Vec", "Embeddings de mots", "MIRACL positives, WikiMatrix, UD forms", "ar/fr/en", "Texte brut", C, ""],
["3. Text Representation", "CBOW", "Word2Vec", "Mêmes corpus", "ar/fr/en", "Texte brut", C, ""],
["3. Text Representation", "Skip-Gram", "Word2Vec", "Mêmes corpus", "ar/fr/en", "Texte brut", C, ""],
["3. Text Representation", "Negative Sampling", "Word2Vec", "MIRACL (colonne negative)", "ar/fr/en", "Triplets", C, ""],
["3. Text Representation", "Hierarchical Softmax", "Word2Vec", "Tous les corpus texte", "ar/fr/en", "Texte brut", C, ""],
["3. Text Representation", "GloVe", "Embeddings de mots", "Corpus texte brut", "ar/fr/en", "Texte brut", C, "Taille du corpus brut à évaluer"],
["3. Text Representation", "FastText", "Embeddings de mots", "Corpus texte brut", "ar/fr/en", "Texte brut", C, ""],
["3. Text Representation", "Cosine Similarity", "Recherche sémantique", "STS17 (scores)", "ar/fr/en", "Paires + scores", C, ""],
# ML
["ML", "Rule-based NLP", "Extraction de champs administratifs", "Aucun dataset requis", "ar/fr/en", "–", R, ""],
["ML", "Regex", "Dates, montants, numéros", "Aucun dataset requis", "ar/fr/en", "–", R, ""],
["ML", "N-Gram Language Models", "Détection de langue, génération", "Tous les corpus texte", "ar/fr/en", "Texte", C, ""],
["ML", "Hidden Markov Models", "POS tagging", "UD POS gold", "ar/fr/en", "Séquences", C, ""],
["ML", "Conditional Random Fields", "NER, POS", "OpenNER, UD", "ar/fr/en", "Séquences étiquetées", C, ""],
["ML", "TF-IDF", "Classification", "Arabic News, Multilingual", "ar/fr/en", "Texte", C, ""],
["ML", "Cosine Similarity", "Retrieval", "STS17, MIRACL", "ar/fr/en", "Paires/triplets", C, ""],
["ML", "Classification Models", "Classification de documents", "Arabic News (4 classes), Multilingual (25+ champs)", "ar/fr", "Texte + labels", C, "Pas de classes administratives (facture/contrat)"],
["ML", "Sequence Labeling", "POS/NER", "UD, OpenNER", "ar/fr/en", "Séquences", C, ""],
# Chapitre 4
["4. Deep Learning", "CNN", "Classification de texte", "Arabic News, Multilingual", "ar/fr/en", "Texte + labels", C, ""],
["4. Deep Learning", "RNN", "Séquences NLP", "UD, NER, translation", "ar/fr/en", "Séquences", C, ""],
["4. Deep Learning", "LSTM", "POS/NER/résumé", "UD, OpenNER, XSum", "ar/fr/en", "Séquences", C, ""],
["4. Deep Learning", "GRU", "Variante LSTM", "UD, OpenNER", "ar/fr/en", "Séquences", C, ""],
["4. Deep Learning", "Seq2Seq", "Traduction, résumé", "MultiUN, XSum, XL-Sum", "ar/fr/en", "Paires texte→texte", C, ""],
["4. Deep Learning", "Encoder-Decoder", "Traduction, résumé", "MultiUN, XSum, XL-Sum", "ar/fr/en", "Paires", C, ""],
["4. Deep Learning", "Attention", "Traduction, résumé", "MultiUN, XSum, XL-Sum", "ar/fr/en", "Paires", C, ""],
["4. Deep Learning", "Bi-LSTM", "POS/NER", "UD, OpenNER", "ar/fr/en", "Séquences", C, ""],
["4. Deep Learning", "CRF", "Couche de sortie séquence", "UD, OpenNER", "ar/fr/en", "Séquences", C, ""],
["4. Deep Learning", "Bi-LSTM-CRF", "POS/NER", "UD, OpenNER", "ar/fr/en", "Séquences", C, ""],
["4. Deep Learning", "Transformers", "Fine-tuning NLP", "Tous les datasets supervisés", "ar/fr/en", "Texte", P, "Poids pré-entraînés non fournis avec les datasets"],
["4. Deep Learning", "CNN + LSTM", "Classification/séquences", "Arabic News, UD", "ar/fr/en", "Texte", C, ""],
["4. Transformers", "BERT", "Fine-tuning compréhension", "UD, NER, classification", "ar/fr/en", "Texte", P, "Nécessite un modèle pré-entraîné externe"],
["4. Transformers", "GPT", "Génération/résumé", "XSum, XL-Sum, MultiUN", "ar/fr/en", "Paires", P, "Ne pas pré-entraîner de zéro avec ces volumes"],
["4. Transformers", "T5", "Traduction/résumé", "MultiUN, XSum, XL-Sum", "ar/fr/en", "Paires", P, "Nécessite un modèle pré-entraîné"],
["4. Components", "Embedding Layer", "Toutes les architectures neuronales", "Tous les corpus", "ar/fr/en", "Tokens", C, ""],
["4. Components", "Convolution", "CNN texte", "Arabic News, Multilingual", "ar/fr/en", "Texte", C, ""],
["4. Components", "Feature Maps", "CNN texte", "Arabic News, Multilingual", "ar/fr/en", "Texte", C, ""],
["4. Components", "Max Pooling", "CNN texte", "Arabic News, Multilingual", "ar/fr/en", "Texte", C, ""],
["4. Components", "Dropout", "Régularisation", "Tous", "ar/fr/en", "–", R, "Hyperparamètre, pas de données"],
["4. Components", "Dense Layers", "Toutes les architectures", "Tous", "ar/fr/en", "–", R, ""],
["4. Components", "Softmax", "Classification multi-classes", "Arabic News, Multilingual, POS", "ar/fr/en", "Labels", C, ""],
["4. Components", "Sigmoid", "Classification multi-label", "Silent Witness (absent), Multilingual secondaires", "ar/fr", "Labels", P, "Pas de dataset multi-label pur présent"],
]

with open(os.path.join(MASTER, "MASTER_COURSE_COVERAGE_MATRIX.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["Chapitre", "Technique / Modèle", "Fonction du projet", "Dataset disponible", "Langue", "Type de données requis", "Suffisant ?", "Limites"])
    w.writerows(rows)
print("WROTE MASTER_COURSE_COVERAGE_MATRIX.csv rows=", len(rows))
import collections
print(collections.Counter(r[6] for r in rows))
