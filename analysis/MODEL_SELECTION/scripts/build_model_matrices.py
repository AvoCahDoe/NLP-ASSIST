# -*- coding: utf-8 -*-
"""Build the 4 CSV matrices of PHASE 05 - MODEL SELECTION (UTF-8 BOM, ';').

Only verified facts are written as facts; everything else is 'Non verifie'.
Parameter-derived sizes use the formula: bytes = params x 4 (fp32) or x 2 (fp16).
"""
import os, csv

MASTER = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\ANALYSIS\MODEL_SELECTION"

HEAD1 = ["Domaine", "Task", "Modele", "Type", "Architecture", "Langues", "Dataset_compatible",
         "Parametres", "Taille", "RAM_VRAM", "Licence", "Metriques", "Role", "Priorite", "Score_10"]

M = []
def m(*r): M.append(list(r))

# ---------------- SUMMARIZATION
m("Summarization", "Summarization", "TF-IDF extractif", "Academic baseline", "Extractif statistique", "en/ar",
  "XSum, CNN/DailyMail, XL-Sum", "0", "negligeable", "CPU < 2 Go RAM", "Algorithmique (scikit-learn)",
  "ROUGE-1/2/L, compression", "1 Academic Experiment", "P1", "7,0 provisoire")
m("Summarization", "Summarization", "TextRank", "Academic baseline", "Graphe de similarite", "en/ar",
  "XSum, CNN/DailyMail, XL-Sum", "0", "negligeable", "CPU < 2 Go RAM", "Algorithmique",
  "ROUGE-1/2/L, compression", "1 Academic Experiment", "P1", "7,0 provisoire")
m("Summarization", "Summarization", "LSA", "Academic baseline", "Decomposition matricielle", "en/ar",
  "XSum, CNN/DailyMail, XL-Sum", "0", "negligeable", "CPU < 4 Go RAM", "Algorithmique",
  "ROUGE-1/2/L, compression", "1 Academic Experiment", "P2", "6,5 provisoire")
m("Summarization", "Summarization", "LSTM Seq2Seq", "Academic DL", "RNN encodeur-decodeur", "en/ar",
  "XSum, XL-Sum", "~5-20M", "~0,1 Go fp32 (est.)", "CPU: 2-4 Go RAM; GPU: 2-4 Go VRAM", "Implementation du projet",
  "ROUGE-1/2/L, BERTScore", "1 Academic Experiment", "P1", "6,5 provisoire")
m("Summarization", "Summarization", "Seq2Seq + Attention", "Academic DL", "RNN + attention", "en/ar",
  "XSum, XL-Sum", "~10-30M", "~0,2 Go fp32 (est.)", "CPU: 4 Go RAM; GPU: 4 Go VRAM", "Implementation du projet",
  "ROUGE-1/2/L, BERTScore", "1 Academic Experiment", "P1", "7,0 provisoire")
m("Summarization", "Summarization", "Transformer from scratch (small)", "Academic DL", "Transformer encodeur-decodeur", "en/ar",
  "XSum, XL-Sum", "~5-30M", "~0,2 Go fp32 (est.)", "CPU: 4-8 Go RAM; GPU: 4-6 Go VRAM", "Implementation du projet",
  "ROUGE-1/2/L", "1 Academic Experiment", "P2", "6,5 provisoire")
m("Summarization", "Summarization", "facebook/bart-large-cnn", "Pretrained", "BART (encoder-decoder)", "en",
  "XSum, CNN/DailyMail (EN seulement)", "~400M (verifie)", "~1,6 Go fp32 / 0,8 Go fp16 (calcul)", "CPU: 3-5 Go RAM; GPU: 2-3 Go VRAM", "MIT (verifie)",
  "ROUGE-1/2/L, BERTScore, faithfulness", "4 Production Candidate", "P1", "8,0 provisoire")
m("Summarization", "Summarization", "google/mt5-small", "Pretrained", "T5 encoder-decoder", "multilingue (dont ar/fr/en)",
  "XSum, XL-Sum (fine-tuning)", "300M (verifie)", "~1,2 Go fp32 / 0,6 Go fp16 (calcul)", "CPU: 3-4 Go RAM; GPU: 2-3 Go VRAM", "Apache-2.0 (verifie)",
  "ROUGE-1/2/L, BERTScore", "3 Pretrained Model", "P1", "7,5 provisoire")
m("Summarization", "Summarization", "google/mt5-base", "Pretrained", "T5 encoder-decoder", "multilingue (dont ar/fr/en)",
  "XSum, XL-Sum (fine-tuning)", "~580M (Non verifie)", "~2,3 Go fp32 / 1,2 Go fp16 (calcul)", "CPU: 5-7 Go RAM; GPU: 4-6 Go VRAM", "Apache-2.0 (verifie pour mT5)",
  "ROUGE-1/2/L, BERTScore", "3 Pretrained Model", "P1", "7,8 provisoire")
m("Summarization", "Summarization", "facebook/mbart-large-50-many-to-many-mmt", "Pretrained", "mBART encoder-decoder", "50 langues (ar_AR, fr_XX, en_XX)",
  "XL-Sum, MultiUN", "~611M (Non verifie)", "~2,4 Go fp32 / 1,2 Go fp16 (calcul)", "CPU: 6-8 Go RAM; GPU: 4-6 Go VRAM", "Non verifie",
  "ROUGE-1/2/L, BLEU", "3 Pretrained Model", "P2", "7,3 provisoire")

# ---------------- TRANSLATION
m("Translation", "Translation", "Seq2Seq LSTM", "Academic DL", "RNN encodeur-decodeur", "ar/fr/en",
  "MultiUN", "~5-20M", "~0,1 Go fp32 (est.)", "CPU: 2-4 Go RAM; GPU: 2-4 Go VRAM", "Implementation du projet",
  "BLEU, chrF++", "1 Academic Experiment", "P1", "6,5 provisoire")
m("Translation", "Translation", "Seq2Seq GRU", "Academic DL", "RNN encodeur-decodeur", "ar/fr/en",
  "MultiUN", "~5-20M", "~0,1 Go fp32 (est.)", "CPU: 2-4 Go RAM; GPU: 2-4 Go VRAM", "Implementation du projet",
  "BLEU, chrF++", "1 Academic Experiment", "P1", "6,5 provisoire")
m("Translation", "Translation", "Transformer from scratch (small)", "Academic DL", "Transformer", "ar/fr/en",
  "MultiUN", "~5-30M", "~0,2 Go fp32 (est.)", "CPU: 4-8 Go RAM; GPU: 4-6 Go VRAM", "Implementation du projet",
  "BLEU, chrF++", "1 Academic Experiment", "P2", "6,8 provisoire")
m("Translation", "Translation", "facebook/nllb-200-distilled-600M", "Pretrained", "Transformer encoder-decoder", "200 langues (dont ary, arz, arb, fra, eng)",
  "MultiUN, FLORES-200", "600M (verifie)", "~2,4 Go fp32 / 1,2 Go fp16 (calcul)", "CPU: 6-8 Go RAM; GPU: 4-6 Go VRAM", "CC-BY-NC-4.0 (verifie)",
  "BLEU, chrF++, COMET", "3 Pretrained Model", "P1", "8,0 provisoire")
m("Translation", "Translation", "facebook/mbart-large-50-many-to-many-mmt", "Pretrained", "mBART encoder-decoder", "50 langues (ar_AR, fr_XX, en_XX)",
  "MultiUN, FLORES-200", "~611M (Non verifie)", "~2,4 Go fp32 / 1,2 Go fp16 (calcul)", "CPU: 6-8 Go RAM; GPU: 4-6 Go VRAM", "Non verifie",
  "BLEU, chrF++", "4 Production Candidate", "P1", "7,8 provisoire")
m("Translation", "Translation", "Helsinki-NLP/opus-mt-ar-fr", "Pretrained", "Marian Transformer", "ar->fr",
  "MultiUN ar-fr, FLORES", "~77M (Non verifie)", "~0,3 Go fp32 (calcul)", "CPU: 1-2 Go RAM; GPU: 1 Go VRAM", "Non verifie",
  "BLEU, chrF++", "4 Production Candidate", "P1", "7,5 provisoire")

# ---------------- NER
m("NER", "NER", "Regex NER", "Academic baseline", "Regles", "ar/fr/en", "AdminSet, OpenNER", "0", "negligeable",
  "CPU < 1 Go RAM", "Algorithmique", "P/R/F1 entite", "1 Academic Experiment", "P1", "6,0 provisoire")
m("NER", "NER", "HMM", "Academic baseline", "Modele generatif de sequences", "ar/fr/en", "OpenNER, ANERCorp, AdminSet", "0", "negligeable",
  "CPU < 2 Go RAM", "Algorithmique", "P/R/F1 entite", "1 Academic Experiment", "P1", "6,0 provisoire")
m("NER", "NER", "CRF", "Academic baseline", "Modele discriminatif de sequences", "ar/fr/en", "OpenNER, ANERCorp, AdminSet", "0", "negligeable",
  "CPU < 4 Go RAM", "Algorithmique (sklearn-crfsuite a installer)", "P/R/F1 entite", "2 Baseline Model", "P1", "7,0 provisoire")
m("NER", "NER", "Bi-LSTM", "Academic DL", "RNN bidirectionnel", "ar/fr/en", "OpenNER, ANERCorp, AdminSet", "~1-10M", "~0,05 Go fp32 (est.)",
  "CPU: 2-4 Go RAM; GPU: 2-4 Go VRAM", "Implementation du projet", "P/R/F1 entite, macro-F1", "1 Academic Experiment", "P1", "6,8 provisoire")
m("NER", "NER", "Bi-LSTM-CRF", "Academic DL", "RNN + CRF", "ar/fr/en", "OpenNER, ANERCorp, AdminSet", "~1-10M", "~0,05 Go fp32 (est.)",
  "CPU: 2-4 Go RAM; GPU: 2-4 Go VRAM", "Implementation du projet", "P/R/F1 entite, macro-F1", "1 Academic Experiment", "P1", "7,2 provisoire")
m("NER", "NER", "FacebookAI/xlm-roberta-base", "Pretrained", "XLM-R (RoBERTa multilingue)", "100 langues", "OpenNER, ANERCorp, AdminSet, FrenchNER",
  "~278M (Non verifie)", "~1,1 Go fp32 / 0,6 Go fp16 (calcul)", "CPU: 3-5 Go RAM; GPU: 2-3 Go VRAM", "Non verifie", "P/R/F1 entite, macro-F1",
  "4 Production Candidate", "P1", "8,0 provisoire")
m("NER", "NER", "CAMeL-Lab/bert-base-arabic-camelbert-msa", "Pretrained", "BERT-base", "ar (MSA)", "OpenNER main, ANERCorp",
  "~110M (architecture BERT-base)", "~0,4 Go fp32 (calcul)", "CPU: 2 Go RAM; GPU: 1 Go VRAM", "Apache-2.0 (verifie)", "P/R/F1 entite",
  "3 Pretrained Model", "P1", "7,8 provisoire")
m("NER", "NER", "almanach/camembert-base", "Pretrained", "RoBERTa francais", "fr", "AdminSet, FrenchNER",
  "110M (verifie)", "~0,4 Go fp32 (calcul)", "CPU: 2 Go RAM; GPU: 1 Go VRAM", "MIT (verifie)", "P/R/F1 entite",
  "3 Pretrained Model", "P1", "7,8 provisoire")

# ---------------- CLASSIFICATION
m("Classification", "Classification", "Naive Bayes", "Academic baseline", "Probabiliste", "ar/fr/en", "Arabic News, Multilingual", "0", "negligeable",
  "CPU < 2 Go RAM", "Algorithmique (scikit-learn)", "Accuracy, macro-F1", "2 Baseline Model", "P1", "6,5 provisoire")
m("Classification", "Classification", "Logistic Regression", "Academic baseline", "Lineaire", "ar/fr/en", "Arabic News, Multilingual", "0", "negligeable",
  "CPU < 2 Go RAM", "Algorithmique (scikit-learn)", "Accuracy, macro-F1", "2 Baseline Model", "P1", "7,0 provisoire")
m("Classification", "Classification", "SVM", "Academic baseline", "Marge maximale", "ar/fr/en", "Arabic News, Multilingual", "0", "negligeable",
  "CPU < 4 Go RAM", "Algorithmique (scikit-learn)", "Accuracy, macro-F1", "2 Baseline Model", "P1", "7,2 provisoire")
m("Classification", "Classification", "Random Forest", "Academic baseline", "Ensemble d'arbres", "ar/fr/en", "Arabic News, Multilingual", "0", "negligeable",
  "CPU < 4 Go RAM", "Algorithmique (scikit-learn)", "Accuracy, macro-F1", "2 Baseline Model", "P2", "6,5 provisoire")
m("Classification", "Classification", "Decision Tree", "Academic baseline", "Arbre", "ar/fr/en", "Arabic News, Multilingual", "0", "negligeable",
  "CPU < 2 Go RAM", "Algorithmique (scikit-learn)", "Accuracy, macro-F1", "2 Baseline Model", "P2", "6,0 provisoire")
m("Classification", "Classification", "CNN text", "Academic DL", "CNN 1D", "ar/fr/en", "Arabic News, Multilingual", "~1-10M", "~0,05 Go fp32 (est.)",
  "CPU: 2-4 Go RAM; GPU: 2-4 Go VRAM", "Implementation du projet", "Accuracy, macro-F1, matrice de confusion", "1 Academic Experiment", "P1", "7,0 provisoire")
m("Classification", "Classification", "LSTM", "Academic DL", "RNN", "ar/fr/en", "Arabic News, Multilingual", "~1-10M", "~0,05 Go fp32 (est.)",
  "CPU: 2-4 Go RAM; GPU: 2-4 Go VRAM", "Implementation du projet", "Accuracy, macro-F1", "1 Academic Experiment", "P1", "7,0 provisoire")
m("Classification", "Classification", "XLM-R-base (token classification / CLS)", "Pretrained", "XLM-R", "100 langues", "Multilingual, Arabic News",
  "~278M (Non verifie)", "~1,1 Go fp32 / 0,6 Go fp16 (calcul)", "CPU: 3-5 Go RAM; GPU: 2-3 Go VRAM", "Non verifie", "Accuracy, macro-F1",
  "4 Production Candidate", "P1", "8,0 provisoire")
m("Classification", "Classification", "CAMeLBERT-MSA", "Pretrained", "BERT-base", "ar", "Arabic News", "~110M (architecture BERT-base)",
  "~0,4 Go fp32 (calcul)", "CPU: 2 Go RAM; GPU: 1 Go VRAM", "Apache-2.0 (verifie)", "Accuracy, macro-F1", "3 Pretrained Model", "P1", "7,7 provisoire")
m("Classification", "Classification", "CamemBERT-base", "Pretrained", "RoBERTa francais", "fr", "Multilingual (fra_Latn)", "110M (verifie)",
  "~0,4 Go fp32 (calcul)", "CPU: 2 Go RAM; GPU: 1 Go VRAM", "MIT (verifie)", "Accuracy, macro-F1", "3 Pretrained Model", "P1", "7,6 provisoire")

# ---------------- EMBEDDINGS
m("Embeddings", "Embeddings/Semantic search", "TF-IDF + cosine", "Academic baseline", "Vectoriel creux", "ar/fr/en", "MIRACL, STS17, WikiMatrix", "0",
  "negligeable", "CPU < 4 Go RAM", "Algorithmique (scikit-learn)", "Recall@K, MRR, nDCG@K, Spearman", "2 Baseline Model", "P1", "6,5 provisoire")
m("Embeddings", "Embeddings/Semantic search", "Word2Vec CBOW", "Academic DL", "Embeddings de mots", "ar/fr/en", "Texte brut MIRACL/WikiMatrix/UD", "~1-10M",
  "~0,05 Go fp32 (est.)", "CPU: 2-4 Go RAM; GPU: 1-2 Go VRAM", "Implementation du projet (gensim a installer)", "Similarite cosinus, analogies",
  "1 Academic Experiment", "P1", "6,8 provisoire")
m("Embeddings", "Embeddings/Semantic search", "Word2Vec Skip-Gram + Negative Sampling", "Academic DL", "Embeddings de mots", "ar/fr/en",
  "Texte brut + colonne negative MIRACL", "~1-10M", "~0,05 Go fp32 (est.)", "CPU: 2-4 Go RAM; GPU: 1-2 Go VRAM", "Implementation du projet",
  "Similarite cosinus, analogies", "1 Academic Experiment", "P1", "7,0 provisoire")
m("Embeddings", "Embeddings/Semantic search", "GloVe", "Academic baseline", "Co-occurrence factorisee", "ar/fr/en", "Texte brut", "0", "~0,1-1 Go (matrice, est.)",
  "CPU: 4-8 Go RAM", "Algorithmique", "Similarite cosinus", "1 Academic Experiment", "P2", "6,8 provisoire")
m("Embeddings", "Embeddings/Semantic search", "FastText", "Academic baseline", "Embeddings + subwords", "ar/fr/en", "Texte brut", "~1-10M",
  "~0,05 Go fp32 (est.)", "CPU: 2-4 Go RAM", "Algorithmique (fasttext a installer)", "Similarite cosinus", "1 Academic Experiment", "P1", "7,0 provisoire")
m("Embeddings", "Embeddings/Semantic search", "BAAI/bge-m3", "Pretrained", "XLM-R multi-fonction", "multilingue (100+)", "MIRACL, STS17",
  "569M (verifie)", "~2,3 Go fp32 / 1,1 Go fp16 (calcul); 1024 dims", "CPU: 6-8 Go RAM; GPU: 4-6 Go VRAM", "MIT (verifie)",
  "Recall@K, MRR, nDCG@K, Spearman, Pearson", "4 Production Candidate", "P1", "8,5 provisoire")
m("Embeddings", "Embeddings/Semantic search", "intfloat/multilingual-e5-large", "Pretrained", "XLM-R large", "multilingue (~100)", "MIRACL, STS17",
  "560M (verifie)", "~2,2 Go fp32 / 1,1 Go fp16 (calcul); 1024 dims", "CPU: 6-8 Go RAM; GPU: 4-6 Go VRAM", "MIT (verifie)",
  "Recall@K, MRR, nDCG@K, Spearman, Pearson", "4 Production Candidate", "P1", "8,3 provisoire")
m("Embeddings", "Embeddings/Semantic search", "sentence-transformers/LaBSE", "Pretrained", "BERT bi-encodeur", "109 langues", "MIRACL, STS17, WikiMatrix",
  "~471M (Non verifie)", "~1,9 Go fp32 (calcul); 768 dims", "CPU: 4-6 Go RAM; GPU: 3-4 Go VRAM", "Apache-2.0 (verifie)", "Recall@K, MRR, Spearman",
  "3 Pretrained Model", "P2", "7,8 provisoire")
m("Embeddings", "Embeddings/Semantic search", "paraphrase-multilingual-MiniLM-L12-v2", "Pretrained", "MiniLM", "50+ langues", "MIRACL, STS17",
  "118M (verifie)", "~0,5 Go fp32 (calcul); 384 dims", "CPU: 2 Go RAM; GPU: 1 Go VRAM", "Apache-2.0 (verifie)", "Recall@K, MRR, Spearman",
  "4 Production Candidate (CPU)", "P1", "7,5 provisoire")

# ---------------- POS
m("POS", "POS Tagging", "HMM", "Academic baseline", "Generatif", "ar/fr/en", "UD (3 treebanks)", "0", "negligeable", "CPU < 2 Go RAM", "Algorithmique",
  "Token accuracy, UPOS accuracy, macro-F1", "1 Academic Experiment", "P1", "6,5 provisoire")
m("POS", "POS Tagging", "CRF", "Academic baseline", "Discriminatif", "ar/fr/en", "UD (3 treebanks)", "0", "negligeable", "CPU < 4 Go RAM", "Algorithmique",
  "Token accuracy, UPOS accuracy, macro-F1", "2 Baseline Model", "P1", "7,2 provisoire")
m("POS", "POS Tagging", "Bi-LSTM-CRF", "Academic DL", "RNN + CRF", "ar/fr/en", "UD (3 treebanks)", "~1-10M", "~0,05 Go fp32 (est.)",
  "CPU: 2-4 Go RAM; GPU: 2-4 Go VRAM", "Implementation du projet", "Token accuracy, macro-F1", "1 Academic Experiment", "P1", "7,3 provisoire")
m("POS", "POS Tagging", "Stanza", "Tool", "Pipeline neuronal UD", "70+ langues", "UD (3 treebanks)", "Non verifie", "Non verifie",
  "CPU: 2-4 Go RAM; GPU optionnel", "Apache-2.0 (verifie)", "Token accuracy, UPOS accuracy, XPOS accuracy", "4 Production Candidate", "P1", "8,0 provisoire")
m("POS", "POS Tagging", "UDPipe 2", "Tool", "Pipeline UD", "72 langues (UD 2.12)", "UD (3 treebanks)", "Non verifie", "Non verifie",
  "CPU: 1-2 Go RAM", "Non verifie (logiciel); modeles dependants des treebanks", "Token accuracy, UPOS accuracy", "4 Production Candidate", "P1", "7,8 provisoire")

# ---------------- PARSING
m("Parsing", "Dependency Parsing", "Transition-based parser", "Academic Experiment", "Arc-standard/arc-eager", "ar/fr/en", "UD (3 treebanks)", "0",
  "negligeable", "CPU < 4 Go RAM", "Implementation du projet", "UAS, LAS, root accuracy, invalid tree rate", "1 Academic Experiment", "P1", "6,8 provisoire")
m("Parsing", "Dependency Parsing", "Graph-based parser (MST)", "Academic Experiment", "Chu-Liu/Edmonds", "ar/fr/en", "UD (3 treebanks)", "0", "negligeable",
  "CPU < 4 Go RAM", "Implementation du projet", "UAS, LAS, root accuracy", "1 Academic Experiment", "P1", "6,8 provisoire")
m("Parsing", "Dependency Parsing", "Biaffine parser", "Academic DL", "Bi-LSTM + biaffine", "ar/fr/en", "UD (3 treebanks)", "~1-10M", "~0,1 Go fp32 (est.)",
  "CPU: 2-4 Go RAM; GPU: 2-4 Go VRAM", "Implementation du projet", "UAS, LAS", "1 Academic Experiment", "P1", "7,5 provisoire")
m("Parsing", "Dependency Parsing", "Stanza", "Tool", "Pipeline neuronal UD", "70+ langues", "UD (3 treebanks)", "Non verifie", "Non verifie",
  "CPU: 2-4 Go RAM", "Apache-2.0 (verifie)", "UAS, LAS", "4 Production Candidate", "P1", "8,0 provisoire")
m("Parsing", "Dependency Parsing", "Trankit", "Tool", "Transformer léger (XLM-R) pour UD", "100+ langues", "UD (3 treebanks)", "Non verifie", "Non verifie",
  "CPU: 4-6 Go RAM; GPU: 2-4 Go VRAM", "Non verifie", "UAS, LAS", "3 Pretrained Model", "P2", "7,7 provisoire")

# ---------------- CONSTITUENCY
m("Parsing", "Constituency Parsing", "Transition-based constituency parser", "Academic Experiment", "Shift-reduce syntagmatique", "en", "Aucun treebank sur disque",
  "0", "negligeable", "CPU < 4 Go RAM", "Implementation du projet", "Labeled bracket F1", "1 Academic Experiment (theorie)", "P2", "5,5 provisoire")
m("Parsing", "Constituency Parsing", "Benepar (Berkeley Neural Parser)", "Pretrained", "Self-attentive parser", "en (autres langues Non verifie)",
  "Demonstration seule (pas de treebank local)", "Non verifie", "Non verifie", "CPU: 2-4 Go RAM; GPU optionnel", "Non verifie", "Labeled bracket F1",
  "6 Theoretical Demonstration", "P1", "6,5 provisoire")
m("Parsing", "Constituency Parsing", "Stanza constituency", "Tool", "Parser neuronal", "en/zh principalement (Non verifie pour ar/fr)", "Demonstration seule",
  "Non verifie", "Non verifie", "CPU: 2-4 Go RAM", "Apache-2.0 (verifie)", "Labeled bracket F1", "6 Theoretical Demonstration", "P2", "6,3 provisoire")

# ---------------- ASR
m("Speech", "ASR", "HMM-GMM", "Academic baseline", "Modeles generatifs classiques", "ar/darija/fr/en", "FLEURS, LibriSpeech, DVOICE", "0", "negligeable",
  "CPU < 2 Go RAM", "Algorithmique", "WER, CER", "1 Academic Experiment", "P1", "5,5 provisoire")
m("Speech", "ASR", "LSTM + CTC", "Academic DL", "RNN + CTC", "ar/darija/fr/en", "FLEURS, LibriSpeech, DVOICE", "~5-30M", "~0,1 Go fp32 (est.)",
  "CPU: 4 Go RAM; GPU: 4 Go VRAM", "Implementation du projet", "WER, CER", "1 Academic Experiment", "P1", "6,8 provisoire")
m("Speech", "ASR", "Seq2Seq + Attention ASR", "Academic DL", "Encoder-decoder", "ar/darija/fr/en", "FLEURS, LibriSpeech, DVOICE", "~5-30M", "~0,1 Go fp32 (est.)",
  "CPU: 4 Go RAM; GPU: 4 Go VRAM", "Implementation du projet", "WER, CER", "1 Academic Experiment", "P1", "6,8 provisoire")
m("Speech", "ASR", "openai/whisper-small", "Pretrained", "Transformer encodeur-decodeur", "99 langues (dont ar, fr, en)", "FLEURS, LibriSpeech, DVOICE (darija Non verifie)",
  "244M (verifie)", "~1,0 Go fp32 / 0,5 Go fp16 (calcul)", "CPU: 2-4 Go RAM; GPU: 1-2 Go VRAM", "Apache-2.0 (carte HF) / MIT annonce sur GitHub (contradiction)",
  "WER, CER, RTF", "4 Production Candidate", "P1", "8,0 provisoire")
m("Speech", "ASR", "facebook/wav2vec2-xls-r-300m", "Pretrained", "Wav2Vec2 (SSL)", "128 langues (pre-entrainement)", "FLEURS, LibriSpeech, DVOICE (fine-tuning)",
  "300M (verifie)", "~1,2 Go fp32 / 0,6 Go fp16 (calcul)", "CPU: 3-4 Go RAM; GPU: 3-4 Go VRAM", "Apache-2.0 (verifie)", "WER, CER",
  "3 Pretrained Model", "P1", "7,8 provisoire")
m("Speech", "ASR", "MMS ASR", "Pretrained", "Wav2Vec2 + CTC", "1000+ langues", "FLEURS, DVOICE (darija Non verifie)", "~1B (Non verifie)", "~4 Go fp32 (calcul)",
  "CPU: 8 Go RAM; GPU: 6-8 Go VRAM", "CC-BY-NC-4.0 (verifie pour les poids MMS)", "WER, CER", "3 Pretrained Model", "P2", "7,5 provisoire")

# ---------------- TTS
m("Speech", "TTS", "SpeechT5", "Pretrained", "Encoder-decoder speech-text", "en pour le checkpoint TTS publie", "Demonstration seule", "~141M (Non verifie)",
  "~0,6 Go fp32 (calcul)", "CPU: 2-4 Go RAM; GPU: 1 Go VRAM", "MIT (verifie)", "MOS (Non verifie), intelligibilite", "6 Theoretical Demonstration", "P1", "6,5 provisoire")
m("Speech", "TTS", "MMS-TTS", "Pretrained", "VITS", "1000+ (fra confirme; arabe Non verifie)", "Demonstration seule", "Non verifie", "Non verifie",
  "CPU: 2-4 Go RAM; GPU: 1-2 Go VRAM", "CC-BY-NC-4.0 (verifie)", "MOS (Non verifie), intelligibilite", "6 Theoretical Demonstration", "P1", "6,5 provisoire")
m("Speech", "TTS", "XTTS-v2", "Pretrained", "GPT + diffusion vocoder", "17 langues (ar, fr, en; darija absent)", "Demonstration seule", "~467M (Non verifie)",
  "~1,9 Go fp32 (calcul)", "CPU: 4-6 Go RAM; GPU: 3-4 Go VRAM", "CPML non commercial (verifie)", "MOS (Non verifie), intelligibilite, similarite locuteur",
  "6 Theoretical Demonstration", "P1", "7,0 provisoire")

# ---------------- PDF / Document AI
m("PDF/DocAI", "PDF Extraction", "pypdf", "Tool", "Bibliotheque", "tout texte PDF", "GovDocs1, DocLayNet", "0", "negligeable", "CPU < 2 Go RAM", "BSD-3-Clause (Non verifie ici)",
  "Texte extrait, pages lues", "5 Linguistic Tool / Algorithm", "P1", "7,0 provisoire")
m("PDF/DocAI", "PDF Extraction", "pdfplumber", "Tool", "Bibliotheque", "tout texte PDF", "GovDocs1, DocLayNet", "0", "negligeable", "CPU < 4 Go RAM",
  "Non verifie", "Texte extrait, tables", "5 Linguistic Tool / Algorithm", "P1", "7,0 provisoire")
m("PDF/DocAI", "PDF Extraction", "PyMuPDF", "Tool", "Bibliotheque", "tout texte PDF", "GovDocs1, DocLayNet", "0", "negligeable", "CPU < 4 Go RAM",
  "AGPL-3.0 ou licence commerciale (verifie)", "Texte extrait, rapidite", "5 Linguistic Tool / Algorithm", "P1", "7,5 provisoire")
m("PDF/DocAI", "OCR", "Tesseract", "Tool", "OCR classique LSTM", "100+ langues (ara, fra, eng)", "GovDocs1, DocLayNet (PDF scannes)", "0", "~0,1 Go",
  "CPU: 2-4 Go RAM", "Apache-2.0 (verifie)", "CER, WER OCR (Non mesure)", "5 Linguistic Tool / Algorithm", "P1", "7,0 provisoire")
m("PDF/DocAI", "OCR", "PaddleOCR", "Tool", "Detection + reconnaissance neurale", "80+ langues (arabe partiellement verifie)", "GovDocs1, DocLayNet",
  "Non verifie", "Non verifie", "CPU: 4 Go RAM; GPU optionnel", "Apache-2.0 (verifie)", "CER (Non mesure)", "5 Linguistic Tool / Algorithm", "P1", "7,5 provisoire")
m("PDF/DocAI", "Document Understanding", "Docling", "Tool", "Pipeline layout + OCR + VLM optionnel", "multilingue (arabe support precoce)", "DocLayNet, GovDocs1",
  "VLM 258M (granite-docling) / Non verifie", "~1 Go fp32 (VLM, calcul)", "CPU: 4-8 Go RAM; GPU optionnel", "MIT (verifie)", "Structure extraite, qualite Non mesuree",
  "4 Production Candidate", "P1", "8,0 provisoire")
m("PDF/DocAI", "Document Understanding", "LayoutLMv3", "Pretrained", "Transformer multimodal texte+layout+image", "multilingue (Non verifie)", "DocLayNet (si annotations layout)",
  "0,1B (verifie)", "~0,5 Go fp32 (calcul)", "CPU: 3-4 Go RAM; GPU: 2-3 Go VRAM", "CC-BY-NC-SA-4.0 (verifie)", "F1 classification / extraction",
  "3 Pretrained Model", "P2", "7,0 provisoire")
m("PDF/DocAI", "Table Extraction", "Table Transformer", "Pretrained", "DETR", "Non verifie", "DocLayNet, GovDocs1", "28,8M (verifie)", "~0,1 Go fp32 (calcul)",
  "CPU: 2 Go RAM; GPU: 1 Go VRAM", "MIT (verifie)", "mAP detection, structure (Non mesure)", "4 Production Candidate", "P1", "7,8 provisoire")

with open(os.path.join(MASTER, "MODEL_SELECTION_MATRIX.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(HEAD1)
    w.writerows(M)
print("MODEL_SELECTION_MATRIX rows", len(M))

# ---------------- FINAL DECISION MATRIX
FD = [
 ["Summarization", "TF-IDF / TextRank / LSA", "LSTM Seq2Seq + Attention", "facebook/bart-large-cnn (EN), google/mt5-base (AR/FR)", "bart-large-cnn (EN), mT5-base fine-tune XL-Sum (AR)", "mBART-50 (multilingue)"],
 ["Translation", "Seq2Seq LSTM + Attention", "Transformer from scratch", "facebook/mbart-large-50-many-to-many-mmt", "mBART-50 ; opus-mt ar-fr pour CPU", "NLLB-200-distilled-600M (non commercial)"],
 ["NER (arabe)", "CRF", "Bi-LSTM-CRF", "CAMeLBERT-MSA", "CAMeLBERT-MSA", "XLM-R-base"],
 ["NER (francais)", "CRF", "Bi-LSTM-CRF", "almanach/camembert-base", "CamemBERT-base", "XLM-R-base"],
 ["NER (anglais)", "CRF", "Bi-LSTM-CRF", "XLM-R-base / mBERT", "XLM-R-base", "bert-base-multilingual-cased"],
 ["Classification", "TF-IDF + SVM", "CNN + LSTM", "XLM-R-base", "XLM-R-base (GPU) ; SVM lineaire (CPU)", "CamemBERT / CAMeLBERT par langue"],
 ["Embeddings / retrieval", "TF-IDF + cosine ; Word2Vec", "Word2Vec SG + negative sampling", "BAAI/bge-m3", "bge-m3 (GPU) ; MiniLM (CPU)", "multilingual-e5-large, LaBSE"],
 ["POS Tagging", "CRF", "Bi-LSTM-CRF", "Stanza / UDPipe 2", "Stanza", "XLM-R token classification"],
 ["Dependency Parsing", "Parser transition-based", "Biaffine parser", "Stanza / UDPipe 2", "Stanza", "Trankit"],
 ["Constituency Parsing", "Parser transition-based (theorie)", "Neural constituency parser (theorie)", "Benepar (demonstration EN)", "Benepar (demonstration)", "Stanza constituency"],
 ["ASR", "HMM-GMM", "LSTM + CTC", "openai/whisper-small", "whisper-small ; MMS pour darija si verifie", "XLS-R-300m fine-tune"],
 ["TTS", "Regles phonologiques (theorie)", "Non applicable", "XTTS-v2 / MMS-TTS / SpeechT5", "XTTS-v2 (demonstration, non commercial)", "MMS-TTS (CC-BY-NC)"],
 ["PDF / Document AI", "pypdf + regex", "LayoutLMv3 (si annotations)", "Docling + Table Transformer", "Docling + pypdf + Tesseract", "PaddleOCR ; PyMuPDF (AGPL)"],
]
with open(os.path.join(MASTER, "FINAL_MODEL_DECISION_MATRIX.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["Task", "Academic_Baseline", "DL_Model", "Pretrained_Model", "Production_Model", "Alternative"])
    w.writerows(FD)
print("FINAL_MODEL_DECISION_MATRIX rows", len(FD))

# ---------------- ACADEMIC MODELS MATRIX (all mandatory course items)
CAT = "Categorie (1 Academic Experiment, 2 Baseline, 3 Pretrained, 4 Production, 5 Tool/Algorithm, 6 Theoretical)"
A = []
def a(*r): A.append(list(r))
a("4. Deep Learning", "CNN", "1 Academic Experiment", "Classification de texte (Arabic News)", "PyTorch", "Accuracy, macro-F1", "Donnees disponibles")
a("4. Deep Learning", "RNN", "1 Academic Experiment", "Sequence labeling / classification", "PyTorch", "Accuracy, F1", "Donnees disponibles")
a("4. Deep Learning", "LSTM", "1 Academic Experiment", "POS/NER/classification", "PyTorch", "Accuracy, F1", "Donnees disponibles")
a("4. Deep Learning", "GRU", "1 Academic Experiment", "Variante LSTM", "PyTorch", "Accuracy, F1", "Donnees disponibles")
a("4. Deep Learning", "Seq2Seq", "1 Academic Experiment", "Traduction, resume", "PyTorch", "BLEU, ROUGE", "Donnees disponibles")
a("4. Deep Learning", "Encoder-Decoder", "1 Academic Experiment", "Traduction, resume", "PyTorch", "BLEU, ROUGE", "Donnees disponibles")
a("4. Deep Learning", "Attention", "1 Academic Experiment", "Traduction, resume", "PyTorch", "BLEU, ROUGE", "Donnees disponibles")
a("4. Deep Learning", "Bi-LSTM", "1 Academic Experiment", "POS/NER", "PyTorch", "F1", "Donnees disponibles")
a("4. Deep Learning", "CRF", "1 Academic Experiment", "Couche de sortie sequence", "PyTorch / sklearn-crfsuite", "F1", "Donnees disponibles")
a("4. Deep Learning", "Bi-LSTM-CRF", "1 Academic Experiment", "POS/NER", "PyTorch", "F1", "Donnees disponibles")
a("4. Deep Learning", "Transformers", "3 Pretrained Model", "Fine-tuning NLP", "transformers (a installer)", "Selon tache", "Poids externes requis")
a("4. Deep Learning", "BERT", "3 Pretrained Model", "Fine-tuning comprehension", "transformers", "F1, accuracy", "Poids externes requis")
a("4. Deep Learning", "GPT", "3 Pretrained Model", "Generation / resume", "transformers", "ROUGE, perplexite", "Poids externes; API vs open-weight a distinguer")
a("4. Deep Learning", "T5", "3 Pretrained Model", "Traduction, resume", "transformers", "BLEU, ROUGE", "Poids externes requis")
a("4. Deep Learning", "CNN + LSTM", "1 Academic Experiment", "Classification / sequences", "PyTorch", "Accuracy, F1", "Donnees disponibles")
a("4. Components", "Embedding Layer", "1 Academic Experiment", "Composant de toutes les architectures", "PyTorch", "N/A", "Donnees disponibles")
a("4. Components", "Convolution", "1 Academic Experiment", "Composant CNN", "PyTorch", "N/A", "Donnees disponibles")
a("4. Components", "Feature Maps", "1 Academic Experiment", "Composant CNN", "PyTorch", "N/A", "Donnees disponibles")
a("4. Components", "Max Pooling", "1 Academic Experiment", "Composant CNN", "PyTorch", "N/A", "Donnees disponibles")
a("4. Components", "Dropout", "1 Academic Experiment", "Regularisation", "PyTorch", "N/A", "Pas de donnees requises")
a("4. Components", "Dense Layers", "1 Academic Experiment", "Composant", "PyTorch", "N/A", "Pas de donnees requises")
a("4. Components", "Softmax", "1 Academic Experiment", "Sortie multi-classes", "PyTorch", "N/A", "Donnees disponibles")
a("4. Components", "Sigmoid", "1 Academic Experiment", "Sortie multi-label", "PyTorch", "N/A", "Multi-label partiel (Multilingual secondaires)")
a("1. NLP Fundamentals", "N-Grams", "2 Baseline Model", "Modele de langue", "sklearn / code", "Perplexite", "Corpus texte abondants")
a("1. NLP Fundamentals", "Hidden Markov Models", "2 Baseline Model", "POS, sequence labeling", "hmmlearn (a installer) / code", "Accuracy, F1", "POS gold disponible")
a("1. NLP Fundamentals", "Machine Translation", "1 Academic Experiment", "Traduction PDF", "PyTorch / transformers", "BLEU, chrF++", "MultiUN + FLORES")
a("1. NLP Fundamentals", "Text Summarization", "1 Academic Experiment", "Resume PDF", "PyTorch / transformers", "ROUGE, BERTScore", "XSum, CNN, XL-Sum")
a("1. NLP Fundamentals", "Information Extraction", "1 Academic Experiment", "Extraction PDF", "PyTorch / transformers", "F1 entites", "OpenNER, ANERCorp, AdminSet, FrenchNER")
a("1. NLP Fundamentals", "Phonetics / Phonology", "6 Theoretical Demonstration", "Commande vocale", "Analyse audio (a definir)", "Qualitatif", "Aucune annotation phonetique")
a("1. NLP Fundamentals", "Morphology", "5 Linguistic Tool / Algorithm", "POS/FEATS", "Stanza / UDPipe", "Accuracy", "UD disponible")
a("1. NLP Fundamentals", "Syntax", "1 Academic Experiment", "Parsing", "PyTorch", "UAS, LAS", "UD disponible")
a("1. NLP Fundamentals", "Semantics", "1 Academic Experiment", "Recherche semantique", "sentence-transformers (a installer)", "Spearman, Recall@K", "STS17, MIRACL")
a("1. NLP Fundamentals", "Pragmatics", "6 Theoretical Demonstration", "Comprehension documentaire", "N/A", "Qualitatif", "Aucune donnee annotee")
a("1. NLP Fundamentals", "Discourse Analysis", "6 Theoretical Demonstration", "Structure du document", "N/A", "Qualitatif", "Pas d'annotations discursives")
a("1. NLP Fundamentals", "Speech Recognition", "1 Academic Experiment", "ASR", "PyTorch / transformers", "WER, CER", "FLEURS, LibriSpeech, DVOICE")
a("1. NLP Fundamentals", "Speech Synthesis", "6 Theoretical Demonstration", "TTS", "XTTS / MMS-TTS / SpeechT5", "MOS (Non verifie)", "Aucun dataset TTS")
a("2. Preprocessing", "Word Tokenization", "5 Linguistic Tool / Algorithm", "Pretraitement", "code / stanza", "Qualitatif", "Donnees UD")
a("2. Preprocessing", "Sentence Tokenization", "5 Linguistic Tool / Algorithm", "Pretraitement", "code / stanza", "Qualitatif", "Donnees UD")
a("2. Preprocessing", "Normalization", "5 Linguistic Tool / Algorithm", "Pretraitement", "code", "Qualitatif", "Toutes langues")
a("2. Preprocessing", "Case Folding", "5 Linguistic Tool / Algorithm", "Pretraitement", "code", "Qualitatif", "fr/en")
a("2. Preprocessing", "Punctuation Removal", "5 Linguistic Tool / Algorithm", "Pretraitement", "code", "Qualitatif", "Toutes langues")
a("2. Preprocessing", "Abbreviation Normalization", "5 Linguistic Tool / Algorithm", "Pretraitement", "code + regles", "Qualitatif", "Pas d'annotations gold")
a("2. Preprocessing", "Number Normalization", "5 Linguistic Tool / Algorithm", "Pretraitement", "code", "Qualitatif", "Toutes langues")
a("2. Preprocessing", "Emoji Processing", "5 Linguistic Tool / Algorithm", "Pretraitement", "code", "Qualitatif", "Frequence non mesuree")
a("2. Preprocessing", "Stopword Removal", "5 Linguistic Tool / Algorithm", "Pretraitement", "code + listes", "Qualitatif", "Pas de dataset requis")
a("2. Preprocessing", "Porter Stemmer", "5 Linguistic Tool / Algorithm", "Racinisation anglaise", "nltk (a installer)", "Qualitatif", "Corpus anglais")
a("2. Preprocessing", "Snowball Stemmer", "5 Linguistic Tool / Algorithm", "Racinisation multilingue", "nltk", "Qualitatif", "Corpus fr/en")
a("2. Preprocessing", "Lancaster Stemmer", "5 Linguistic Tool / Algorithm", "Racinisation anglaise", "nltk", "Qualitatif", "Corpus anglais")
a("2. Preprocessing", "Lemmatization", "5 Linguistic Tool / Algorithm", "Lemmes", "stanza / code", "Accuracy", "Lemmes gold UD")
a("2. Preprocessing", "WordNet Lemmatizer", "5 Linguistic Tool / Algorithm", "Lemmatisation anglaise", "nltk + WordNet", "Qualitatif", "WordNet non present sur disque")
a("2. Linguistic Analysis", "POS Tagging", "1 Academic Experiment", "Etiquetage PDF", "PyTorch / stanza", "Accuracy, F1", "UD disponible")
a("2. Linguistic Analysis", "Named Entity Recognition", "1 Academic Experiment", "Entites PDF", "PyTorch / transformers", "F1 entites", "NER disponible")
a("2. Linguistic Analysis", "Rule-based Matching", "5 Linguistic Tool / Algorithm", "Patterns administratifs", "spacy (a installer)", "Precision", "Pas de dataset requis")
a("2. Linguistic Analysis", "spaCy Matcher", "5 Linguistic Tool / Algorithm", "Patterns", "spacy", "Precision", "Pas de dataset requis")
a("2. Linguistic Analysis", "PhraseMatcher", "5 Linguistic Tool / Algorithm", "Expressions", "spacy", "Precision", "Pas de dataset requis")
a("2. Linguistic Analysis", "DependencyMatcher", "5 Linguistic Tool / Algorithm", "Patterns syntaxiques", "spacy", "Precision", "UD disponible")
a("2. Linguistic Analysis", "Dependency Parsing", "1 Academic Experiment", "Parsing PDF", "PyTorch / stanza", "UAS, LAS", "UD disponible")
a("2. Linguistic Analysis", "Constituency Parsing", "6 Theoretical Demonstration", "Groupes syntaxiques", "benepar / stanza", "Bracket F1", "Aucun treebank local")
a("3. Text Representation", "One-Hot Encoding", "5 Linguistic Tool / Algorithm", "Representation de base", "sklearn", "Qualitatif", "Pas de dataset requis")
a("3. Text Representation", "Bag of Words", "2 Baseline Model", "Classification", "sklearn", "Accuracy, F1", "Classification disponible")
a("3. Text Representation", "Unigram / Bigram / Trigram / N-Grams", "2 Baseline Model", "Modeles de langue, TF-IDF", "sklearn", "Perplexite, F1", "Corpus texte")
a("3. Text Representation", "TF-IDF", "2 Baseline Model", "Classification, retrieval", "sklearn", "F1, Recall@K", "Classification, MIRACL")
a("3. Text Representation", "Word2Vec (CBOW, Skip-Gram)", "1 Academic Experiment", "Embeddings de mots", "gensim (a installer)", "Similarite", "Texte brut disponible")
a("3. Text Representation", "Negative Sampling", "1 Academic Experiment", "Word2Vec", "gensim / code", "Similarite", "MIRACL negatives")
a("3. Text Representation", "Hierarchical Softmax", "1 Academic Experiment", "Word2Vec", "code", "Similarite", "Texte brut")
a("3. Text Representation", "GloVe", "1 Academic Experiment", "Embeddings de mots", "code / glove-python", "Similarite", "Texte brut")
a("3. Text Representation", "FastText", "1 Academic Experiment", "Embeddings subword", "fasttext (a installer)", "Similarite", "Texte brut")
a("3. Text Representation", "Cosine Similarity", "5 Linguistic Tool / Algorithm", "Similarite", "numpy", "Spearman", "STS17")
a("ML", "Rule-based NLP", "5 Linguistic Tool / Algorithm", "Extraction", "code", "Precision", "Pas de dataset requis")
a("ML", "Regex", "5 Linguistic Tool / Algorithm", "Extraction", "code", "Precision", "Pas de dataset requis")
a("ML", "N-Gram Language Models", "2 Baseline Model", "Generation, detection", "code", "Perplexite", "Corpus texte")
a("ML", "Conditional Random Fields", "2 Baseline Model", "NER, POS", "sklearn-crfsuite", "F1", "Sequences disponibles")
a("ML", "Classification Models", "2 Baseline Model", "Classification documents", "sklearn", "Accuracy, F1", "Arabic News, Multilingual")
a("ML", "Sequence Labeling", "1 Academic Experiment", "POS/NER", "PyTorch", "F1", "UD, OpenNER")

with open(os.path.join(MASTER, "ACADEMIC_MODELS_MATRIX.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["Chapitre", "Technique / Architecture", CAT, "Usage dans le projet", "Framework suggere", "Metrique", "Disponibilite des donnees"])
    w.writerows(A)
print("ACADEMIC_MODELS_MATRIX rows", len(A))

# ---------------- PRODUCTION MODELS MATRIX
PR = [
 ["PDF Extraction", "pypdf", "Bibliotheque", "CPU", "BSD-3 (Non verifie ici)", "Rapide, sans dependance lourde", "Moins robuste sur PDF complexes"],
 ["PDF Extraction", "pdfplumber", "Bibliotheque", "CPU", "Non verifie", "Tables et positions", "Plus lent"],
 ["PDF Extraction", "PyMuPDF", "Bibliotheque", "CPU", "AGPL-3.0 (verifie)", "Tres rapide et complet", "Licence AGPL: uniquement si le projet accepte l'AGPL"],
 ["OCR", "Tesseract", "Outil OCR", "CPU", "Apache-2.0 (verifie)", "Arabe, francais, anglais verifies", "Qualite OCR a mesurer"],
 ["OCR", "PaddleOCR", "Modele OCR", "CPU/GPU", "Apache-2.0 (verifie)", "Meilleure robustesse attendue", "Arabe partiellement verifie"],
 ["Document AI", "Docling", "Pipeline structure", "CPU/GPU", "MIT (verifie)", "Layout, tables, lecture multi-format", "Arabe support precoce"],
 ["Table Extraction", "Table Transformer", "Modele", "CPU/GPU", "MIT (verifie)", "28,8M parametres, detection de tables", "Pas de mesure locale"],
 ["Embeddings", "BAAI/bge-m3", "Modele", "GPU (CPU possible)", "MIT (verifie)", "Multilingue, 1024 dims, 8192 tokens", "2,27 Go de poids"],
 ["Embeddings CPU", "paraphrase-multilingual-MiniLM-L12-v2", "Modele", "CPU", "Apache-2.0 (verifie)", "118M, 384 dims, rapide", "Moins precis"],
 ["NER / Classification / POS", "XLM-R-base", "Modele", "GPU", "Non verifie", "Multilingue, un seul modele pour 3 langues", "Plus lourd sur CPU"],
 ["POS / Parsing pret a l'emploi", "Stanza", "Outil", "CPU", "Apache-2.0 (verifie)", "UPOS, XPOS, UAS, LAS pour les 3 langues", "Pas de mesure locale"],
 ["ASR", "openai/whisper-small", "Modele", "CPU/GPU", "Apache-2.0/MIT (contradiction)", "99 langues, 244M", "Darija Non verifie"],
 ["ASR Darija", "MMS ASR", "Modele", "GPU", "CC-BY-NC-4.0 (verifie)", "Couverture large", "Darija Non verifie; non commercial"],
 ["TTS", "XTTS-v2", "Modele", "CPU/GPU", "CPML non commercial (verifie)", "17 langues dont ar/fr/en", "Demonstration seulement"],
 ["Summarization", "facebook/bart-large-cnn", "Modele", "CPU/GPU", "MIT (verifie)", "Rouge fort attendu (Non mesure)", "Anglais seulement"],
 ["Translation", "mBART-50 M2M", "Modele", "CPU/GPU", "Non verifie", "50 langues, ar/fr/en couverts", "Qualite Non mesuree"],
]
with open(os.path.join(MASTER, "PRODUCTION_MODELS_MATRIX.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["Fonction", "Modele", "Type", "Materiel", "Licence", "Points forts", "Limites"])
    w.writerows(PR)
print("PRODUCTION_MODELS_MATRIX rows", len(PR))
