# Phase 06.4 Evaluation

## Classification

Seed 42, exact-text deduplication before stratified 80/20 split, maximum 4,000 rows per task. Macro precision/recall/F1 and weighted F1 are computed alongside accuracy and confusion matrices. Each baseline is a separately fitted TF-IDF pipeline. See evaluation values below.

| Task | Model | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | Train/Test |
|---|---|---:|---:|---:|---:|---:|---:|
| Document type | Linear SVM | 0.612 | 0.617 | 0.524 | 0.527 | 0.602 | 2665/667 |
| Document type | Naive Bayes | 0.489 | 0.385 | 0.408 | 0.387 | 0.464 | 2665/667 |
| Document type | Logistic Regression | 0.531 | 0.435 | 0.443 | 0.435 | 0.522 | 2665/667 |
| Domain | Linear SVM | 0.393 | 0.391 | 0.393 | 0.388 | 0.388 | 3182/796 |
| Domain | Naive Bayes | 0.332 | 0.361 | 0.332 | 0.332 | 0.332 | 3182/796 |
| Domain | Logistic Regression | 0.352 | 0.370 | 0.352 | 0.351 | 0.351 | 3182/796 |
| Arabic topic | Linear SVM | 0.990 | 0.990 | 0.990 | 0.990 | 0.990 | 3200/800 |
| Arabic topic | Naive Bayes | 0.970 | 0.972 | 0.970 | 0.970 | 0.970 | 3200/800 |
| Arabic topic | Logistic Regression | 0.980 | 0.980 | 0.980 | 0.980 | 0.980 | 3200/800 |

Data caveats: Arabic news topic labels are local dataset labels; multilingual document type/domain labels are weak/automated. For the multilingual task, available source text and its provided translation are separate examples with the same weak label; exact duplicate text was removed before splitting. Results do not establish generalization to unseen domains or natively authored English documents. Arabic topic's high score may reflect dataset-specific label/text regularities.

## Sparse retrieval and similarity

- **MIRACL:** 1,200 locally available Arabic triplets; seeded 80/20 split; TF-IDF fit on 960 training triplets, tested on 240. With one positive and one provided negative candidate: Recall@1 **0.713**, Recall@2 **1.000**, MRR@10 **0.867**, nDCG@10 **0.902**. This is a two-candidate check, not full-corpus retrieval.
- **STS17:** TF-IDF vocabulary fit only on MIRACL training data; STS17 used only for evaluation. Pearson/Spearman: ar-ar **0.477/0.430** (250 pairs), en-en **0.648/0.647** (250), fr-en **0.172/0.180** (250). en-ar contains no shared TF-IDF vocabulary for the evaluated pairs, so correlation is undefined (250 pairs).
- **WikiMatrix dev:** 500 positive English/non-English parallel pairs; mean sparse cosine **0.302**, median **0.125**. Descriptive positive-pair experiment only, not ranked retrieval evaluation.
- No pretrained dense model was evaluated. STS17 did not train or fit the vectorizer.
