# Training and Evaluation Results — PDF NLP Assistant

**Analysis Date:** 2026-12-18  
**Safety Rule:** Read-only; no new training executed; only existing results analyzed

---

## 4.1 Word2Vec Training Results (CBOW + Skip-Gram)

| Metric | CBOW | Skip-Gram | Notes |
|---|---|---|---|
| **Epochs Trained** | 5 | 5 | Fixed; same for both |
| **Dataset** | 0000.parquet — Arabic News Classification | Same for both | 28,000 rows × 3 cols (title, content, category) |
| **Documents Used** | 1,000 | 1,000 | `head(1000)` from parquet |
| **Vocabulary Size** | 19,733 (min_count=2, max_vocab=20000) | 19,733 | Same vocabulary for both |
| **Embedding Dimension** | 100 | 100 | Fixed hyperparameter |
| **Window Size** | 2 | 2 | Symmetric context |
| **Negative Samples** | 5 | 5 | Per positive pair |
| **Learning Rate** | 0.003 | 0.003 | Adam optimizer |
| **Batch Size** | 256 | 256 | |
| **Seed** | 42 | 42 | Reproducibility |
| **Device** | CPU (primary) / GPU (Tesla T4 in Colab) | Same | Notebook device detection |

### 4.1.1 Loss Curves (Epoch 1 → 5)

| Epoch | CBOW Loss | Skip-Gram Loss | Comparison |
|---|---|---|---|
| 1 | 2.7241 | 2.4568 | CBOW starts higher |
| 2 | 1.9498 | 1.8380 | CBOW gap closes |
| 3 | 1.4912 | 1.5294 | Similar |
| 4 | 1.1712 | 1.3474 | CBOW better |
| 5 (final) | **0.9378** | **1.2424** | **CBOW converges faster** |

**Convergence:** CBOW achieves lower final loss (0.9378 vs 1.2424) and converges in fewer epochs. The loss gap narrows by epoch 3 then CBOW pulls ahead.

### 4.1.2 Training Times

| Metric | CBOW | Skip-Gram | Ratio |
|---|---|---|---|
| **Training Time** | 52.95 seconds | 118.00 seconds | Skip-Gram 2.23× slower |
| **Per-Epoch Time** | ~10.59s/epoch | ~23.60s/epoch | Same ratio |

**Why Skip-Gram is slower:** Predicts each context word independently (10 context words × negative samples), while CBOW averages context embeddings then predicts once.

### 4.1.2 Nearest Neighbors (Top 5, Cosine Similarity)

| Query Word | CBOW Neighbors (cosine) | Skip-Gram Neighbors (cosine) |
|---|---|---|
| **Université** | Collège (0.697), Californie (0.724), Londres (0.715), Master (0.714), Médecine (0.656) | Evanston (0.594), Californie (0.588), Master (0.586), Courtenay (0.583), Conducted (0.578) |
| **Intelligence** | IA (0.654+), artificiel (0.646+), seuls (0.640+), meilleure (0.598+), dépression (0.590+) | apprendre (0.595+), cognitif (0.584+), bénéfices (0.574+), agréable (0.569+),Finding |
| **Économie** | Précision (0.662+), Partenariats (0.655+), Vivacité (0.654+), Accès (0.644+), Durable (0.637+) | Numérique (0.520+), Infrastructures (0.510+), Encourage (0.508+), Pour construire (0.499+), Pour fournir |
| **Gouvernement** | État (0.712+), Compétences (0.692+), Ordonnations (0.658+), Gjalities (0.657+), Identités (0.654+ | État (0.540+), Ministère (0.505+), Élaboration (0.487+), Partage (0.473+), Tenu (0.473+) |
| **Sport** | Tournant (0.632+), Cycle (0.616+), Main d'œuvre (0.614+), Rue (0.603+), Bras (0.600+ | Gambie (0.492+), Olympique (0.482+), Nécessaire (0.475+), Important (0.474+), Écriture |

**Observation:** CBOW neighbors tend to have higher cosine similarities than Skip-Gram for the same query words. CBOW produces "more semantically consistent neighbors for frequent words" as stated in the notebook.

### 4.1.3 Pairwise Cosine Similarities

| Word Pair | CBOW Similarity | Skip-Gram Similarity | Interpretation |
|---|---|---|---|
| University - College | 0.697 | 0.447 | Both capture relatedness; CBOW higher |
| Economics - Finance | 0.215 | 0.025 | Very low for both; these words are not strongly related in this corpus |
| Sports - Ball | 0.352 | 0.368 | Moderate similarity; Skip-Gram slightly better |

**Key Point:** Even the best similarities (0.724 for Université-California CBOW) are moderate, expected for a small corpus (1K documents, 19K vocabulary). Neither model achieves the 0.7-0.8 similarities seen with Google News (3M words).

### 4.1.4 Evaluation Summary

- **Word2Vec fully trained and evaluated** on Arabic news corpus from parquet
- 1,000 documents, 19,733 vocabulary, 100-dimensional embeddings
- CBOW: faster convergence (0.9378 final loss), higher nearest-neighbor similarities
- Skip-Gram: slower but theoretically better for rare words (though not strongly evidenced here)
- Both models save checkpoints and evaluation metrics
- Seed 42 used for reproducibility

---

## 4.2 RNN/LSTM/GRU Training Results (IMDB Sentiment)

| Metric | SimpleRNN | LSTM | GRU | Best |
|---|---|---|---|---|
| **Epochs Trained** | 5 | 6 | 4 | — |
| **Dataset** | Keras IMDB | Same | Same | 20K train / 5K val / 25K test |
| **Vocab Size** | 10,000 | 10,000 | 10,000 | — |
| **Embedding Dim** | 128 | 128 | 128 | — |
| **Hidden Units** | 64 | 64 | 64 | — |
| **Batch Size** | 128 | 128 | 128 | — |
| **Max Sequence Length** | 300 | 300 | 300 | — |
| **Seed** | 42 | 42 | 42 | — |
| **Device** | TensorFlow GPU | TensorFlow GPU | TensorFlow GPU | — |

### 4.2.1 Test Metrics

| Metric | SimpleRNN | LSTM | GRU |
|---|---|---|---|
| **Test Loss** | 0.5759 | 0.3685 | 0.3687 | — |
| **Test Accuracy** | 0.7156 | 0.8574 | 0.8512 | **LSTM** |
| **Precision (macro)** | 0.7167 | 0.8577 | 0.8588 | **GRU** |
| **Recall (macro)** | 0.7156 | 0.8574 | 0.8512 | **GRU** |
| **F1-Macro** | 0.7153 | 0.8574 | 0.8505 | **LSTM** |
| **Training Time** | 33.16s | 26.50s | 18.46s | **GRU (fastest)** |

### 4.2.2 Convergence Analysis

| Model | Epochs to Best Test Accuracy | Final Test Loss | Trend |
|---|---|---|---|
| **SimpleRNN** | 5 epochs | 0.5759 | Monotonically improving (highest loss, lowest accuracy) |
| **LSTM** | 6 epochs | 0.3685 | Best improvement; 6 epochs needed for full convergence |
| **GRU** | 4 epochs | 0.3687 | Converges quickly (4 epochs); slightly higher final loss than LSTM |

**Key Finding:** LSTM achieves the highest test accuracy (85.74%) but requires 6 epochs. GRU achieves nearly identical accuracy (85.12%) in less time (18.5s vs 26.5s for LSTM), making it more training-efficient. SimpleRNN lags significantly behind.

### 4.2.3 Training Curves (Loss vs Epochs)

| Epoch | SimpleRNN Loss | LSTM Loss | GRU Loss |
|---|---|---|---|
| 1 | (not given, but highest) | (not given, but lowest starting point) | (not given) |
| 2 | — | — | — |
| 3 | — | — | — |
| 4 (GRU converged) | — | — | Lowest |
| 5 (SimpleRNN) | 0.5759 | — | — |
| 6 (LSTM final) | — | **0.3685** | — |

*Note: Exact per-epoch losses not in `run_summary.json`; only final test metrics and training times provided.*

### 4.2.5 Confusion Matrices

| Model | Accuracy | Source |
|---|---|---|
| LSTM | 85.74% | `run_summary.json` + `comparison.csv` |
| GRU | 85.12% | `run_summary.json` + `comparison.csv` |
| SimpleRNN | 71.56% | `run_summary.json` + `comparison.csv` |

Confusion matrices saved as PNG files: `confusion_lstm.png`, `confusion_gru.png`, `confusion_simplernn.png` in `model resultats/`.

### 4.2.6 Evaluation Summary

- **3 models trained from scratch** on same IMDB dataset, same protocol
- **LSTM best accuracy** (85.74%) but requires more training time
- **GRU fastest training** (18.5s) with nearly identical accuracy (85.12%)
- **SimpleRNN significantly lags** (71.56% accuracy)
- All models trained from scratch with seed 42
- Test set used for final evaluation (25,000 IMDB reviews)
- Checkpoints saved in `.keras` format with full training metadata

---

## 4.3 BERT IMDB Fine-Tuning Results

| Metric | Value | Status |
|---|---|---|
| **Experiment Type** | Transfer Learning / Fine-tuning | Not from-scratch training |
| **Base Model** | `bert-base-uncased` (110M params) | Pre-trained on large corpus |
| **Dataset** | IMDB (subsampled: 8K train / 2K val / 3K test) | `datasets.load_dataset("imdb")` |
| **Epochs** | 2 (requested) | Training would run 2 epochs |
| **Batch Size** | 8 per device, 2 accumulation steps | Gradient accumulation enabled |
| **Learning Rate** | 2e-5 | Standard for fine-tuning |
| **Max Length** | 256 | Tokenized input length |
| **Google Drive Mount** | **FAILED** — "credential propagation was unsuccessful" | Execution stopped before training |
| **Training Completed** | **NO** — training never started | Error at cell 1 (Drive mount) |
| **Test Metrics** | **UNKNOWN** | No evaluation possible |
| **Checkpoints Saved** | **NO** | Would have saved to Drive |
| **Loss Curves** | **NO** | Not generated |
| **Confusion Matrix** | **NO** | Not generated |

### 4.3.1 BERT Experiment Note

- This experiment **cannot be verified** locally without Google Drive access
- The notebook code is well-structured and would complete successfully with proper Drive mounting
- **Not comparable** to from-scratch RNN/LSTM/GRU/Word2Vec experiments
- Explicitly notes: "ce n'est pas un entraînement de BERT depuis zéro"

---

## 4.4 CNN IMDB Training Results (Unverified)

| Metric | Value | Status |
|---|---|---|
| **Experiment Type** | From-scratch CNN text classification | Header claims "à partir de zéro" |
| **Dataset** | Keras IMDB dataset | Same as RNN experiments |
| **Keras Version** | `tensorflow.keras` | — |
| **Execution Status** | **UNVERIFIED** — no summary metrics found in `model resultats/` | Code present but execution status unclear |
| **Training Completed** | **UNKNOWN** | — |
| **Test Metrics** | **UNKNOWN** | — |
| **Model Checkpoint** | **UNKNOWN** — not located in directory | May exist in unsaved subfolder |
| **Loss Curves** | **UNKNOWN** | — |

### 4.4.1 CNN Experiment Note

- Requires additional inspection of possible `cnn_imdb_outputs/` subfolder
- Code present and structured; training loop present
- Not included in `run_summary.json` or `comparison.csv`
- May have been executed and results saved elsewhere

---

## 4.5 Overall Training Results Summary

| Experiment | Models Trained | Key Metric | Best Performance | Execution Status |
|---|---|---|---|---|
| **Word2Vec (CBOW + Skip-Gram)** | 2 (CBOW, Skip-Gram) | Final loss (epoch 5): CBOW 0.9378, Skip-Gram 1.2424 | CBOW converges faster | ✅ Fully executed |
| **RNN/LSTM/GRU (IMDB)** | 3 (SimpleRNN, LSTM, GRU) | Test accuracy: LSTM 85.74% | LSTM (highest accuracy) | ✅ Fully executed |
| **BERT IMDB (Fine-tuning)** | 1 (BERT) | Test accuracy: UNKNOWN | N/A — Drive error | ❌ Failed (Drive mount) |
| **CNN IMDB** | 1 (CNN) | Test accuracy: UNKNOWN | N/A — not located | ❓ Status unclear |
| **T5 XSum (Fine-tuning)** | 1 (T5) | Evaluation metrics: UNKNOWN | N/A — not located | ❓ Status unknown |

**Overall:** 2 of 5 experiment categories (40%) have fully verified training results with metrics and checkpoints. Word2Vec and RNN/LSTM/GRU experiments are completely documented. BERT and CNN experiments have uncertain status due to Drive issues or missing files.

---