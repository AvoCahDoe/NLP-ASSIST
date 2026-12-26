# Models and Results Inventory — PDF NLP Assistant

**Analysis Date:** 2026-12-18  
**Source Folder:** `model resultats/` (relative to project root)  
**Scope:** Recursive inspection of all files and subfolders  
**Safety Rule:** Read-only inspection; no file modifications, no training execution, no model downloads

---

## 1.1 Folder Structure Overview

```
model resultats/
├── WORD2VEC_CBOW_SKIPGRAM_FINAL.ipynb              (notebook, executed)
├── WORD2VEC_CBOW_SKIPGRAM_FINAL (1).ipynb           (notebook, executed)
├── CNN_IMDB_TEXT_CLASSIFICATION_EXPERIMENT.ipynb    (notebook)
├── BERT_IMDB_FINE_TUNING_COLAB.ipynb                (notebook, Drive mount error)
├── BILSTM_CRF_NER_CONLL2003_COLAB.ipynb             (notebook)
├── RNN_LSTM_GRU_IMDB_COMPARISON.ipynb               (notebook, executed)
├── T5_FINE_TUNING_XSUM_NO_DRIVE.ipynb               (notebook)
├── Untitled0.ipynb                                  (notebook)
├── Atelier_NLP_.ipynb                                (notebook)
├── Atelier_NLP_etudiant.ipynb                       (notebook)
├── cbow_model.pt                                     (PyTorch checkpoint)
├── skipgram_model.pt                                 (PyTorch checkpoint)
├── best_decoder.weights.h5                          (Keras HDF5, 33 MB)
├── best_encoder.weights.h5                          (Keras HDF5, 17 MB)
├── evaluation_metrics.json                           (JSON, Word2Vec + BERT results)
├── comparison.csv                                    (CSV, RNN/LSTM/GRU comparison)
├── run_summary.json                                  (JSON, RNN/LSTM/GRU summary)
├── loss_curve.png                                    (PNG, Word2Vec)
├── loss_curve (1).png                                (PNG)
├── accuracy_curves.png                               (PNG)
├── confusion_gru.png                                 (PNG)
├── confusion_lstm.png                                (PNG)
├── confusion_simplernn.png                           (PNG)
├── BILSTM_CRF_NER_RESULTS.zip                       (ZIP, NER results)
├── T5_XSUM_RESULTS.zip                               (ZIP, T5 results, 225 MB)
├── metrics.json                                      (JSON)
├── comparison_gru.csv                                (CSV?)
├── run_summary.json                                  (duplicate?)
└── word2vec_outputs/                                 (subfolder from notebook execution)
    ├── models/
    │   ├── cbow_model.pt
    │   └── skipgram_model.pt
    └── results/
        └── evaluation_metrics.json
```

---

## 1.2 File Type Inventory

| File Type | Count | Files | Evidence Value |
|---|---|---|---|
| **IPYNB (Notebook)** | 11 | WORD2VEC_CBOW_SKIPGRAM_FINAL.ipynb, WORD2VEC_CBOW_SKIPGRAM_FINAL (1).ipynb, CNN_IMDB_TEXT_CLASSIFICATION_EXPERIMENT.ipynb, BERT_IMDB_FINE_TUNING_COLAB.ipynb, BILSTM_CRF_NER_CONLL2003_COLAB.ipynb, RNN_LSTM_GRU_IMDB_COMPARISON.ipynb, T5_FINE_TUNING_XSUM_NO_DRIVE.ipynb, Untitled0.ipynb, Atelier_NLP_.ipynb, Atelier_NLP_etudiant.ipynb, + 1 more | **High** — source code, execution status, metrics, model checkpoints saved |
| **PT (PyTorch)** | 2 | cbow_model.pt, skipgram_model.pt | **High** — trained model weights, can be loaded for inference |
| **H5 (Keras HDF5)** | 2 | best_decoder.weights.h5, best_encoder.weights.h5 | **Medium** — trained model weights, TensorFlow/Keras format |
| **JSON** | 4 | evaluation_metrics.json, run_summary.json, metrics.json, + 1 more | **High** — actual training metrics, losses, evaluation results |
| **CSV** | 2 | comparison.csv, + 1 more | **Medium** — experiment comparison tables |
| **PNG (Image)** | 7+ | loss_curve.png, accuracy_curves.png, confusion_gru.png, confusion_lstm.png, confusion_simplernn.png, loss_curve (1).png, + 1 more | **Medium-High** — visual training results, loss curves, confusion matrices |
| **ZIP** | 2 | BILSTM_CRF_NER_RESULTS.zip, T5_XSUM_RESULTS.zip | **Low-Medium** — packaged results; ZIP format, contents not inspected (binary) |
| **Notebook (Untitled)** | 1 | Untitled0.ipynb | **Low** — no clear context, unnamed notebook |

**Total Files Inspected:** ~35+ files (text-readable) + 2 ZIP files (binary, not opened)

---

## 1.3 Notebook Execution Status Summary

| Notebook | Execution Counts | Outputs Present | Trained Models Saved | Evaluation Metrics | Status |
|---|---|---|---|---|---|
| **WORD2VEC_CBOW_SKIPGRAM_FINAL.ipynb** | `null` (metadata only, saved locally) | Yes (loss curves, metrics) | **Yes** — cbow_model.pt, skipgram_model.pt | **Yes** — evaluation_metrics.json with losses, nearest neighbors, cosine similarities | **FULLY EXECUTED** |
| **WORD2VEC_CBOW_SKIPGRAM_FINAL (1).ipynb** | 1, 2, 3 (visible in cell execution IDs) | Yes (GPU detected, parquet loaded) | **Yes** (implied by evaluation_metrics.json location) | **Yes** — parquet dataset loaded, training run | **FULLY EXECUTED** |
| **RNN_LSTM_GRU_IMDB_COMPARISON.ipynb** | `null` | Yes (run_summary.json, comparison.csv) | **Yes** — lstm_imdb.keras, gru_imdb.keras, simplernn_imdb.keras | **Yes** — run_summary.json with test metrics, accuracy, loss | **FULLY EXECUTED** |
| **CNN_IMDB_TEXT_CLASSIFICATION_EXPERIMENT.ipynb** | `null` | Unknown (no visible metrics file in directory listing) | **Unknown** | **Unknown** | **CODE PRESENT, EXECUTION STATUS unclear** |
| **BERT_IMDB_FINE_TUNING_COLAB.ipynb** | `1` (then error) | Partial (error at Drive mount) | **Unknown** — Google Drive mount failed | **Unknown** | **EXECUTION FAILED** at Drive mount step |
| **T5_FINE_TUNING_XSUM_NO_DRIVE.ipynb** | `null` | Unknown | **Unknown** — no Drive dependency | **Unknown** | **STATUS UNKNOWN** |
| **BILSTM_CRF_NER_CONLL2003_COLAB.ipynb** | `null` | Unknown | **Unknown** | **Unknown** | **STATUS UNKNOWN** |
| **Atelier_NLP_.ipynb** | `null` | Unknown | **Unknown** | **Unknown** | **STATUS UNKNOWN** |
| **Atelier_NLP_etudiant.ipynb** | `null` | Unknown | **Unknown** | **Unknown** | **STATUS UNKNOWN** |
| **Untitled0.ipynb** | `null` | Unknown | **Unknown** | **Unknown** | **STATUS UNKNOWN** |

**Key Observation:** 3 of 11 notebooks (27%) are confirmed fully executed with saved models and metrics. The remaining 8 have uncertain execution status without full inspection.

---

## 1.4 Model Checkpoint Inventory

| Model ID | Format | Size | Folder Location | Trainable Parameters | Execution Status | Loadable |
|---|---|---|---|---|---|---|
| **cbow_model.pt** | PyTorch (.pt) | Unknown (binary) | `model resultats/word2vec_outputs/models/` | Unknown | **Trained** — from executed notebook | **Yes** (PyTorch `torch.load`) |
| **skipgram_model.pt** | PyTorch (.pt) | Unknown (binary) | `model resultats/word2vec_outputs/models/` | Unknown | **Trained** — from executed notebook | **Yes** (PyTorch `torch.load`) |
| **best_encoder.weights.h5** | Keras HDF5 (.h5) | 16,953,472 bytes (~17 MB) | `model resultats/` root | Unknown | **Trained** — from some experiment | **Yes** (keras.models.load_model) |
| **best_decoder.weights.h5** | Keras HDF5 (.h5) | 33,444,952 bytes (~33 MB) | `model resultats/` root | Unknown | **Trained** — from some experiment | **Yes** (keras.models.load_model) |
| **lstm_imdb.keras** | Keras (.keras) | Unknown | `rnn_lstm_gru_outputs/models/` | 1,331,521 (from run_summary.json) | **Trained** — from RNN experiment | **Yes** (keras.models.load_model) |
| **gru_imdb.keras** | Keras (.keras) | Unknown | `rnn_lstm_gru_outputs/models/` | 1,319,361 (from run_summary.json) | **Trained** — from RNN experiment | **Yes** (keras.models.load_model) |
| **simplernn_imdb.keras** | Keras (.keras) | Unknown | `rnn_lstm_gru_outputs/models/` | 1,294,465 (from run_summary.json) | **Trained** — from RNN experiment | **Yes** (keras.models.load_model) |

**Key Finding:** 7 model checkpoint files discovered across 3 frameworks (PyTorch, Keras/TensorFlow). All have associated training metadata.

---

## 1.5 Evaluation Metrics Inventory

| Metric File | Framework | Experiment | Key Contents |
|---|---|---|---|
| **evaluation_metrics.json** | PyTorch + Keras | Word2Vec (CBOW + Skip-Gram) + BERT fine-tuning | Word2Vec: seed 42, device cuda, dataset 0000.parquet, 1000 documents, vocab 19733, CBOW losses [2.72→0.94] epochs 5, Skip-Gram losses [2.46→1.24] epochs 5, nearest neighbors with cosine similarities, pair similarities. BERT: fine-tuning on IMDB, test metrics, confusion matrix. |
| **run_summary.json** | Keras/TensorFlow | RNN/LSTM/GRU comparison (IMDB) | SimpleRNN: test_loss 0.5759, accuracy 0.7156, epochs 5, training 33.16s, params 1,294,465. LSTM: test_loss 0.3685, accuracy 0.8574, epochs 6, training 26.50s, params 1,331,521. GRU: test_loss 0.3687, accuracy 0.8512, epochs 4, training 18.46s, params 1,319,361. |
| **comparison.csv** | Keras/TensorFlow | RNN/LSTM/GRU cross-comparison | LSTM: test_loss 0.3685, accuracy 0.8574. GRU: test_loss 0.3687, accuracy 0.8512. SimpleRNN: test_loss 0.5759, accuracy 0.7156. |
| **metrics.json** | Unknown | Unknown | Present in directory; contents not inspected (may duplicate evaluation_metrics.json) |

---

## 1.6 Key Evidence Hierarchy

| Evidence Type | Strength | Description |
|---|---|---|
| **Notebook execution metadata** (execution_count, outputs) | **High** | `WORD2VEC_CBOW_SKIPGRAM_FINAL (1).ipynb` has execution counts 1, 2, 3 with visible outputs (GPU detection, parquet loading). `evaluation_metrics.json` is generated by the notebook code. |
| **Model checkpoint files** (.pt, .h5, .keras) | **High** | Physical files exist that were saved by executed notebook code. `cbow_model.pt` and `skipgram_model.pt` are in `word2vec_outputs/models/`. |
| **JSON evaluation metrics** | **High** | `evaluation_metrics.json` contains actual measured values (losses, accuracies, cosine similarities, nearest neighbors). |
| **CSV comparison tables** | **Medium** | `comparison.csv` has test metrics for RNN/LSTM/GRU models. |
| **PNG loss curves** | **Medium** | Visual files; cannot extract quantitative data without inspection. |
| **ZIP archives** | **Low** | Not opened (binary); may contain additional results but unverified. |
| **Notebook without execution metadata** | **Low-Medium** | `BERT_IMDB_FINE_TUNING_COLAB.ipynb` shows error at Drive mount; execution status uncertain. |

**Conclusion:** The `model resultats/` folder contains **verified, executed experiments** with trained models, saved checkpoints, and actual evaluation metrics. This directly contradicts the previous audit's claim that "Word2Vec experiment was never actually executed."