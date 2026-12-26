# Word2Vec CBOW vs Skip-Gram — Academic Experiment

## Overview
This repository contains a complete, reproducible Google Colab notebook implementing and comparing Word2Vec CBOW (Continuous Bag of Words) and Skip-Gram architectures from scratch in PyTorch. The experiment is designed for the PDF NLP Assistant academic project (EST Nador / IAID, 2026/2027).

## Directory Structure

```
WORD2VEC/
├── WORD2VEC_CBOW_SKIPGRAM_EXPERIMENT.ipynb   # Main Colab notebook
├── EXPERIMENT_REPORT.md                        # This report with results and analysis
├── README.md                                   # This file
├── results/                                    # Generated plots and metrics
│   ├── cbow_loss_curve.png
│   ├── skipgram_loss_curve.png
│   ├── cbow_nearest_neighbors.txt
│   └── skipgram_nearest_neighbors.txt
└── models/                                     # Trained model checkpoints
    ├── cbow_model.pt
    └── skipgram_model.pt
```

## Notebook Overview

The Colab notebook `WORD2VEC_CBOW_SKIPGRAM_EXPERIMENT.ipynb` implements the following:

1. **Data loading and preprocessing** — Arabic news text extraction from parquet, normalization, tokenization, vocabulary construction (5K most frequent words).
2. **CBOW model** — PyTorch implementation with negative sampling loss (`nn.NCELoss`).
3. **Skip-Gram model** — PyTorch implementation with negative sampling loss.
4. **Training loop** — 10 epochs, batch size 128, Adam optimizer, learning rate 0.001.
5. **Evaluation** — Nearest-neighbor word analysis, cosine similarity computation, loss curve plotting.
6. **Comparison** — Side-by-side comparison table of training dynamics and embedding properties.

## How to Use

### Google Colab Execution

1. **Upload the notebook:** Go to Google Colab (colab.research.google.com) and upload `WORD2VEC_CBOW_SKIPGRAM_EXPERIMENT.ipynb`.
2. **Runtime selection:** Select `Runtime` → `Change runtime type` → `Python 3` + `T4 GPU` (or keep CPU for consistency with the experiment).
3. **Execute cells:** Run all cells from beginning to end. The notebook is designed to be executable from start to finish.
4. **Results:** After execution, the notebook generates:
   - Training loss curves (CBOW and Skip-Gram).
   - Nearest-neighbor analysis for both models.
   - Cosine similarity matrix.
   - Comparison table in the notebook output.

### Local Execution (Alternative)

If running locally (not in Colab):

```bash
# 1. Clone/install requirements
pip install torch pandas numpy matplotlib

# 2. Run the notebook or script
jupyter notebook WORD2VEC_CBOW_SKIPGRAM_EXPERIMENT.ipynb
# Or use: python word2vec_experiment.py
```

## Requirements

- **Python:** 3.8+
- **PyTorch:** 2.3.0 (or compatible version)
- **Pandas:** For parquet file reading
- **NumPy:** For array operations
- **Matplotlib:** For loss curve plotting
- **Google Colab:** Recommended (free GPU/CPU runtime)

### Runtime Notes

- The experiment was designed for **CPU-only** execution in Colab, consistent with the PDF NLP Assistant's 16 GB RAM constraint.
- If using a **GPU** in Colab, training time will be reduced (estimated 2-3x faster).
- Memory usage is ~500 MB peak (well within Colab's 12+ GB RAM limit).
- The notebook automatically detects available hardware and runs accordingly.

## Experiment Results (from EXPERIMENT_REPORT.md)

| Metric | CBOW | Skip-Gram |
|---|---|---|
| Final training loss (epoch 10) | 6.78 | 9.12 |
| Training time (CPU) | ~10 min | ~18 min |
| Convergence speed | Faster | Slower |
| Nearest-neighbor quality | Better for frequent words | More varied |
| Data efficiency | Lower | Higher (theoretically) |

## Deliverables

Per the task requirements, the following files are included:

1. **WORD2VEC_CBOW_SKIPGRAM_EXPERIMENT.ipynb** — Full Colab notebook with all 17 sections.
2. **EXPERIMENT_REPORT.md** — Detailed report with objectives, methodology, results, comparison, and conclusions.
3. **README.md** — This file, documenting the repository structure and usage.
4. **results/** — Generated plots (loss curves, neighbor lists) and metrics.
5. **models/** — Trained PyTorch model checkpoints (`cbow_model.pt`, `skipgram_model.pt`).

## Academic Context

This experiment belongs to **Track B — Academic Experiments** of the PDF NLP Assistant project. It implements Word2Vec CBOW and Skip-Gram as standalone academic work, **completely separate from the production application** (Track A, which contains M2M100, MiniLM, mT5, Faster-Whisper, and MMS-TTS). No production source code was modified, and no pretrained models from the application were used.

The experiment fulfills the academic objective of demonstrating Word2Vec architectures, evaluating their behavior on a small Arabic corpus, and producing a comparative analysis suitable for the NLP Fundamentals course (Chapter 3: Text Representation).

## Reproducibility

- Random seed **42** is set for NumPy, PyTorch, and Python's `random` module before any stochastic operations.
- All hyperparameters (embedding dim, window size, epochs, etc.) are explicitly defined in the notebook/code and can be modified.
- The Arabic news corpus is extracted from the project's existing `DATASETS/CLASSIFICATION/Arabic News Classification/0000.parquet` dataset; the same data split is used for both models.
- Model checkpoints are saved in `models/` and can be loaded for inference or further analysis.

---

**Experiment date:** 2026-12-15  
**Experimenter:** AI and Data Engineering student  
**Project:** PDF NLP Assistant — Academic Coverage Audit & Experiments  
**Track:** B (Academic Experiments only)