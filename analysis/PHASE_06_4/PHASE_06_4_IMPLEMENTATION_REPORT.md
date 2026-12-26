# Phase 06.4 Implementation

**Status: PASS WITH LIMITATIONS.** Added dataset-backed M06 classification, M07 sparse TF-IDF embeddings/search, FastAPI routes, a French Streamlit section, and DAG executors.

- Classification tasks are separate: document type (`doc_type_v1_primary`), domain (`nvidia_domain`), and Arabic news topic (`category`). Exact-text deduplication precedes seeded stratified 80/20 splitting. Training is capped at 4,000 rows per task and rare classes (<3 examples) are excluded. Native text and its provided translation are both included for multilingual tasks; labels are weak/automated and may be noisy.
- Production classifier is TF-IDF + Linear SVM. Multinomial Naive Bayes and Logistic Regression were trained as baselines. Persisted joblib artifacts are under `storage/models/classification/`.
- Sparse TF-IDF vectors, cosine comparison, persistent index, and top-K search are implemented. Vectors are explicitly identified as sparse TF-IDF. Dense MiniLM/BGE/E5/LaBSE weights and `sentence-transformers` are unavailable locally; no weights were downloaded. MiniLM loading is local-only and lazy when assets/dependency exist.
- Local evaluation inputs: `DATASETS/CLASSIFICATION/Arabic News Classification/0000.parquet`, `DATASETS/CLASSIFICATION/Multilingual Document Classification/0000.parquet`, MIRACL, WikiMatrix dev, and STS17. Silent Witness was not used.
- Academic technique coverage and deferred course experiments are listed in `PHASE_06_4_COURSE_COVERAGE_MATRIX.csv`.

Limitations: sparse lexical retrieval does not provide dense multilingual semantic representations; English content is translated; type/domain labels are weak; the MIRACL retrieval evaluation has only one annotated negative per query.
