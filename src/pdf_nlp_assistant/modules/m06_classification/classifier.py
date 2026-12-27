"""Local, reproducible TF-IDF classification over the verified local corpora."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


class ClassificationService:
    """Lazy dataset-backed classification; no external assets are fetched."""
    TASKS = {"document_type": "doc_type_v1_primary", "domain": "nvidia_domain", "topic": "category"}
    MAX_ROWS = 4000
    SEED = 42

    def __init__(self, project_root: Path, max_chars: int = 50_000) -> None:
        self.root = Path(project_root)
        self.max_chars = max_chars
        self.model_dir = self.root / "storage" / "models" / "classification"
        self.models: dict[tuple[str, str], Pipeline] = {}
        self.evaluations: dict[tuple[str, str], dict[str, Any]] = {}
        self.baseline_evaluations: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _clean(value: Any) -> str:
        return re.sub(r"\s+", " ", str(value or "")).strip()

    def _dataset(self, task: str) -> tuple[list[str], list[str], list[int], dict[str, Any]]:
        if task not in self.TASKS:
            raise ValueError("task must be document_type, domain, or topic")
        if task == "topic":
            path = self.root / "DATASETS" / "CLASSIFICATION" / "Arabic News Classification" / "0000.parquet"
            frame = pd.read_parquet(path, columns=["title", "content", "category"])
            texts = (frame["title"].fillna("").astype(str) + " " + frame["content"].fillna("").astype(str)).tolist()
            labels = frame["category"].fillna("").astype(str).tolist()
            groups = list(range(len(frame)))
            provenance = "Arabic News Classification; Arabic topics; local labels; dataset label quality not independently verified"
        else:
            path = self.root / "DATASETS" / "CLASSIFICATION" / "Multilingual Document Classification" / "0000.parquet"
            label_col = self.TASKS[task]
            frame = pd.read_parquet(path, columns=["original", "translated", "language", label_col])
            source_text = frame["original"].fillna("").astype(str)
            translated = frame["translated"].fillna("").astype(str)
            base_labels = frame[label_col].fillna("").astype(str).tolist()
            # Include native source texts and their provided English translations as
            # separate examples with the same weak labels (the language field has no eng_Latn rows).
            texts = source_text.tolist() + translated.tolist()
            labels = base_labels + base_labels
            groups = list(range(len(frame))) * 2  # un texte et sa traduction restent ensemble
            translated_count = int(translated.str.strip().ne("").sum())
            provenance = f"Multilingual Document Classification; label={label_col}; weak/automated labels; translated English paired with source text"
        # Deduplicate before split, drop missing/very rare classes and bound training work.
        pairs: dict[str, tuple[str, str, int]] = {}
        for text, label, group in zip(texts, labels, groups):
            text, label = self._clean(text), self._clean(label)
            if len(text) >= 20 and label and label.lower() not in {"nan", "none"}:
                pairs.setdefault(hashlib.sha256(text.encode("utf-8")).hexdigest(), (text, label, group))
        counts: dict[str, int] = {}
        for _, label, _ in pairs.values(): counts[label] = counts.get(label, 0) + 1
        pairs = {key: row for key, row in pairs.items() if counts[row[1]] >= 3}
        # Deterministic per-class cap keeps the dataset balanced and memory bounded.
        buckets: dict[str, list[tuple[str, str, int]]] = {}
        for row in pairs.values(): buckets.setdefault(row[1], []).append(row)
        import random
        rng = random.Random(self.SEED)
        rows = []
        per_class = max(3, self.MAX_ROWS // max(1, len(buckets)))
        for label in sorted(buckets):
            bucket = buckets[label]; rng.shuffle(bucket); rows.extend(bucket[:per_class])
        return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], {"dataset": str(path.relative_to(self.root)), "source": provenance, "deduplicated_rows": len(pairs), "sampled_rows": len(rows), "seed": self.SEED, "excluded_rare_class_rows": sum(v for v in counts.values() if v < 3), "translated_english_rows": translated_count if task != "topic" else 0}

    @staticmethod
    def _pipeline(model: str) -> Pipeline:
        estimator = {"linear_svm": LinearSVC(), "naive_bayes": MultinomialNB(), "logistic_regression": LogisticRegression(max_iter=500, solver="liblinear", random_state=42)}[model]
        return Pipeline([("tfidf", TfidfVectorizer(max_features=100_000, ngram_range=(1, 2), sublinear_tf=True, strip_accents=None)), ("classifier", estimator)])

    def train(self, task: str, model: str = "linear_svm") -> dict[str, Any]:
        key = (task, model)
        if key in self.models: return {"task": task, "model": model, "evaluation": self.evaluations.get(key)}
        self.model_dir.mkdir(parents=True, exist_ok=True)
        artifact = self.model_dir / f"{task}_{model}_v4.joblib"
        if artifact.exists():
            bundle = joblib.load(artifact); self.models[key] = bundle["pipeline"]; self.evaluations[key] = bundle["evaluation"]; self.baseline_evaluations.setdefault(task, {})[model] = bundle["evaluation"]
            return {"task": task, "model": model, "evaluation": bundle["evaluation"], "loaded": True}
        texts, labels, groups, provenance = self._dataset(task)
        if len(set(labels)) < 2: raise ValueError("dataset has fewer than two usable classes")
        # Un pli sur cinq sert de test : 80/20, classes équilibrées, groupes non coupés.
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=self.SEED)
        train_ids, test_ids = next(splitter.split(texts, labels, groups))
        x_train, y_train = [texts[i] for i in train_ids], [labels[i] for i in train_ids]
        x_test, y_test = [texts[i] for i in test_ids], [labels[i] for i in test_ids]
        fitted = self._pipeline(model).fit(x_train, y_train)
        predicted = fitted.predict(x_test)
        metrics = {"accuracy": accuracy_score(y_test, predicted), "precision_macro": precision_score(y_test, predicted, average="macro", zero_division=0), "recall_macro": recall_score(y_test, predicted, average="macro", zero_division=0), "f1_macro": f1_score(y_test, predicted, average="macro", zero_division=0), "f1_weighted": f1_score(y_test, predicted, average="weighted", zero_division=0), "confusion_matrix": confusion_matrix(y_test, predicted, labels=sorted(set(labels))).tolist(), "class_labels": sorted(set(labels)), "train_rows": len(x_train), "test_rows": len(x_test), "split": "stratified group 80/20 after text deduplication (text and translation kept together)", "dataset": provenance}
        self.models[key] = fitted
        self.evaluations[key] = metrics
        self.baseline_evaluations.setdefault(task, {})[model] = metrics
        joblib.dump({"pipeline": fitted, "evaluation": metrics}, artifact)
        return {"task": task, "model": model, "evaluation": metrics, "loaded": False}

    def predict(self, text: str, task: str, model: str = "linear_svm", language: str = "auto") -> dict[str, Any]:
        text = self._clean(text)
        if not text: raise ValueError("text must not be empty")
        if len(text) > self.max_chars: raise ValueError(f"text exceeds {self.max_chars} character limit")
        if task == "topic" and language not in {"ar", "auto"}: raise ValueError("topic model supports Arabic only")
        self.train(task, model)
        prediction = str(self.models[(task, model)].predict([text])[0])
        return {"task": task, "predicted_label": prediction, "model_id": f"tfidf-{model}", "representation": "sparse TF-IDF", "language": language, "language_support": "Arabic topic dataset" if task == "topic" else "multilingual corpus; translated English may occur", "evaluation": self.evaluations.get((task, model))}

    def compare(self, task: str) -> dict[str, Any]:
        for model in ("linear_svm", "naive_bayes", "logistic_regression"):
            self.train(task, model)
        return {"task": task, "baselines": dict(self.baseline_evaluations[task])}

    def info(self) -> dict[str, Any]:
        return {"production": "TF-IDF + Linear SVM", "baselines": ["Multinomial Naive Bayes", "Logistic Regression"], "available_tasks": list(self.TASKS), "dense_xlm_roberta": {"available": False, "reason": "weights are not installed locally"}, "trained_artifacts": [str(p.relative_to(self.root)) for p in self.model_dir.glob("*_v4.joblib")] if self.model_dir.exists() else []}
