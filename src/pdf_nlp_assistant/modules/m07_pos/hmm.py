"""POS-specific helpers around the shared first-order HMM.

The generic HMM lives in :mod:`m06_ner.hmm`; it is reused rather than
duplicated. This module only adds token-level POS metrics.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

from pdf_nlp_assistant.modules.m06_ner.hmm import HMMSequenceTagger

UPOS_LABELS = (
    "ADJ",
    "ADP",
    "ADV",
    "AUX",
    "CCONJ",
    "DET",
    "INTJ",
    "NOUN",
    "NUM",
    "PART",
    "PRON",
    "PROPN",
    "PUNCT",
    "SCONJ",
    "SYM",
    "VERB",
    "X",
)


def token_metrics(
    gold_sequences: Sequence[Sequence[str]],
    predicted_sequences: Sequence[Sequence[str]],
) -> dict[str, object]:
    """Token-level accuracy plus per-UPOS precision/recall/F1."""

    correct = 0
    total = 0
    gold_counts: Counter[str] = Counter()
    predicted_counts: Counter[str] = Counter()
    true_positive: Counter[str] = Counter()
    for gold, predicted in zip(gold_sequences, predicted_sequences):
        for gold_tag, predicted_tag in zip(gold, predicted):
            total += 1
            gold_counts[gold_tag] += 1
            predicted_counts[predicted_tag] += 1
            if gold_tag == predicted_tag:
                correct += 1
                true_positive[gold_tag] += 1

    labels = sorted(set(gold_counts) | set(predicted_counts))
    per_label: dict[str, dict[str, float]] = {}
    for label in labels:
        tp = true_positive[label]
        predicted = predicted_counts[label]
        support = gold_counts[label]
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        per_label[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
            "tp": tp,
            "fp": predicted - tp,
            "fn": support - tp,
        }

    macro_labels = [value["f1"] for value in per_label.values()]
    return {
        "accuracy": round(correct / total, 4) if total else 0.0,
        "macro_f1": round(sum(macro_labels) / len(macro_labels), 4)
        if macro_labels
        else 0.0,
        "tokens": total,
        "per_label": per_label,
        "metric": "token_level_upos",
    }


__all__ = ["HMMSequenceTagger", "UPOS_LABELS", "token_metrics"]
