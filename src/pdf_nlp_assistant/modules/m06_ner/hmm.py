"""A small, real first-order HMM sequence tagger and entity metrics.

This is a genuine statistical model: transition and emission probabilities are
estimated from the local bounded training samples, and Viterbi decoding is
actually executed. It is deliberately small (no torch, no GPU) and is presented
as an academic baseline, not as a production-quality NER system.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

UNK = "<UNK>"
START = "<START>"
END = "<END>"


def _canonical(label: str) -> str:
    """Map a BIO tag to its entity type (``B-PER`` -> ``PER``)."""

    if label in {"O", ""}:
        return "O"
    value = label
    for prefix in ("B-", "I-", "E-", "S-", "U-", "L-"):
        if value.startswith(prefix):
            return value[len(prefix) :]
    return value


@dataclass
class HMMSequenceTagger:
    """First-order HMM over tags, decoded with Viterbi."""

    states: list[str]
    start_logp: dict[str, float]
    transition_logp: dict[str, dict[str, float]]
    emission_logp: dict[str, dict[str, float]]
    emission_unk_logp: dict[str, float]
    vocabulary_size: int
    add_k: float = 0.1
    trained_sequences: int = 0
    trained_tokens: int = 0
    rare_cutoff: int = 0

    # -- training -----------------------------------------------------
    @classmethod
    def train(
        cls,
        sequences: Iterable[Sequence[tuple[str, str]]],
        *,
        add_k: float = 0.1,
        rare_cutoff: int = 0,
    ) -> "HMMSequenceTagger":
        start_counts: Counter[str] = Counter()
        trans_counts: dict[str, Counter[str]] = defaultdict(Counter)
        emit_counts: dict[str, Counter[str]] = defaultdict(Counter)
        word_counts: Counter[str] = Counter()
        states_seen: set[str] = set()
        sequence_count = 0
        token_count = 0
        prepared: list[list[tuple[str, str]]] = []
        for sequence in sequences:
            pairs = [(str(word), str(tag) or "O") for word, tag in sequence]
            if not pairs:
                continue
            prepared.append(pairs)
            for word, tag in pairs:
                word_counts[word] += 1
                states_seen.add(tag)
        if not prepared:
            raise ValueError("Aucune sequence d'entrainement fournie au HMM.")

        for pairs in prepared:
            sequence_count += 1
            start_counts[pairs[0][1]] += 1
            previous = None
            for word, tag in pairs:
                token_count += 1
                normalized = word if word_counts[word] > rare_cutoff else UNK
                emit_counts[tag][normalized] += 1
                if previous is not None:
                    trans_counts[previous][tag] += 1
                previous = tag
            if previous is not None:
                trans_counts[previous][END] += 1
            states_seen.add(pairs[0][1])

        states = sorted(states_seen)
        state_count = len(states)
        observations = {word for word, count in word_counts.items() if count > rare_cutoff}
        observations.add(UNK)
        vocabulary_size = len(observations)

        start_total = sum(start_counts.values())
        start_logp = {
            state: math.log(
                (start_counts[state] + add_k) / (start_total + add_k * state_count)
            )
            for state in states
        }

        transition_logp: dict[str, dict[str, float]] = {}
        for state in states:
            row = trans_counts[state]
            total = sum(row.values())
            transition_logp[state] = {
                nxt: math.log((row[nxt] + add_k) / (total + add_k * state_count))
                for nxt in states
            }
            transition_logp[state][END] = math.log(
                (row[END] + add_k) / (total + add_k * state_count)
            )

        emission_logp: dict[str, dict[str, float]] = {}
        emission_unk_logp: dict[str, float] = {}
        for state in states:
            row = emit_counts[state]
            total = sum(row.values())
            denominator = total + add_k * (vocabulary_size + 1)
            emission_logp[state] = {
                word: math.log((count + add_k) / denominator)
                for word, count in row.items()
            }
            emission_unk_logp[state] = math.log(
                (row.get(UNK, 0) + add_k) / denominator
            )

        return cls(
            states=states,
            start_logp=start_logp,
            transition_logp=transition_logp,
            emission_logp=emission_logp,
            emission_unk_logp=emission_unk_logp,
            vocabulary_size=vocabulary_size,
            add_k=add_k,
            trained_sequences=sequence_count,
            trained_tokens=token_count,
            rare_cutoff=rare_cutoff,
        )

    # -- inference ----------------------------------------------------
    def _emission(self, state: str, word: str) -> float:
        return self.emission_logp[state].get(word, self.emission_unk_logp[state])

    def decode(self, tokens: Sequence[str]) -> list[str]:
        if not tokens:
            return []
        states = self.states
        # Viterbi over (position, state).
        score: dict[str, float] = {
            state: self.start_logp[state] + self._emission(state, str(tokens[0]))
            for state in states
        }
        backpointers: list[dict[str, str]] = []
        for token in tokens[1:]:
            new_score: dict[str, float] = {}
            back: dict[str, str] = {}
            for state in states:
                best_state = None
                best_value = -math.inf
                for previous in states:
                    value = score[previous] + self.transition_logp[previous][state]
                    if value > best_value:
                        best_value = value
                        best_state = previous
                new_score[state] = best_value + self._emission(state, str(token))
                back[state] = best_state or states[0]
            score = new_score
            backpointers.append(back)
        final_state = max(states, key=lambda state: score[state])
        path = [final_state]
        for back in reversed(backpointers):
            path.append(back[path[-1]])
        path.reverse()
        return path


def bio_spans(tokens: Sequence[str], tags: Sequence[str]) -> list[tuple[str, int, int]]:
    """Return ``(entity_type, start, end)`` spans from a BIO tag sequence."""

    spans: list[tuple[str, int, int]] = []
    current_type: str | None = None
    current_start = 0
    for index, tag in enumerate(tags):
        tag = str(tag)
        if tag.startswith("B-") or (tag.startswith("S-") or tag.startswith("U-")):
            if current_type is not None:
                spans.append((current_type, current_start, index))
            current_type = _canonical(tag)
            current_start = index
        elif tag.startswith("I-") or tag.startswith("E-") or tag.startswith("L-"):
            entity_type = _canonical(tag)
            if current_type is None or current_type != entity_type:
                if current_type is not None:
                    spans.append((current_type, current_start, index))
                current_type = entity_type
                current_start = index
        else:
            if current_type is not None:
                spans.append((current_type, current_start, index))
                current_type = None
    if current_type is not None:
        spans.append((current_type, current_start, len(tags)))
    return [span for span in spans if span[2] > span[1]]


def entity_metrics(
    gold_sequences: Sequence[Sequence[str]],
    predicted_sequences: Sequence[Sequence[str]],
    *,
    normalize: Callable[[str], str] = _canonical,
) -> dict[str, object]:
    """Span-level precision/recall/F1, micro and per label."""

    true_positive: Counter[str] = Counter()
    false_positive: Counter[str] = Counter()
    false_negative: Counter[str] = Counter()
    support: Counter[str] = Counter()
    for gold, predicted in zip(gold_sequences, predicted_sequences):
        gold_spans = {(normalize(label), start, end) for label, start, end in bio_spans([], gold)}
        predicted_spans = {
            (normalize(label), start, end) for label, start, end in bio_spans([], predicted)
        }
        for span in gold_spans:
            support[span[0]] += 1
        for span in gold_spans & predicted_spans:
            true_positive[span[0]] += 1
        for span in predicted_spans - gold_spans:
            false_positive[span[0]] += 1
        for span in gold_spans - predicted_spans:
            false_negative[span[0]] += 1

    labels = sorted(set(support) | set(true_positive) | set(false_positive) | set(false_negative))

    def _score(tp: int, fp: int, fn: int) -> dict[str, float]:
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    per_label: dict[str, dict[str, float]] = {}
    for label in labels:
        per_label[label] = {
            **_score(true_positive[label], false_positive[label], false_negative[label]),
            "support": support[label],
            "tp": true_positive[label],
            "fp": false_positive[label],
            "fn": false_negative[label],
        }

    total_tp = sum(true_positive.values())
    total_fp = sum(false_positive.values())
    total_fn = sum(false_negative.values())
    macro_labels = [value["f1"] for value in per_label.values()]
    return {
        "micro": {
            **_score(total_tp, total_fp, total_fn),
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
        },
        "macro_f1": round(sum(macro_labels) / len(macro_labels), 4) if macro_labels else 0.0,
        "per_label": per_label,
        "gold_sequences": len(gold_sequences),
        "predicted_sequences": len(predicted_sequences),
        "evaluated_sequences": min(len(gold_sequences), len(predicted_sequences)),
        "metric": "exact_span_and_type",
    }


__all__ = [
    "HMMSequenceTagger",
    "bio_spans",
    "entity_metrics",
    "UNK",
    "START",
    "END",
]
