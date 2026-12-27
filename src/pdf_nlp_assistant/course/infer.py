"""Utilisation des modèles entraînés par ``train.py``. Tout tourne sur CPU."""

from __future__ import annotations

import json
import re
from functools import lru_cache

import numpy as np
import torch

from pdf_nlp_assistant.course import MODELS, RESULTS, ModelMissing
from pdf_nlp_assistant.course.nets import (
    TAGS,
    UNK,
    BiLSTMTagger,
    LanguageModel,
    RNNClassifier,
    Seq2Seq,
    TextCNN,
)
from pdf_nlp_assistant.course.train import (
    pad,
    pair_tokens,
    sentiment_ids,
    sentiment_tokens,
    spans,
    tag_batch,
)

FILES = {
    "sentiment_en": "sentiment_en.pt", "sentiment_fr": "sentiment_fr.pt", "ner": "ner.pt",
    "generation": "generation.pt", "seq2seq": "seq2seq.pt", "vectors": "vectors.pt", "spam": "spam.joblib",
}


def status() -> dict[str, bool]:
    return {name: (MODELS / file).is_file() for name, file in FILES.items()}


def results() -> dict:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*.json"))}


def _load(name: str) -> dict:
    path = MODELS / FILES[name]
    if not path.is_file():
        task = name.replace("_", "-")
        raise ModelMissing(f"Modèle non entraîné. Lancer : python -m pdf_nlp_assistant.course.train {task}")
    return torch.load(path, map_location="cpu", weights_only=True)


def _index(vocab: list[str]) -> dict[str, int]:
    return {w: i for i, w in enumerate(vocab)}


@lru_cache(maxsize=2)
def _sentiment(lang: str):
    data = _load(f"sentiment_{lang}")
    models = {}
    for name, state in data["states"].items():
        size = len(data["vocab"])
        model = TextCNN(size) if name == "cnn" else RNNClassifier(size, name)
        model.load_state_dict(state)
        models[name] = model.eval()
    return _index(data["vocab"]), models


@torch.no_grad()
def sentiment(text: str, lang: str) -> dict:
    index, models = _sentiment(lang)
    tokens = sentiment_tokens(text)
    if not tokens:
        raise ValueError("Le texte ne contient aucun mot")
    x, lengths = pad([sentiment_ids(tokens, index)])
    return {
        "language": lang, "tokens": len(tokens),
        "unknown": sorted({t for t in tokens if t not in index})[:20],
        "models": {n: round(float(torch.sigmoid(m(x, lengths))[0]), 4) for n, m in models.items()},
    }


@lru_cache(maxsize=1)
def _ner():
    data = _load("ner")
    models = {}
    for name, state in data["states"].items():
        model = BiLSTMTagger(len(data["vocab"]), len(data["chars"]), crf=name == "bilstm_crf")
        model.load_state_dict(state)
        models[name] = model.eval()
    return _index(data["vocab"]), _index(data["chars"]), models


def ner(text: str) -> dict:
    words, chars, models = _ner()
    sentences = [re.findall(r"\w+(?:[-.]\w+)*|[^\w\s]", s) for s in re.split(r"(?<=[.!?؟])\s+|\n+", text)]
    sentences = [s[i : i + 100] for s in sentences for i in range(0, len(s), 100)]
    if not sentences:
        raise ValueError("Le texte ne contient aucun mot")
    paths = {name: [] for name in models}
    for i in range(0, len(sentences), 32):
        batch = tag_batch(sentences[i : i + 32], words, chars)
        for name, model in models.items():
            paths[name] += model.predict(*batch)
    output = []
    for i, tokens in enumerate(sentences):
        tags = {name: [TAGS[t] for t in p[i]] for name, p in paths.items()}
        entities = [{"text": " ".join(tokens[a:b]), "label": kind} for a, b, kind in sorted(spans(tags["bilstm_crf"]))]
        output.append({"tokens": tokens, "bilstm": tags["bilstm"], "bilstm_crf": tags["bilstm_crf"], "entities": entities})
    return {"sentences": output}


@lru_cache(maxsize=1)
def _generation():
    data = _load("generation")
    model = LanguageModel(len(data["vocab"]))
    model.load_state_dict(data["state"])
    return data["vocab"], _index(data["vocab"]), model.eval()


@torch.no_grad()
def generate(seed: str, count: int = 40, temperature: float = 0.8) -> dict:
    """Le mot tiré au sort redevient l'entrée suivante."""
    vocab, index, model = _generation()
    words = re.findall(r"\w+'|\w+(?:-\w+)*|[.,;:!?]", seed.lower().replace("’", "'")) or ["."]
    out, state = model(torch.tensor([[index.get(w, UNK) for w in words]]))
    first, produced = None, []
    for _ in range(count):
        logits = out[0, -1] / temperature
        logits[:2] = -float("inf")  # jamais <pad> ni <unk>
        probs = torch.softmax(logits, 0)
        if first is None:
            top = probs.topk(5)
            first = [{"word": vocab[i], "p": round(p, 4)} for p, i in zip(top.values.tolist(), top.indices.tolist())]
        word = int(torch.multinomial(probs, 1))
        produced.append(vocab[word])
        out, state = model(torch.tensor([[word]]), state)
    return {"seed": join_words(words), "text": join_words(produced), "next_words": first,
            "unknown": [w for w in words if w not in index]}


def join_words(words: list[str]) -> str:
    return re.sub(r"\s+([.,])", r"\1", " ".join(words)).replace("' ", "'")


@lru_cache(maxsize=1)
def _seq2seq():
    data = _load("seq2seq")
    model = Seq2Seq(len(data["src"]), len(data["tgt"]))
    model.load_state_dict(data["state"])
    return _index(data["src"]), data["tgt"], model.eval()


def translate(text: str) -> list[dict]:
    src, tgt, model = _seq2seq()
    rows = []
    for sentence in [s for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip()][:10]:
        tokens = pair_tokens(sentence)
        if not tokens:
            continue
        x, lengths = pad([[src.get(w, UNK) for w in tokens]])
        rows.append({"en": sentence, "fr": join_words([tgt[i] for i in model.translate(x, lengths)[0]]),
                     "unknown": [w for w in tokens if w not in src], "too_long": len(tokens) > 10})
    return rows


@lru_cache(maxsize=1)
def _vectors():
    tables = {}
    for name, table in _load("vectors").items():
        matrix = table["matrix"].numpy()
        unit = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)
        tables[name] = (table["words"], _index(table["words"]), unit)
    return tables


@lru_cache(maxsize=1)
def _fasttext():
    from gensim.models.fasttext import FastTextKeyedVectors

    path = MODELS / "fasttext.kv"
    if not path.is_file():
        raise ModelMissing("Modèle non entraîné. Lancer : python -m pdf_nlp_assistant.course.train vectors")
    return FastTextKeyedVectors.load(str(path))


def word_vector(word: str, algo: str):
    word = word.lower().strip()
    _, index, unit = _vectors()[algo]
    if word in index:
        return unit[index[word]]
    if algo == "fasttext":
        vector = _fasttext()[word]
        return vector / max(float(np.linalg.norm(vector)), 1e-9)
    return None


def neighbors(word: str, count: int = 8) -> dict:
    out = {}
    for algo, (words, index, unit) in _vectors().items():
        vector = word_vector(word, algo)
        if vector is None:
            out[algo] = {"known": False, "words": []}
            continue
        scores = unit @ vector
        best = [i for i in np.argsort(-scores)[: count + 1] if words[i] != word.lower().strip()][:count]
        out[algo] = {"known": word.lower().strip() in index,
                     "words": [{"word": words[i], "score": round(float(scores[i]), 3)} for i in best]}
    return out


def similarity(a: str, b: str) -> dict:
    """Cosinus entre deux mots ou deux phrases (moyenne des vecteurs)."""
    from pdf_nlp_assistant.course.vectors import cosine, sentence_vector

    out = {}
    for algo in _vectors():
        u, v = (sentence_vector(t, lambda w, k=algo: word_vector(w, k)) for t in (a, b))
        out[algo] = None if u is None or v is None else round(cosine(u, v), 4)
    return out


@lru_cache(maxsize=1)
def _spam():
    import joblib

    path = MODELS / FILES["spam"]
    if not path.is_file():
        raise ModelMissing("Modèle non entraîné. Lancer : python -m pdf_nlp_assistant.course.train spam")
    return joblib.load(path)  # fichier créé par notre propre script


def spam(text: str) -> dict:
    data = _spam()
    vectorizer, classifier = data["pipeline"][0], data["pipeline"][-1]
    row = vectorizer.transform([text])
    names = vectorizer.get_feature_names_out()
    weights = classifier.coef_[0] if hasattr(classifier, "coef_") else np.diff(classifier.feature_log_prob_, axis=0)[0]
    parts = sorted(((names[i], float(v * weights[i])) for i, v in zip(row.indices, row.data)), key=lambda p: -abs(p[1]))
    return {"model": data["name"], "spam": bool(data["pipeline"].predict([text])[0]),
            "reasons": [{"term": t, "weight": round(w, 3)} for t, w in parts[:8]]}
