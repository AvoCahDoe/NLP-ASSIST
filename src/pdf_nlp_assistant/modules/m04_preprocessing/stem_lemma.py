"""Stemming and lemmatisation demonstrations for M04.

NLTK stemmers are real algorithms and work without downloaded corpora.
WordNet lemmatisation is used only when the WordNet corpus is already present;
otherwise a clearly labelled rule-based fallback is returned. No corpus is
downloaded automatically.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

_NLTK_STATE: dict[str, Any] = {"checked": False, "available": False, "error": None}
_WORDNET_STATE: dict[str, Any] = {"checked": False, "available": False, "error": None}

PORTER = None
LANCASTER = None
SNOWBALL: dict[str, Any] = {}

ENGLISH_IRREGULAR_LEMMAS = {
    "am": "be",
    "is": "be",
    "are": "be",
    "was": "be",
    "were": "be",
    "been": "be",
    "being": "be",
    "has": "have",
    "had": "have",
    "having": "have",
    "does": "do",
    "did": "do",
    "doing": "do",
    "went": "go",
    "gone": "go",
    "children": "child",
    "men": "man",
    "women": "woman",
    "people": "person",
    "teeth": "tooth",
    "feet": "foot",
    "mice": "mouse",
    "better": "good",
    "best": "good",
    "worse": "bad",
    "worst": "bad",
}

FRENCH_IRREGULAR_LEMMAS = {
    "suis": "être",
    "es": "être",
    "est": "être",
    "sommes": "être",
    "êtes": "être",
    "sont": "être",
    "étais": "être",
    "était": "être",
    "étions": "être",
    "étaient": "être",
    "été": "être",
    "ai": "avoir",
    "as": "avoir",
    "a": "avoir",
    "avons": "avoir",
    "avez": "avoir",
    "ont": "avoir",
    "avais": "avoir",
    "avait": "avoir",
    "avaient": "avoir",
    "eu": "avoir",
    "vais": "aller",
    "vas": "aller",
    "va": "aller",
    "allons": "aller",
    "allez": "aller",
    "vont": "aller",
    "allé": "aller",
    "allée": "aller",
    "fais": "faire",
    "fait": "faire",
    "faisons": "faire",
    "faites": "faire",
    "font": "faire",
    "peux": "pouvoir",
    "peut": "pouvoir",
    "pouvons": "pouvoir",
    "pouvez": "pouvoir",
    "peuvent": "pouvoir",
    "veux": "vouloir",
    "veut": "vouloir",
    "voulons": "vouloir",
    "voulez": "vouloir",
    "veulent": "vouloir",
    "viens": "venir",
    "vient": "venir",
    "venons": "venir",
    "venez": "venir",
    "viennent": "venir",
    "vois": "voir",
    "voit": "voir",
    "voyons": "voir",
    "voyez": "voir",
    "voient": "voir",
    "dis": "dire",
    "dit": "dire",
    "disons": "dire",
    "dites": "dire",
    "disent": "dire",
}

FRENCH_FEMININE_ENDINGS = ("ée", "ées", "euse", "euses", "elle", "elles", "ienne", "iennes")
FRENCH_PLURAL_ENDINGS = ("s", "x")


def nltk_status() -> dict[str, object]:
    """Report whether NLTK (and its stemmers) can really be imported."""

    if not _NLTK_STATE["checked"]:
        _NLTK_STATE["checked"] = True
        try:
            import nltk  # noqa: F401

            _NLTK_STATE["available"] = True
            _NLTK_STATE["version"] = getattr(nltk, "__version__", None)
        except Exception as exc:  # pragma: no cover - environment defence
            _NLTK_STATE["available"] = False
            _NLTK_STATE["error"] = f"{type(exc).__name__}: {exc}"
    return {
        "available": bool(_NLTK_STATE["available"]),
        "version": _NLTK_STATE.get("version"),
        "error": _NLTK_STATE.get("error"),
    }


def wordnet_status() -> dict[str, object]:
    """Check for a *local* WordNet corpus; never downloads one."""

    if not _WORDNET_STATE["checked"]:
        _WORDNET_STATE["checked"] = True
        if not nltk_status()["available"]:
            _WORDNET_STATE["available"] = False
            _WORDNET_STATE["error"] = "NLTK_NOT_INSTALLED"
            return _WORDNET_STATE
        try:
            import nltk

            for candidate in ("corpora/wordnet", "corpora/wordnet.zip"):
                try:
                    nltk.data.find(candidate)
                    _WORDNET_STATE["available"] = True
                    _WORDNET_STATE["path"] = candidate
                    break
                except LookupError:
                    continue
            if not _WORDNET_STATE["available"]:
                _WORDNET_STATE["error"] = "WORDNET_CORPUS_NOT_FOUND"
        except Exception as exc:  # pragma: no cover - environment defence
            _WORDNET_STATE["available"] = False
            _WORDNET_STATE["error"] = f"{type(exc).__name__}: {exc}"
    return {
        "available": bool(_WORDNET_STATE["available"]),
        "path": _WORDNET_STATE.get("path"),
        "error": _WORDNET_STATE.get("error"),
    }


def _load_stemmers() -> None:
    global PORTER, LANCASTER
    if PORTER is not None or not nltk_status()["available"]:
        return
    try:
        from nltk.stem import LancasterStemmer, PorterStemmer, SnowballStemmer

        PORTER = PorterStemmer()
        LANCASTER = LancasterStemmer()
        for language in ("english", "french", "arabic", "porter"):
            try:
                SNOWBALL[language] = SnowballStemmer(language)
            except Exception:  # pragma: no cover - algorithm unavailable
                SNOWBALL[language] = None
    except Exception:  # pragma: no cover - environment defence
        PORTER = None
        LANCASTER = None


def _snowball_language(language: str | None) -> str | None:
    return {"en": "english", "fr": "french", "ar": "arabic"}.get(language or "")


def stem_token(token: str, language: str | None) -> dict[str, str | None]:
    """Return Porter/Snowball/Lancaster stems, or null when not applicable.

    Porter and Lancaster are English-only algorithms. Snowball has compatible
    configurations for Arabic, French and English. Returning ``None`` is more
    honest than silently applying an English stemmer to French or Arabic.
    """

    if not token or not token.strip():
        return {"porter": None, "snowball": None, "lancaster": None, "primary": None}
    _load_stemmers()
    result: dict[str, str | None] = {
        "porter": None,
        "snowball": None,
        "lancaster": None,
        "primary": None,
    }
    try:
        if language == "en" and PORTER is not None:
            result["porter"] = PORTER.stem(token)
        if language == "en" and LANCASTER is not None:
            result["lancaster"] = LANCASTER.stem(token)
        snowball_name = _snowball_language(language)
        if snowball_name and SNOWBALL.get(snowball_name) is not None:
            result["snowball"] = SNOWBALL[snowball_name].stem(token)
    except Exception:  # pragma: no cover - defensive, never break preprocessing
        pass
    result["primary"] = result["snowball"] or result["porter"] or result["lancaster"]
    return result


def _english_rule_lemma(word: str) -> str:
    lowered = word.lower()
    if lowered in ENGLISH_IRREGULAR_LEMMAS:
        return ENGLISH_IRREGULAR_LEMMAS[lowered]
    if len(lowered) <= 3:
        return lowered
    if lowered.endswith("ies") and len(lowered) > 4:
        return lowered[:-3] + "y"
    if lowered.endswith(("ches", "shes", "xes", "zes", "ses")):
        return lowered[:-2]
    if lowered.endswith("s") and not lowered.endswith(("ss", "us", "is")):
        return lowered[:-1]
    if lowered.endswith("ing") and len(lowered) > 5:
        return lowered[:-3]
    if lowered.endswith("ed") and len(lowered) > 4:
        return lowered[:-2]
    if lowered.endswith("er") and len(lowered) > 4:
        return lowered[:-2]
    if lowered.endswith("est") and len(lowered) > 5:
        return lowered[:-3]
    return lowered


def _french_rule_lemma(word: str) -> str:
    lowered = word.lower()
    if lowered in FRENCH_IRREGULAR_LEMMAS:
        return FRENCH_IRREGULAR_LEMMAS[lowered]
    if len(lowered) <= 3:
        return lowered
    for ending in FRENCH_FEMININE_ENDINGS:
        if lowered.endswith(ending) and len(lowered) > len(ending) + 2:
            base = lowered[: -len(ending)]
            if ending in {"ée", "ées"}:
                return base + "é"
            return base
    if lowered.endswith("aux") and len(lowered) > 4:
        return lowered[:-3] + "al"
    for ending in FRENCH_PLURAL_ENDINGS:
        if lowered.endswith(ending) and len(lowered) > 3:
            return lowered[:-1]
    return lowered


def _arabic_rule_lemma(word: str) -> str:
    value = word
    if len(value) <= 2:
        return value
    # Definite article, optionally preceded by a conjunction/preposition.
    if len(value) > 4 and value.startswith("ال"):
        value = value[2:]
    elif len(value) > 5 and value[0] in {"و", "ف", "ب", "ك", "ل"} and value[1:3] == "ال":
        value = value[3:]
    # Common sound plural / feminine endings.
    for ending in ("ون", "ين", "ات"):
        if value.endswith(ending) and len(value) > len(ending) + 2:
            value = value[: -len(ending)]
            break
    if value.endswith("ة") and len(value) > 3:
        value = value[:-1]
    return value


def _wordnet_pos(upos: str | None) -> str:
    return {
        "NOUN": "n",
        "VERB": "v",
        "ADJ": "a",
        "ADV": "r",
    }.get((upos or "").upper(), "n")


@lru_cache(maxsize=4096)
def _wordnet_lemma(word: str, pos: str) -> str | None:
    try:
        from nltk.corpus import wordnet
        from nltk.stem import WordNetLemmatizer

        lemmatizer = WordNetLemmatizer()
        return lemmatizer.lemmatize(word, pos=pos)  # type: ignore[arg-type]
    except Exception:  # pragma: no cover - corpus/algorithm defence
        return None


def lemmatize_token(
    token: str,
    language: str | None,
    *,
    upos: str | None = None,
    use_wordnet: bool = True,
) -> dict[str, object]:
    """Return a lemma and its provenance.

    ``source`` is one of ``wordnet``, ``rule_based_fallback`` or ``none``. The
    caller can therefore avoid presenting a fallback as WordNet output.
    """

    if not token or not token.strip():
        return {"lemma": None, "source": "none", "wordnet_available": False}
    wordnet = wordnet_status()
    if language == "en" and use_wordnet and wordnet["available"]:
        lemma = _wordnet_lemma(token.lower(), _wordnet_pos(upos))
        if lemma:
            return {
                "lemma": lemma,
                "source": "wordnet",
                "wordnet_available": True,
                "wordnet_pos": _wordnet_pos(upos),
            }
    if language == "en":
        lemma = _english_rule_lemma(token)
    elif language == "fr":
        lemma = _french_rule_lemma(token)
    elif language == "ar":
        lemma = _arabic_rule_lemma(token)
    else:
        lemma = token.lower()
    return {
        "lemma": lemma,
        "source": "rule_based_fallback",
        "wordnet_available": bool(wordnet["available"]),
    }


def stemming_status(language: str | None = None) -> dict[str, object]:
    nltk = nltk_status()
    _load_stemmers()
    return {
        "nltk": nltk,
        "porter_available": PORTER is not None,
        "lancaster_available": LANCASTER is not None,
        "snowball_languages": sorted(name for name, stemmer in SNOWBALL.items() if stemmer),
        "language": language,
        "wordnet": wordnet_status(),
        "spacy_lemmatizer": {
            "available": False,
            "reason": "A trained spaCy pipeline with a lemmatizer is not installed; blank pipelines have no lemmatizer.",
        },
    }


__all__ = [
    "stem_token",
    "lemmatize_token",
    "nltk_status",
    "wordnet_status",
    "stemming_status",
]
