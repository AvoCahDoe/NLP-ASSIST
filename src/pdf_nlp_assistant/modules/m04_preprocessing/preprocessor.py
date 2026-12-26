"""M04 - complete, offline multilingual preprocessing pipeline."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.core.errors import TextTooLongError, UnsupportedLanguageError
from pdf_nlp_assistant.core.settings import AppSettings, LinguisticSettings
from pdf_nlp_assistant.modules.m04_preprocessing.normalize import (
    ARABIC_LETTER_RE,
    count_arabic_letters,
    count_latin_letters,
    expand_abbreviations,
    find_abbreviations,
    find_emails,
    find_emojis,
    find_urls,
    normalize_for_language,
    normalize_numbers,
    normalize_unicode,
    normalize_whitespace,
    remove_punctuation_chars,
    strip_control_chars,
)
from pdf_nlp_assistant.modules.m04_preprocessing.stem_lemma import (
    lemmatize_token,
    nltk_status,
    stem_token,
    wordnet_status,
)
from pdf_nlp_assistant.modules.m04_preprocessing.stopwords import stopwords_for
from pdf_nlp_assistant.modules.m04_preprocessing.tokenize import (
    attach_tokens_to_sentences,
    split_sentences,
    tokenize_words,
)

SUPPORTED_LANGUAGES = {"ar", "fr", "en"}

FRENCH_LEXICAL_MARKERS = {
    "bonjour",
    "merci",
    "oui",
    "non",
    "monsieur",
    "madame",
    "mademoiselle",
    "président",
    "president",
    "français",
    "francais",
    "france",
    "république",
    "republique",
    "gouvernement",
    "ministre",
    "entreprise",
    "société",
    "societe",
    "développement",
    "developpement",
    "recherche",
    "université",
    "universite",
}
ENGLISH_LEXICAL_MARKERS = {
    "hello",
    "thanks",
    "yes",
    "no",
    "mister",
    "president",
    "france",
    "english",
    "government",
    "minister",
    "company",
    "society",
    "development",
    "research",
    "university",
    "the",
    "and",
    "of",
    "to",
}


class PreprocessOptions(BaseModel):
    """Options for M04. Defaults are safe and reversible."""

    model_config = ConfigDict(extra="forbid")

    remove_stopwords: bool = False
    case_fold: bool = True
    remove_diacritics: bool = True
    normalize_alef: bool = True
    normalize_ya: bool = True
    normalize_ta_marbuta: bool = False
    normalize_hamza: bool = False
    remove_punctuation: bool = False
    normalize_numbers: bool = True
    expand_abbreviations: bool = False
    stemming: bool = True
    lemmatization: bool = True
    use_wordnet: bool = True
    custom_stopwords: list[str] = Field(default_factory=list)


def _script_of(text: str) -> str:
    arabic = count_arabic_letters(text)
    latin = count_latin_letters(text)
    if arabic and latin and min(arabic, latin) / max(arabic, latin) >= 0.2:
        return "mixed"
    if arabic > latin:
        return "arabic"
    if latin:
        return "latin"
    return "unknown"


def _guess_language(text: str) -> str | None:
    """Cheap script/stopword guess used only by M04's ``auto`` mode.

    M05 is the authoritative language detector; this helper avoids a circular
    import and keeps preprocessing usable on its own.
    """

    if not text.strip():
        return None
    script = _script_of(text)
    if script == "arabic":
        return "ar"
    if script == "mixed":
        return "mixed"
    if script != "latin":
        return None
    tokens = [str(token["text"]).lower() for token in tokenize_words(text, None) if token["is_word"]]
    fr_stop = sum(1 for token in tokens if token in stopwords_for("fr"))
    en_stop = sum(1 for token in tokens if token in stopwords_for("en"))
    fr_markers = sum(1 for token in tokens if token in FRENCH_LEXICAL_MARKERS)
    en_markers = sum(1 for token in tokens if token in ENGLISH_LEXICAL_MARKERS)
    if fr_stop + fr_markers > en_stop + en_markers:
        return "fr"
    if en_stop + en_markers > fr_stop + fr_markers:
        return "en"
    if any(char in text for char in "àâäçéèêëîïôöùûüÿœæ"):
        return "fr"
    return "en"


def _normalize_token(token: str, language: str | None, options: PreprocessOptions) -> str:
    if not token:
        return token
    if language == "mixed":
        if ARABIC_LETTER_RE.search(token):
            return normalize_for_language(
                token,
                "ar",
                case_fold=options.case_fold,
                remove_diacritics=options.remove_diacritics,
                normalize_alef=options.normalize_alef,
                normalize_ya=options.normalize_ya,
                normalize_ta_marbuta=options.normalize_ta_marbuta,
                normalize_hamza=options.normalize_hamza,
                numbers=options.normalize_numbers,
            )
        return normalize_for_language(
            token,
            "en",
            case_fold=options.case_fold,
            numbers=options.normalize_numbers,
        )
    return normalize_for_language(
        token,
        language,
        case_fold=options.case_fold,
        remove_diacritics=options.remove_diacritics,
        normalize_alef=options.normalize_alef,
        normalize_ya=options.normalize_ya,
        normalize_ta_marbuta=options.normalize_ta_marbuta,
        normalize_hamza=options.normalize_hamza,
        numbers=options.normalize_numbers,
    )


class TextPreprocessor:
    """Offline preprocessing for Arabic, French, English and mixed text."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        limits: LinguisticSettings | None = None,
    ) -> None:
        self.settings = settings
        self.limits = limits or (settings.linguistic if settings is not None else LinguisticSettings())

    def _validate(self, text: str, language: str | None) -> None:
        if len(text) > self.limits.max_text_chars:
            raise TextTooLongError(
                f"Texte trop long pour l'analyse linguistique: {len(text)} caracteres "
                f"(limite {self.limits.max_text_chars}).",
                details={
                    "char_count": len(text),
                    "max_text_chars": self.limits.max_text_chars,
                },
            )
        if language not in (None, "auto", "mixed", *SUPPORTED_LANGUAGES):
            raise UnsupportedLanguageError(
                f"Langue non supportee: {language!r}. Langues disponibles: ar, fr, en.",
                details={"language": language, "supported": sorted(SUPPORTED_LANGUAGES)},
            )

    def _resolve_language(self, text: str, language: str | None) -> tuple[str | None, str]:
        if language in (None, "auto"):
            return _guess_language(text), "heuristic"
        return language, "explicit"

    def run(
        self,
        text: str | None,
        *,
        language: str | None = "auto",
        options: PreprocessOptions | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        original = text or ""
        if not isinstance(original, str):
            original = str(original)
        self._validate(original, language)
        parsed = (
            options
            if isinstance(options, PreprocessOptions)
            else PreprocessOptions.model_validate(options or {})
        )
        resolved, source = self._resolve_language(original, language)
        warnings: list[str] = []
        transformations: list[str] = ["unicode_nfc", "control_chars_removed", "whitespace_normalized"]

        if not original.strip():
            warnings.append("EMPTY_TEXT: aucun caractere exploitable.")
        elif len(original.strip()) < self.limits.min_language_chars:
            warnings.append(
                "SHORT_TEXT: texte tres court, les statistiques linguistiques sont fragiles."
            )
        if resolved is None:
            warnings.append("LANGUAGE_UNKNOWN: aucun indice de script ou de lexique.")
        if resolved == "mixed":
            warnings.append(
                "MIXED_LANGUAGE: normalisation appliquee token par token (arabe vs latin)."
            )

        unicode_text = normalize_unicode(original)
        without_controls = strip_control_chars(unicode_text)
        cleaned = normalize_whitespace(without_controls)
        if parsed.expand_abbreviations:
            cleaned, applied = expand_abbreviations(cleaned, resolved if resolved in SUPPORTED_LANGUAGES else None)
            if applied:
                transformations.append("abbreviations_expanded")
        if parsed.remove_punctuation:
            cleaned = normalize_whitespace(remove_punctuation_chars(cleaned))
            transformations.append("punctuation_removed")

        lexical_language = resolved if resolved in SUPPORTED_LANGUAGES else None
        if resolved == "mixed":
            normalized = normalize_numbers(cleaned)
            transformations.append("numbers_normalized")
        else:
            normalized = normalize_for_language(
                cleaned,
                lexical_language,
                case_fold=parsed.case_fold,
                remove_diacritics=parsed.remove_diacritics,
                normalize_alef=parsed.normalize_alef,
                normalize_ya=parsed.normalize_ya,
                normalize_ta_marbuta=parsed.normalize_ta_marbuta,
                normalize_hamza=parsed.normalize_hamza,
                numbers=parsed.normalize_numbers,
            )
            if parsed.normalize_numbers:
                transformations.append("numbers_normalized")
            if lexical_language == "ar":
                if parsed.remove_diacritics:
                    transformations.append("arabic_diacritics_removed")
                if parsed.normalize_alef:
                    transformations.append("arabic_alef_normalized")
                if parsed.normalize_ya:
                    transformations.append("arabic_ya_normalized")
                if parsed.normalize_ta_marbuta:
                    transformations.append("arabic_ta_marbuta_normalized")
                if parsed.normalize_hamza:
                    transformations.append("arabic_hamza_normalized")
                if parsed.remove_diacritics or parsed.normalize_alef or parsed.normalize_ya:
                    transformations.append("arabic_tatweel_removed")
            elif parsed.case_fold:
                transformations.append("case_folded")

        tokens = tokenize_words(original, lexical_language)
        stemmer_state = stem_token("test", lexical_language)
        custom_stopwords = {word.casefold() for word in parsed.custom_stopwords}
        default_stopwords = stopwords_for(lexical_language)
        stopword_count = 0
        for token in tokens:
            normalized_token = _normalize_token(str(token["text"]), resolved, parsed)
            token["normalized"] = normalized_token
            is_stopword = normalized_token.casefold() in default_stopwords or normalized_token.casefold() in custom_stopwords
            token["is_stopword"] = bool(is_stopword)
            if is_stopword:
                stopword_count += 1
            token_language = lexical_language
            if resolved == "mixed":
                token_language = "ar" if ARABIC_LETTER_RE.search(str(token["text"])) else None
            if parsed.stemming and token["is_word"] and not token["is_elision"]:
                token["stems"] = stem_token(normalized_token, token_language)
            else:
                token["stems"] = {"porter": None, "snowball": None, "lancaster": None, "primary": None}
            if parsed.lemmatization and token["is_word"] and not token["is_elision"]:
                lemma_info = lemmatize_token(
                    normalized_token,
                    token_language,
                    use_wordnet=parsed.use_wordnet,
                )
                token["lemma"] = lemma_info["lemma"]
                token["lemma_source"] = lemma_info["source"]
                token["wordnet_available"] = lemma_info["wordnet_available"]
            else:
                token["lemma"] = None
                token["lemma_source"] = "none"
                token["wordnet_available"] = bool(wordnet_status()["available"])

        tokens_filtered = [
            token
            for token in tokens
            if not (token["is_stopword"] and parsed.remove_stopwords)
            and not (token["is_punct"] and parsed.remove_punctuation)
        ]

        sentences = split_sentences(original, lexical_language)
        attach_tokens_to_sentences(sentences, tokens)

        if parsed.stemming and not nltk_status()["available"]:
            warnings.append(
                "NLTK_NOT_INSTALLED: les radicaux Porter/Snowball/Lancaster sont indisponibles."
            )
        if (
            parsed.lemmatization
            and lexical_language == "en"
            and not wordnet_status()["available"]
        ):
            warnings.append(
                "WORDNET_CORPUS_UNAVAILABLE: lemmatisation anglaise par regles, pas par WordNet."
            )
        if stemmer_state and stemmer_state.get("primary") is None and parsed.stemming and original.strip():
            warnings.append(
                "STEMMERS_UNAVAILABLE: aucun stemmer n'a pu etre charge pour cette langue."
            )

        urls = find_urls(original)
        emails = find_emails(original)
        emojis = find_emojis(original)
        abbreviations = [
            {"text": item.text, "start": item.start, "end": item.end, "expansion": item.expansion}
            for item in find_abbreviations(
                original, lexical_language if lexical_language else resolved
            )
        ]

        words = [token for token in tokens if token["is_word"]]
        statistics = {
            "char_count": len(original),
            "cleaned_char_count": len(cleaned),
            "normalized_char_count": len(normalized),
            "token_count": len(tokens),
            "word_count": len(words),
            "unique_word_count": len({str(token["normalized"]).casefold() for token in words}),
            "sentence_count": len(sentences),
            "punctuation_count": sum(1 for token in tokens if token["is_punct"]),
            "number_count": sum(1 for token in tokens if token["is_number"]),
            "url_count": len(urls),
            "email_count": len(emails),
            "emoji_count": len(emojis),
            "stopword_count": stopword_count,
            "abbreviation_count": len(abbreviations),
            "arabic_char_count": count_arabic_letters(original),
            "latin_char_count": count_latin_letters(original),
        }

        return {
            "schema_version": "1.0",
            "module": "M04",
            "language": resolved,
            "language_source": source,
            "script": _script_of(original),
            "original": original,
            "cleaned": cleaned,
            "normalized": normalized,
            "tokens": tokens,
            "tokens_filtered": tokens_filtered,
            "sentences": sentences,
            "urls": urls,
            "emails": emails,
            "emojis": emojis,
            "abbreviations": abbreviations,
            "statistics": statistics,
            "transformations": transformations,
            "options": parsed.model_dump(mode="json"),
            "resources": {
                "nltk": nltk_status(),
                "wordnet": wordnet_status(),
            },
            "warnings": warnings,
        }


__all__ = ["PreprocessOptions", "TextPreprocessor", "SUPPORTED_LANGUAGES"]
