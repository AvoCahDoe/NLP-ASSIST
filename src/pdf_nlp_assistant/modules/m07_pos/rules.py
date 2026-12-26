"""Transparent rule-based UPOS fallback for M07.

This is used only when no trained tagger is available for a language. It is
labelled ``heuristic_rules_v1`` and never presented as UD gold annotation.
"""

from __future__ import annotations

import re
import unicodedata

FRENCH_DETERMINERS = {
    "le", "la", "les", "l'", "un", "une", "des", "du", "de", "d'", "ce", "cet",
    "cette", "ces", "mon", "ma", "mes", "ton", "ta", "tes", "son", "sa", "ses",
    "notre", "nos", "votre", "vos", "leur", "leurs",
}
FRENCH_ADPOSITIONS = {
    "à", "au", "aux", "en", "dans", "sur", "sous", "avec", "sans", "par", "pour",
    "vers", "chez", "entre", "depuis", "pendant", "avant", "après", "de", "du",
}
FRENCH_PRONOUNS = {
    "je", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles", "me", "te",
    "se", "lui", "leur", "moi", "toi", "y", "en", "qui", "que", "quoi", "dont",
    "où", "celui", "celle", "ceux", "celles",
}
FRENCH_AUX = {"être", "avoir", "suis", "es", "est", "sommes", "êtes", "sont",
              "ai", "as", "a", "avons", "avez", "ont", "était", "étaient"}
FRENCH_CONJ = {"et", "ou", "mais", "donc", "or", "ni", "car"}
FRENCH_SCONJ = {"que", "qu'", "si", "comme", "lorsque", "puisque", "quoique"}
FRENCH_ADVERBS = {"ne", "pas", "plus", "moins", "très", "tout", "tous", "toute",
                  "toutes", "bien", "mal", "ici", "là", "hier", "aujourd'hui",
                  "demain", "souvent", "toujours", "jamais", "déjà", "encore"}

ENGLISH_DETERMINERS = {"the", "a", "an", "this", "that", "these", "those", "my",
                       "your", "his", "her", "its", "our", "their", "some", "any"}
ENGLISH_ADPOSITIONS = {"of", "to", "in", "on", "at", "by", "from", "with",
                       "without", "about", "against", "between", "into",
                       "through", "during", "before", "after", "above", "below"}
ENGLISH_PRONOUNS = {"i", "me", "my", "we", "our", "you", "your", "he", "him",
                    "his", "she", "her", "it", "its", "they", "them", "their",
                    "who", "whom", "whose", "which", "what", "this", "that"}
ENGLISH_AUX = {"am", "is", "are", "was", "were", "be", "been", "being", "have",
               "has", "had", "do", "does", "did", "will", "would", "can", "could",
               "shall", "should", "may", "might", "must"}
ENGLISH_CONJ = {"and", "or", "but", "nor", "for", "so", "yet"}
ENGLISH_SCONJ = {"that", "if", "because", "although", "while", "since", "unless", "whether"}
ENGLISH_ADVERBS = {"not", "very", "too", "also", "just", "only", "now", "then",
                   "here", "there", "when", "where", "why", "how", "often",
                   "always", "never", "already", "still", "again"}

ARABIC_DETERMINERS = {"ال"}
ARABIC_PREPOSITIONS = {"في", "من", "على", "إلى", "الى", "عن", "مع", "بين", "حتى",
                        "منذ", "خلال", "بعد", "قبل", "عند", "حول", "ضد", "لدى"}
ARABIC_PRONOUNS = {"هو", "هي", "هم", "هن", "أنا", "انا", "نحن", "أنت", "انت",
                    "أنتم", "هذا", "هذه", "ذلك", "تلك", "الذي", "التي", "الذين"}
ARABIC_CONJ = {"و", "أو", "او", "ثم", "بل", "لكن", "ف"}
ARABIC_PARTICLES = {"قد", "لقد", "لا", "لم", "لن", "ما", "إن", "ان", "أن", "هل", "أ", "ا"}
ARABIC_AUX = {"كان", "كانت", "يكون", "تكون", "أصبح", "اصبح", "ظل", "ليس"}


def _has_digit(token: str) -> bool:
    return any(char.isdigit() or unicodedata.category(char) == "Nd" for char in token)


def heuristic_upos(token: str, language: str | None) -> str:
    if not token or not token.strip():
        return "X"
    if all(unicodedata.category(char).startswith("P") for char in token):
        return "PUNCT"
    if token.startswith(("http://", "https://", "www.")) or "@" in token:
        return "SYM"
    if _has_digit(token):
        return "NUM"
    lowered = token.casefold()
    if language == "fr":
        if lowered in FRENCH_DETERMINERS:
            return "DET"
        if lowered in FRENCH_ADPOSITIONS:
            return "ADP"
        if lowered in FRENCH_PRONOUNS:
            return "PRON"
        if lowered in FRENCH_AUX:
            return "AUX"
        if lowered in FRENCH_CONJ:
            return "CCONJ"
        if lowered in FRENCH_SCONJ:
            return "SCONJ"
        if lowered in FRENCH_ADVERBS:
            return "ADV"
        if lowered.endswith(("er", "ir", "re", "é", "ée", "és", "ées", "ant", "é")):
            return "VERB"
        if lowered.endswith(("tion", "sion", "ment", "eur", "euse", "ité", "ance", "ence")):
            return "NOUN"
        if lowered.endswith(("eux", "euse", "ique", "able", "ible", "al", "ale", "ais", "aise")):
            return "ADJ"
        if lowered.endswith("ment"):
            return "ADV"
    elif language == "en":
        if lowered in ENGLISH_DETERMINERS:
            return "DET"
        if lowered in ENGLISH_ADPOSITIONS:
            return "ADP"
        if lowered in ENGLISH_PRONOUNS:
            return "PRON"
        if lowered in ENGLISH_AUX:
            return "AUX"
        if lowered in ENGLISH_CONJ:
            return "CCONJ"
        if lowered in ENGLISH_SCONJ:
            return "SCONJ"
        if lowered in ENGLISH_ADVERBS:
            return "ADV"
        if lowered.endswith("ing") or lowered.endswith("ed"):
            return "VERB"
        if lowered.endswith(("tion", "sion", "ness", "ment", "ity", "ship")):
            return "NOUN"
        if lowered.endswith(("ful", "ous", "able", "ible", "ive", "al", "ic")):
            return "ADJ"
        if lowered.endswith("ly"):
            return "ADV"
    elif language == "ar":
        if lowered in ARABIC_PREPOSITIONS:
            return "ADP"
        if lowered in ARABIC_PRONOUNS:
            return "PRON"
        if lowered in ARABIC_CONJ:
            return "CCONJ"
        if lowered in ARABIC_PARTICLES:
            return "PART"
        if lowered in ARABIC_AUX:
            return "AUX"
        if lowered in {"و", "ف", "ب", "ك", "ل"} and len(lowered) == 1:
            return "CCONJ" if lowered in {"و", "ف"} else "ADP"
        if lowered.endswith("ون") or lowered.endswith("ات"):
            return "NOUN"
        if lowered.startswith("ال") and len(lowered) > 3:
            return "NOUN"
        if lowered.startswith(("ي", "ت", "ن", "أ", "ا")) and len(lowered) > 3:
            return "VERB"
    if token[:1].isupper():
        return "PROPN"
    return "NOUN"


__all__ = ["heuristic_upos"]
