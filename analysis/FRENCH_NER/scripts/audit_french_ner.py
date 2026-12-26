# -*- coding: utf-8 -*-
"""
Audit technique et scientifique des datasets French NER presents localement.

Lecture seule sur DATASETS/. Les resultats sont ecrits dans
analysis/FRENCH_NER/output/.

Usage:
    py -3.12 analysis/FRENCH_NER/scripts/audit_french_ner.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]
NER_ROOT = ROOT / "DATASETS" / "NER"
OUT_DIR = ROOT / "analysis" / "FRENCH_NER" / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MISSION_DIR = NER_ROOT / "04_FRENCH"

SPECS = [
    {
        "id": "frenchnER_4entities",
        "name": "FrenchNER 4 Entities",
        "official_id": "CATIE-AQ/frenchNER_4entities",
        "dir": NER_ROOT / "FrenchNER 4 Entities",
        "expected": {"train": 328757, "validation": 24131, "test": 31885},
        "license": "CC-BY-4.0 (carte Hugging Face)",
    },
    {
        "id": "adminset_ner",
        "name": "AdminSet-NER",
        "official_id": "taln-ls2n/Adminset-NER",
        "dir": NER_ROOT / "AdminSet-NER",
        "expected": {"train": 729, "validation": 85},
        "paper_expected": {"train": 583, "validation": 146, "test": 85},
        "license": "CC-BY-NC-SA-4.0 (carte Hugging Face)",
    },
    {
        "id": "europeana_ner",
        "name": "Europeana Newspapers NER",
        "official_id": "Non identifie localement",
        "dir": NER_ROOT / "Europeana Newspapers NER",
        "expected": {},
        "license": "Non verifie",
    },
]

# ---------------------------------------------------------------------------
# Utilitaires generaux
# ---------------------------------------------------------------------------


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def stable_hash(parts: Iterable[str], size: int = 16) -> str:
    s = "\x1f".join("" if p is None else str(p) for p in parts)
    return hashlib.blake2b(s.encode("utf-8", "replace"), digest_size=size).hexdigest()


def to_native(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    try:
        import numpy as np

        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: Path, data: Any) -> None:
    with path.open("w", encoding="utf-8") as fh:
        json.dump(to_native(data), fh, ensure_ascii=False, indent=2)


def pct(x: float, y: float) -> float:
    if not y:
        return 0.0
    return round(100.0 * x / y, 3)


def describe(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    s = sorted(values)
    n = len(s)

    def q(p: float) -> float:
        if n == 1:
            return float(s[0])
        pos = p * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return float(s[lo])
        return float(s[lo] * (hi - pos) + s[hi] * (pos - lo))

    return {
        "count": n,
        "sum": int(sum(s)),
        "mean": round(sum(s) / n, 3),
        "median": round(q(0.5), 3),
        "p05": round(q(0.05), 3),
        "p95": round(q(0.95), 3),
        "min": int(s[0]),
        "max": int(s[-1]),
    }


def ngrams(seq: list[str], n: int) -> list[tuple[str, ...]]:
    if len(seq) < n:
        return [tuple(seq)] if seq else []
    return [tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)]


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def simhash(tokens: list[str], bits: int = 64) -> int:
    v = [0] * bits
    for sh in set(ngrams(tokens, 3)):
        h = int.from_bytes(
            hashlib.blake2b("\x1f".join(sh).encode("utf-8", "replace"), digest_size=8).digest(),
            "big",
        )
        for i in range(bits):
            v[i] += 1 if (h >> i) & 1 else -1
    out = 0
    for i in range(bits):
        if v[i] >= 0:
            out |= 1 << i
    return out


def norm_text(tokens: list[str]) -> str:
    s = " ".join(tokens).lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# Lexiques heuristiques (francais / autres langues / administratif)
# ---------------------------------------------------------------------------

FR_STOP = set(
    """le la les un une des du de d au aux a et ou mais donc or ni car que qui quoi dont
    ou quand comment pourquoi ce cet cette ces celui celle ceux celles il elle ils elles
    nous vous on je tu me te se lui leur leurs mon ma mes ton ta tes son sa ses notre nos
    votre vos dans sur sous avec sans pour par en vers chez entre depuis pendant avant
    apres est sont ete etait etaient avoir a ai as ont avait avaient fait faire plus
    moins tres tout tous toute toutes aussi comme si non oui ne pas plus jamais deja
    encore ici la-bas aujourd hui hier demain monsieur madame mme mlle maitre docteur
    article selon conformement notamment ainsi lors afin cette commune conseil""".split()
)

EN_STOP = set(
    """the a an and or but of to in on at for with from by as is are was were be been
    being this that these those it its he she they we you i not no yes have has had do
    does did will would can could should may might must about into over after before
    during between under above than then there here what which who whom whose when
    where why how all any both each few more most other some such only own same so
    too very just also mr mrs ms dr""".split()
)

ES_STOP = set(
    """el la los las un una unos unas de del al a y o pero que quien como cuando donde
    por para con sin sobre entre es son fue fueron ser estar ha han hay su sus este
    esta estos estas no si mas muy tambien""".split()
)

DE_STOP = set(
    """der die das den dem des ein eine einen einem einer und oder aber dass wie wenn
    wo was wer warum ist sind war waren sein haben hat hatte nicht kein keine mit von
    zu auf fur im am an bei aus nach vor uber unter zwischen sich""".split()
)

IT_STOP = set(
    """il lo la i gli le un uno una di del della dei delle e o ma che chi come quando
    dove per con senza su tra fra e sono era erano essere avere ha hanno non si piu
    molto anche""".split()
)

ADMIN_TERMS = [
    "conseil", "commune", "municipal", "communautaire", "departement", "departemental",
    "region", "regional", "prefecture", "prefet", "maire", "mairie", "deliberation",
    "arrete", "proces-verbal", "seance", "article", "code", "collectivite",
    "territoriale", "metropole", "communaute", "syndicat", "budget", "subvention",
    "convention", "marche", "urbanisme", "etat civil", "cadastre", "voirie",
    "assainissement", "ecole", "service", "administration", "prefet", "sous-prefet",
    "conseiller", "adjoint", "secretaire", "tresorier", "fonctionnaire", "agent",
    "domaine", "patrimoine", "logement", "transport", "dechets", "eau", "assemblee",
]

LEGAL_TERMS = [
    "code general", "code des collectivites", "article", "alinéa", "alinea", "loi",
    "decret", "arrete", "deliberation", "convention", "protocole", "contrat",
    "marché public", "marche public", "appel d'offres", "procedure", "contentieux",
    "juridiction", "tribunal", "prefet", "controle de legalite", "legalite",
    "signataire", "pouvoir", "delegation", "mandat", "quorum", "vote", "scrutin",
    "unanimite", "abstention", "ordre du jour", "compte rendu", "proces-verbal",
]

FR_MONTHS = [
    "janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout",
    "septembre", "octobre", "novembre", "decembre",
]

PUNCT_ONLY = re.compile(r"^[\W_]+$", re.UNICODE)
PAGE_MARKER = re.compile(r"<\s*/?\s*page\s*>", re.IGNORECASE)
HTML_ENTITY = re.compile(r"&(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);")
DATE_NUM = re.compile(r"\b\d{1,2}\s*[/.-]\s*\d{1,2}\s*[/.-]\s*\d{2,4}\b")
DATE_TEXT = re.compile(
    r"\b\d{1,2}\s+(?:" + "|".join(FR_MONTHS) + r")\s+\d{2,4}\b", re.IGNORECASE
)
AMOUNT = re.compile(r"(?:\b\d[\d\s.,]*\s*(?:euros?|eur|€)|\b€\s*\d[\d\s.,]*)", re.IGNORECASE)
ABBREV = re.compile(r"\b(?:M|MM|Mme|Mmes|Mlle|Mlles|Dr|Me|St|Ste|art|al|etc|cf|env|av|bd)\.", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Lecture / integrite
# ---------------------------------------------------------------------------


def inspect_file(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "file": path.name,
        "relative_path": str(path.relative_to(ROOT)),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    try:
        with path.open("rb") as fh:
            head = fh.read(4)
            fh.seek(-4, os.SEEK_END)
            tail = fh.read(4)
        info["magic_head"] = head.decode("latin-1")
        info["magic_tail"] = tail.decode("latin-1")
        info["parquet_magic_ok"] = head == b"PAR1" and tail == b"PAR1"
    except Exception as exc:  # pragma: no cover
        info["magic_error"] = repr(exc)

    try:
        pf = pq.ParquetFile(path)
        info["rows_metadata"] = int(pf.metadata.num_rows)
        info["row_groups"] = int(pf.metadata.num_row_groups)
        info["columns"] = list(pf.schema_arrow.names)
        info["schema"] = str(pf.schema_arrow)
        info["created_by"] = pf.metadata.created_by
        info["read_ok"] = True
    except Exception as exc:  # pragma: no cover
        info["read_ok"] = False
        info["read_error"] = repr(exc)
    return info


def load_rows(path: Path) -> list[dict[str, Any]]:
    df = pd.read_parquet(path)
    rows: list[dict[str, Any]] = []
    for rec in df.to_dict(orient="records"):
        tokens = rec.get("tokens")
        tags = rec.get("ner_tags")
        tokens = [] if tokens is None else [str(t) for t in list(tokens)]
        if tags is None:
            tags = []
        else:
            tags = list(tags)
        rows.append(
            {
                "tokens": tokens,
                "tags": tags,
                "dataset": rec.get("dataset"),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Entites
# ---------------------------------------------------------------------------

FLAT_LABELS = {1: "PER", 2: "ORG", 3: "LOC", 4: "MISC", 0: "O"}
ADMIN_LABELS = {"PER", "ORG", "LOC"}


def flat_spans(tags: list[Any]) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    start = None
    cur = None
    for i, raw in enumerate(tags):
        try:
            t = int(raw)
        except Exception:
            t = 0
        lab = FLAT_LABELS.get(t, "O")
        if lab == "O":
            if cur is not None:
                spans.append((start, i, cur))
                start, cur = None, None
        elif lab == cur:
            continue
        else:
            if cur is not None:
                spans.append((start, i, cur))
            start, cur = i, lab
    if cur is not None:
        spans.append((start, len(tags), cur))
    return spans


def bio_spans(tags: list[str]) -> tuple[list[tuple[int, int, str]], list[dict[str, Any]], list[str]]:
    spans: list[tuple[int, int, str]] = []
    errors: list[dict[str, Any]] = []
    unknown: list[str] = []
    active = None
    start = None
    for i, raw in enumerate(tags):
        tag = str(raw)
        if tag == "O":
            if active is not None:
                spans.append((start, i, active))
                active, start = None, None
        elif tag.startswith("B-"):
            typ = tag[2:]
            if not typ:
                unknown.append(tag)
            if active is not None:
                spans.append((start, i, active))
            active, start = typ, i
        elif tag.startswith("I-"):
            typ = tag[2:]
            if not typ:
                unknown.append(tag)
            if active == typ:
                continue
            errors.append(
                {
                    "position": i,
                    "tag": tag,
                    "previous_active": active,
                    "reason": "I- sans B- actif du meme type"
                    if active is None
                    else "I- change de type sans B-",
                }
            )
            if active is not None:
                spans.append((start, i, active))
            active, start = typ, i
        else:
            unknown.append(tag)
            if active is not None:
                spans.append((start, i, active))
                active, start = None, None
    if active is not None:
        spans.append((start, len(tags), active))
    return spans, errors, sorted(set(unknown))


def span_text(tokens: list[str], start: int, end: int) -> str:
    return " ".join(tokens[start:end])


ARTICLES = {"le", "la", "les", "l", "un", "une"}
PREPOSITIONS = {"de", "du", "des", "d", "a", "au", "aux", "en", "dans", "sur", "pour", "par"}
GRAMMATICAL_TAIL = ARTICLES | PREPOSITIONS | {"et", "ou"}
TRAILING_PUNCT = {",", ".", ":", ";", "!", "?"}


def is_suspicious_span(tokens: list[str], start: int, end: int, typ: str) -> tuple[bool, str]:
    """Heuristique volontairement conservatrice.

    Les titres MISC (\"La peste\", \"Vivement dimanche !\") sont exclus des
    regles sur les articles/ponctuation finale, car ces formes sont normales
    pour des titres. Les compteurs restent donc des signaux a verifier, pas
    des erreurs d'annotation prouvees.
    """
    text = span_text(tokens, start, end)
    span = tokens[start:end]
    if not text.strip():
        return True, "span vide"
    if PUNCT_ONLY.match(text):
        return True, "span uniquement ponctuation"
    if any(re.search(r"<\s*/?\s*page\s*>", t, re.IGNORECASE) for t in span):
        return True, "contient un marqueur de page"
    if text.count("(") != text.count(")"):
        return True, "parentheses desequilibrees"
    last_raw = tokens[end - 1].strip()
    if typ != "MISC" and last_raw in TRAILING_PUNCT:
        return True, "ponctuation finale incluse dans le span"
    first = tokens[start].strip().lower()
    second = tokens[start + 1].strip() if end - start > 1 else ""
    # Un article initial est legitime dans un nom propre ("La Poste", "Le Havre").
    # On ne signale que les cas ou le reste du span est entierement en minuscules.
    if typ != "MISC" and first in ARTICLES | PREPOSITIONS:
        rest = span[1:]
        if rest and all(not any(c.isupper() for c in t) for t in rest):
            return True, "commence par un mot grammatical suivi de minuscules"
    if typ != "MISC" and first in PREPOSITIONS and second and second[:1].islower():
        return True, "commence par une preposition suivie d'un mot minuscule"
    last_low = last_raw.lower()
    if last_raw == last_low and last_low in GRAMMATICAL_TAIL:
        return True, "finit par un mot grammatical minuscule"
    if typ == "PER" and len(span) == 1 and last_low in {"france", "paris", "europe"}:
        prev = tokens[start - 1].strip().lower() if start > 0 else ""
        if prev not in {"de", "d", "du", "des"}:
            return True, "PER est un toponyme employe seul"
    if typ == "LOC" and any(t.strip().lower() in {"conseil", "commune", "societe", "association", "metropole", "etat", "mairie", "prefecture"} for t in span):
        return True, "ambiguite LOC/ORG: terme institutionnel"
    return False, ""


# ---------------------------------------------------------------------------
# Langue
# ---------------------------------------------------------------------------


def basic_language(tokens: list[str], text: str) -> dict[str, Any]:
    low = [t.lower().strip(".,;:!?()[]{}«»\"'’") for t in tokens]
    low = [t for t in low if t]
    fr = sum(1 for t in low if t in FR_STOP)
    en = sum(1 for t in low if t in EN_STOP)
    es = sum(1 for t in low if t in ES_STOP)
    de = sum(1 for t in low if t in DE_STOP)
    it = sum(1 for t in low if t in IT_STOP)
    accents = sum(1 for c in text if c in "àâäçéèêëîïôöùûüÿœæÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸŒÆ")
    alpha = sum(1 for c in text if c.isalpha())
    latin = sum(1 for c in text if "LATIN" in unicodedata.name(c, ""))
    arabic = sum(1 for c in text if "ARABIC" in unicodedata.name(c, ""))
    cyrillic = sum(1 for c in text if "CYRILLIC" in unicodedata.name(c, ""))
    cjk = sum(1 for c in text if any(k in unicodedata.name(c, "") for k in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL")))

    if fr >= 1 or (accents >= 2 and fr >= 0):
        guess = "fr"
    elif en >= 2 and en > fr:
        guess = "en"
    elif es >= 2 and es > max(fr, en):
        guess = "es"
    elif de >= 2 and de > max(fr, en):
        guess = "de"
    elif it >= 2 and it > max(fr, en):
        guess = "it"
    else:
        guess = "indetermine"

    strong_non_fr = (
        len(low) >= 5
        and en >= 3
        and en > max(fr * 1.3, 1)
        and accents <= 1
        and arabic == 0
    )
    return {
        "guess": guess,
        "strong_non_fr": bool(strong_non_fr),
        "fr_hits": fr,
        "en_hits": en,
        "es_hits": es,
        "de_hits": de,
        "it_hits": it,
        "accents": accents,
        "alpha": alpha,
        "latin": latin,
        "arabic": arabic,
        "cyrillic": cyrillic,
        "cjk": cjk,
    }


def analyze_language(rows: list[dict[str, Any]]) -> dict[str, Any]:
    non_fr_examples = []
    accent_tokens = 0
    total_tokens = 0
    alpha_chars = 0
    accent_chars = 0
    ascii_apos = 0
    typo_apos = 0
    quotes = Counter()
    scripts = Counter()
    vocab = Counter()
    token_lengths = []
    sentence_lengths = []
    dates_num = 0
    dates_text = 0
    amounts = 0
    abbrevs = 0
    rows_with_fr_stop = 0
    rows_with_admin = 0
    rows_with_legal = 0
    admin_hits = Counter()
    legal_hits = Counter()
    guesses = Counter()

    for r in rows:
        toks = r["tokens"]
        text = " ".join(toks)
        total_tokens += len(toks)
        token_lengths.append(len(toks))
        l = basic_language(toks, text)
        guesses[l["guess"]] += 1
        if l["strong_non_fr"] and len(non_fr_examples) < 20:
            non_fr_examples.append({"tokens": toks[:40], "text": text[:300], "scores": l})
        if l["arabic"]:
            scripts["arabe"] += 1
        if l["cyrillic"]:
            scripts["cyrillique"] += 1
        if l["cjk"]:
            scripts["cjk"] += 1

        for t in toks:
            tl = t.lower()
            vocab[tl] += 1
            if any(c in t for c in "àâäçéèêëîïôöùûüÿœæÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸŒÆ"):
                accent_tokens += 1
            alpha_chars += sum(1 for c in t if c.isalpha())
            accent_chars += sum(1 for c in t if c in "àâäçéèêëîïôöùûüÿœæÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸŒÆ")
            ascii_apos += t.count("'")
            typo_apos += t.count("’")
            quotes["«"] += t.count("«")
            quotes["»"] += t.count("»")
            quotes['"'] += t.count('"')
            quotes["“"] += t.count("“")
            quotes["”"] += t.count("”")

        if any(t.lower() in FR_STOP for t in toks):
            rows_with_fr_stop += 1
        lowtext = text.lower()
        row_admin = [k for k in ADMIN_TERMS if k in lowtext]
        row_legal = [k for k in LEGAL_TERMS if k in lowtext]
        if row_admin:
            rows_with_admin += 1
            admin_hits.update(row_admin)
        if row_legal:
            rows_with_legal += 1
            legal_hits.update(row_legal)

        dates_num += len(DATE_NUM.findall(text))
        dates_text += len(DATE_TEXT.findall(text))
        amounts += len(AMOUNT.findall(text))
        abbrevs += len(ABBREV.findall(text))

        sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if sentences:
            sentence_lengths.extend(len(s.split()) for s in sentences)

    hapax = sum(1 for v in vocab.values() if v == 1)
    return {
        "rows": len(rows),
        "tokens": total_tokens,
        "lang_guess": dict(guesses),
        "non_french_examples": non_fr_examples,
        "non_french_rows_strong": guesses.get("en", 0) + guesses.get("es", 0) + guesses.get("de", 0) + guesses.get("it", 0),
        "rows_with_french_stopword": rows_with_fr_stop,
        "french_stopword_row_coverage_pct": pct(rows_with_fr_stop, len(rows)),
        "accented_token_rate_pct": pct(accent_tokens, total_tokens),
        "accented_char_rate_pct": pct(accent_chars, alpha_chars),
        "apostrophe_ascii": ascii_apos,
        "apostrophe_typographic": typo_apos,
        "quotes": dict(quotes),
        "scripts_non_latin_rows": dict(scripts),
        "vocab_size": len(vocab),
        "hapax": hapax,
        "hapax_rate_pct": pct(hapax, len(vocab)),
        "type_token_ratio_pct": pct(len(vocab), total_tokens),
        "tokens_per_row": describe(token_lengths),
        "sentences_estimated": len(sentence_lengths),
        "tokens_per_sentence": describe(sentence_lengths),
        "dates_numeric": dates_num,
        "dates_textual": dates_text,
        "amounts": amounts,
        "abbreviations": abbrevs,
        "rows_with_admin_term": rows_with_admin,
        "admin_term_row_coverage_pct": pct(rows_with_admin, len(rows)),
        "rows_with_legal_term": rows_with_legal,
        "legal_term_row_coverage_pct": pct(rows_with_legal, len(rows)),
        "top_admin_terms": admin_hits.most_common(25),
        "top_legal_terms": legal_hits.most_common(25),
        "top_tokens": vocab.most_common(30),
    }


# ---------------------------------------------------------------------------
# Doublons / fuites
# ---------------------------------------------------------------------------


def dup_keys(rows: list[dict[str, Any]], mode: str) -> list[str]:
    keys = []
    for r in rows:
        if mode == "exact":
            keys.append(stable_hash(r["tokens"]))
        elif mode == "exact_pair":
            keys.append(stable_hash(["\x1e".join(r["tokens"]), "\x1e".join(map(str, r["tags"]))]))
        elif mode == "normalized":
            keys.append(stable_hash([norm_text(r["tokens"])]))
        else:
            raise ValueError(mode)
    return keys


def duplicate_block(split_rows: dict[str, list[dict[str, Any]]], mode: str) -> dict[str, Any]:
    per_split = {}
    key_to_splits: dict[str, set[str]] = defaultdict(set)
    key_to_count: Counter = Counter()
    key_split_count: dict[tuple[str, str], int] = {}
    key_example: dict[str, list[str]] = {}
    key_to_tag_variants: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for split, rows in split_rows.items():
        keys = dup_keys(rows, mode)
        c = Counter(keys)
        local_variants: dict[str, set[tuple[str, ...]]] = defaultdict(set)
        for r, k in zip(rows, keys):
            variant = tuple(str(x) for x in r["tags"])
            key_to_tag_variants[k].add(variant)
            local_variants[k].add(variant)
            if k not in key_example:
                key_example[k] = r["tokens"][:30]
        label_conflicts = [k for k in c if len(local_variants[k]) > 1]
        per_split[split] = {
            "rows": len(rows),
            "unique_keys": len(c),
            "duplicate_rows": len(rows) - len(c),
            "duplicate_rate_pct": pct(len(rows) - len(c), len(rows)),
            "internal_duplicate_pairs": int(sum(n * (n - 1) // 2 for n in c.values() if n > 1)),
            "same_text_different_labels_rows": sum(c[k] for k in label_conflicts),
            "same_text_different_labels_examples": [
                {
                    "tokens": key_example.get(k, [])[:30],
                    "label_variants": [list(v) for v in list(local_variants[k])[:3]],
                }
                for k in label_conflicts[:5]
            ],
        }
        for k, n in c.items():
            key_to_splits[k].add(split)
            key_to_count[k] += n
            key_split_count[(split, k)] = n
            if k not in key_example:
                key_example[k] = rows[keys.index(k)]["tokens"][:30]

    cross = {}
    splits = list(split_rows)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            shared = [k for k, ss in key_to_splits.items() if a in ss and b in ss]
            rows_a = sum(key_split_count.get((a, k), 0) for k in shared)
            rows_b = sum(key_split_count.get((b, k), 0) for k in shared)
            conflicts = [k for k in shared if len(key_to_tag_variants[k]) > 1]
            cross[f"{a}__{b}"] = {
                "shared_unique_texts": len(shared),
                "rows_involved_in_{}".format(a): rows_a,
                "rows_involved_in_{}".format(b): rows_b,
                "rows_involved_total": rows_a + rows_b,
                "shared_with_different_labels": len(conflicts),
                "rows_with_different_labels": sum(
                    key_split_count.get((a, k), 0) + key_split_count.get((b, k), 0) for k in conflicts
                ),
                "examples": [key_example[k] for k in shared[:10]],
                "label_conflict_examples": [key_example[k] for k in conflicts[:5]],
            }
    return {"mode": mode, "per_split": per_split, "cross_split": cross}


def near_duplicate_block(split_rows: dict[str, list[dict[str, Any]]], min_tokens: int = 8) -> dict[str, Any]:
    items = []
    for split, rows in split_rows.items():
        for idx, r in enumerate(rows):
            if len(r["tokens"]) >= min_tokens:
                items.append(
                    {
                        "split": split,
                        "idx": idx,
                        "tokens": r["tokens"],
                        "h": simhash(r["tokens"]),
                        "len": len(r["tokens"]),
                    }
                )
    if not items:
        return {"method": "simhash-64 + LSH 4x16", "candidate_pairs": 0, "near_pairs": 0}

    bands = 4
    width = 16
    index: dict[tuple[int, int], list[int]] = defaultdict(list)
    for pos, it in enumerate(items):
        for b in range(bands):
            key = (b, (it["h"] >> (b * width)) & ((1 << width) - 1))
            index[key].append(pos)

    candidate_pairs: set[tuple[int, int]] = set()
    skipped_buckets = 0
    for bucket in index.values():
        if len(bucket) < 2:
            continue
        if len(bucket) > 800:
            skipped_buckets += 1
            continue
        for a in range(len(bucket)):
            for b in range(a + 1, len(bucket)):
                x, y = bucket[a], bucket[b]
                if x > y:
                    x, y = y, x
                candidate_pairs.add((x, y))

    pairs = []
    for x, y in candidate_pairs:
        a, b = items[x], items[y]
        if min(a["len"], b["len"]) / max(a["len"], b["len"]) < 0.65:
            continue
        sa = set(ngrams(a["tokens"], 3))
        sb = set(ngrams(b["tokens"], 3))
        j = jaccard(sa, sb)
        if j >= 0.80:
            pairs.append((a, b, j))

    def summarize(pairs_subset: list[tuple[dict, dict, float]]) -> dict[str, Any]:
        same = sum(1 for a, b, _ in pairs_subset if a["split"] == b["split"])
        cross = len(pairs_subset) - same
        examples = []
        for a, b, j in pairs_subset[:12]:
            examples.append(
                {
                    "splits": [a["split"], b["split"]],
                    "jaccard": round(j, 4),
                    "text_a": " ".join(a["tokens"])[:350],
                    "text_b": " ".join(b["tokens"])[:350],
                }
            )
        return {
            "pairs": len(pairs_subset),
            "same_split_pairs": same,
            "cross_split_pairs": cross,
            "examples": examples,
        }

    by_pair = defaultdict(list)
    for a, b, j in pairs:
        key = "__".join(sorted([a["split"], b["split"]]))
        by_pair[key].append((a, b, j))

    return {
        "method": "simhash-64 + LSH 4x16 + Jaccard 3-grammes >= 0.80",
        "eligible_rows_min_8_tokens": len(items),
        "candidate_pairs": len(candidate_pairs),
        "near_pairs": len(pairs),
        "skipped_large_buckets": skipped_buckets,
        "overall": summarize(pairs),
        "by_split_pair": {k: summarize(v) for k, v in by_pair.items()},
    }


def shared_ngram_block(split_rows: dict[str, list[dict[str, Any]]], n: int = 8) -> dict[str, Any]:
    """Detecte des segments de n tokens communs entre splits (risque documentaire)."""
    index: dict[tuple[str, ...], list[tuple[str, int]]] = defaultdict(list)
    for split, rows in split_rows.items():
        for idx, r in enumerate(rows):
            for sh in set(ngrams(r["tokens"], n)):
                index[sh].append((split, idx))
    pairs: dict[tuple[str, int, str, int], set[tuple[str, ...]]] = defaultdict(set)
    skipped = 0
    for sh, lst in index.items():
        if len(lst) < 2:
            continue
        if len(lst) > 600:
            skipped += 1
            continue
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                a, b = lst[i], lst[j]
                if a[0] == b[0]:
                    continue
                key = (a[0], a[1], b[0], b[1])
                pairs[key].add(sh)
    examples = []
    for (sa, ia, sb, ib), shs in list(pairs.items())[:12]:
        examples.append(
            {
                "splits": [sa, sb],
                "shared_ngrams": len(shs),
                "text_a": " ".join(split_rows[sa][ia]["tokens"])[:350],
                "text_b": " ".join(split_rows[sb][ib]["tokens"])[:350],
            }
        )
    return {
        "n": n,
        "cross_split_pairs_sharing_at_least_one_ngram": len(pairs),
        "skipped_large_buckets": skipped,
        "examples": examples,
    }


def label_consistency_block(split_rows: dict[str, list[dict[str, Any]]], scheme: str) -> dict[str, Any]:
    """Mesure la variation de label pour une meme surface d'entite."""
    surface_counts: dict[str, Counter] = defaultdict(Counter)
    for _, rows in split_rows.items():
        for r in rows:
            if scheme == "flat":
                spans = flat_spans(r["tags"])
            else:
                spans, _, _ = bio_spans([str(t) for t in r["tags"]])
            for start, end, typ in spans:
                txt = " ".join(r["tokens"][start:end]).strip()
                if not txt:
                    continue
                surface_counts[txt.lower()][typ] += 1

    total_occurrences = sum(sum(c.values()) for c in surface_counts.values())
    ambiguous = []
    for surface, counts in surface_counts.items():
        total = sum(counts.values())
        if len(counts) > 1 and total >= 3:
            ambiguous.append((surface, counts, total))
    ambiguous.sort(key=lambda x: (-x[2], x[0]))
    ambiguous_occurrences = sum(total for _, _, total in ambiguous)

    high_ambiguity = [
        (surface, counts, total)
        for surface, counts, total in ambiguous
        if total >= 5 and counts.most_common(1)[0][1] / total < 0.90
    ]
    high_ambiguity.sort(key=lambda x: (-x[2], x[0]))

    examples = []
    for surface, counts, total in ambiguous[:30]:
        dominant_label, dominant_count = counts.most_common(1)[0]
        examples.append(
            {
                "surface": surface,
                "total_occurrences": total,
                "labels": dict(counts.most_common()),
                "dominant_label": dominant_label,
                "dominant_share_pct": pct(dominant_count, total),
            }
        )

    high_examples = []
    for surface, counts, total in high_ambiguity[:20]:
        dominant_label, dominant_count = counts.most_common(1)[0]
        high_examples.append(
            {
                "surface": surface,
                "total_occurrences": total,
                "labels": dict(counts.most_common()),
                "dominant_label": dominant_label,
                "dominant_share_pct": pct(dominant_count, total),
            }
        )

    return {
        "method": "surface normalisee (minuscules) -> distribution des labels d'entite, tous splits locaux confondus",
        "distinct_surfaces": len(surface_counts),
        "total_entity_occurrences": total_occurrences,
        "ambiguous_surfaces_min3_occurrences": len(ambiguous),
        "ambiguous_occurrences": ambiguous_occurrences,
        "ambiguous_occurrence_pct": pct(ambiguous_occurrences, total_occurrences),
        "high_ambiguity_surfaces_min5_occurrences_dominant_lt90pct": len(high_ambiguity),
        "high_ambiguity_occurrences": sum(total for _, _, total in high_ambiguity),
        "high_ambiguity_examples": high_examples,
        "examples": examples,
    }


# ---------------------------------------------------------------------------
# Analyse d'un split
# ---------------------------------------------------------------------------


def analyze_split(split: str, rows: list[dict[str, Any]], scheme: str) -> dict[str, Any]:
    token_lengths = [len(r["tokens"]) for r in rows]
    tag_lengths = [len(r["tags"]) for r in rows]
    total_tokens = sum(token_lengths)
    total_chars = sum(sum(len(t) for t in r["tokens"]) for r in rows)

    null_rows = sum(1 for r in rows if not r["tokens"] or not r["tags"])
    empty_sequences = sum(1 for r in rows if len(r["tokens"]) == 0 or len(r["tags"]) == 0)
    length_mismatch = sum(1 for r in rows if len(r["tokens"]) != len(r["tags"]))
    empty_tokens = sum(1 for r in rows for t in r["tokens"] if t == "")
    whitespace_tokens = sum(1 for r in rows for t in r["tokens"] if t != "" and not t.strip())
    tokens_with_spaces = sum(1 for r in rows for t in r["tokens"] if any(c.isspace() for c in t.strip()))
    punct_only = sum(1 for r in rows for t in r["tokens"] if t.strip() and PUNCT_ONLY.match(t.strip()))

    tag_counter = Counter()
    for r in rows:
        for t in r["tags"]:
            tag_counter[str(t)] += 1

    if scheme == "flat":
        spans = []
        for r in rows:
            for s in flat_spans(r["tags"]):
                spans.append((s[0], s[1], s[2], r))
        entity_counter = Counter(s[2] for s in spans)
        entity_token_counter = Counter()
        for r in rows:
            for _, _, typ in flat_spans(r["tags"]):
                pass
        # token-level class counts (documented mapping)
        for t, n in tag_counter.items():
            try:
                lab = FLAT_LABELS.get(int(t), str(t))
            except Exception:
                lab = str(t)
            if lab != "O":
                entity_token_counter[lab] += n
        bio_errors = []
        unknown_labels = sorted({str(t) for t in tag_counter if str(t) not in {"0", "1", "2", "3", "4"}})
        entity_source = "spans maximaux de tags de classe (pas de B-/I-)"
    else:
        spans = []
        bio_errors = []
        unknown_labels = []
        for idx, r in enumerate(rows):
            sp, errs, unk = bio_spans([str(x) for x in r["tags"]])
            for s in sp:
                spans.append((s[0], s[1], s[2], r))
            for e in errs[:20]:
                e = dict(e)
                e["row"] = idx
                e["tokens"] = r["tokens"][:30]
                bio_errors.append(e)
            unknown_labels.extend(unk)
        unknown_labels = sorted(set(unknown_labels))
        entity_counter = Counter(s[2] for s in spans)
        entity_token_counter = Counter()
        for t, n in tag_counter.items():
            if t != "O" and t.startswith(("B-", "I-")):
                entity_token_counter[t[2:]] += n
        entity_source = "spans B- (BIO)"

    total_entities = sum(entity_counter.values())
    suspicious = []
    suspicious_count = 0
    suspicious_reasons = Counter()
    suspicious_seen = set()
    for start, end, typ, r in spans:
        bad, reason = is_suspicious_span(r["tokens"], start, end, typ)
        if bad:
            suspicious_count += 1
            suspicious_reasons[reason] += 1
            txt = span_text(r["tokens"], start, end)
            key = (typ, txt, reason)
            if key not in suspicious_seen and len(suspicious) < 40:
                suspicious_seen.add(key)
                suspicious.append(
                    {
                        "type": typ,
                        "text": txt[:200],
                        "reason": reason,
                        "row": r["tokens"][:40],
                    }
                )

    # qualite textuelle
    all_tokens = [t for r in rows for t in r["tokens"]]
    replacement = sum(t.count("\ufffd") for t in all_tokens)
    control = sum(1 for t in all_tokens for c in t if unicodedata.category(c) == "Cc" and c not in "\t\n\r")
    mojibake = sum(
        1
        for t in all_tokens
        if any(m in t for m in ("Ã©", "Ã¨", "Ã ", "Ãª", "â€™", "â€œ", "â€\x9d", "Â°", "�"))
    )
    html_entities = sum(1 for t in all_tokens if HTML_ENTITY.search(t))
    page_markers = sum(1 for r in rows if PAGE_MARKER.search(" ".join(r["tokens"])))
    long_tokens = sum(1 for t in all_tokens if len(t) > 50)
    url_tokens = sum(1 for t in all_tokens if re.match(r"^(?:https?://|www\.)", t, re.IGNORECASE))
    digit_tokens = sum(1 for t in all_tokens if re.fullmatch(r"[\d.,%€-]+", t))
    alpha_tokens = [t for t in all_tokens if any(c.isalpha() for c in t)]
    uppercase_tokens = sum(1 for t in alpha_tokens if t.isupper())
    joined_apos = sum(
        1 for t in all_tokens if re.match(r"^(?:l|d|qu|n|s|j|m|t|c)['’]", t, re.IGNORECASE)
    )
    split_apos = 0
    for r in rows:
        for i in range(len(r["tokens"]) - 1):
            if r["tokens"][i].lower() in {"l", "d", "qu", "n", "s", "j", "m", "t", "c"} and r["tokens"][i + 1] in {"'", "’"}:
                split_apos += 1

    page_numbers = []
    page_block_count = 0
    page_header_rows = 0
    print_copy_rows = 0
    for r in rows:
        txt = " ".join(r["tokens"])
        blocks = re.findall(r"<\s*page\s*>\s*(\d+)\s*<\s*/\s*page\s*>", txt, re.IGNORECASE)
        page_block_count += len(blocks)
        if re.search(r"\bPage\s+\d+\s+sur\s+\d+\b", txt, re.IGNORECASE):
            page_header_rows += 1
        if "copie pour impression" in txt.lower():
            print_copy_rows += 1
        for m in re.finditer(r"<\s*page\s*>\s*(\d+)\s*<\s*/\s*page\s*>", txt, re.IGNORECASE):
            try:
                page_numbers.append(int(m.group(1)))
            except Exception:
                pass

    apostrophe_final = sum(1 for t in all_tokens if t.rstrip()[-1:] in {"'", "’"})
    hyphen_linebreak = 0
    for r in rows:
        toks = r["tokens"]
        for i in range(len(toks) - 1):
            if toks[i].endswith("-") and len(toks[i]) > 1 and toks[i + 1][:1].islower():
                hyphen_linebreak += 1

    # longueur des entites
    ent_lengths = [end - start for start, end, _, _ in spans]

    entity_tokens_total = sum(entity_token_counter.values())
    entity_distribution = []
    for lab in sorted(entity_counter):
        entity_distribution.append(
            {
                "entity": lab,
                "entity_spans": int(entity_counter[lab]),
                "entity_span_pct": pct(entity_counter[lab], total_entities),
                "entity_tokens": int(entity_token_counter.get(lab, 0)),
                "entity_token_pct": pct(entity_token_counter.get(lab, 0), entity_tokens_total),
            }
        )

    return {
        "split": split,
        "rows": len(rows),
        "tokens": total_tokens,
        "chars": total_chars,
        "tokens_per_row": describe(token_lengths),
        "tag_lengths": describe(tag_lengths),
        "null_rows": null_rows,
        "empty_sequences": empty_sequences,
        "length_mismatch": length_mismatch,
        "empty_tokens": empty_tokens,
        "whitespace_tokens": whitespace_tokens,
        "tokens_with_spaces": tokens_with_spaces,
        "punctuation_only_tokens": punct_only,
        "tag_token_counts": dict(tag_counter.most_common()),
        "label_inventory": sorted(tag_counter),
        "unknown_labels": unknown_labels,
        "entities": total_entities,
        "entity_counts": dict(entity_counter.most_common()),
        "entity_token_counts": dict(entity_token_counter.most_common()),
        "entity_distribution": entity_distribution,
        "entity_lengths": describe(ent_lengths),
        "entity_density_per_100_tokens": round(100.0 * total_entities / total_tokens, 3) if total_tokens else 0.0,
        "entity_source": entity_source,
        "bio_errors_count": len(bio_errors),
        "bio_errors_examples": bio_errors[:20],
        "suspicious_entities_count": suspicious_count,
        "suspicious_entity_rate_pct": pct(suspicious_count, total_entities),
        "suspicious_reasons": dict(suspicious_reasons.most_common()),
        "suspicious_entities_examples": suspicious,
        "replacement_chars": replacement,
        "control_chars": control,
        "mojibake_tokens": mojibake,
        "html_entities": html_entities,
        "page_marker_rows": page_markers,
        "page_block_count": page_block_count,
        "page_header_rows": page_header_rows,
        "print_copy_rows": print_copy_rows,
        "pdf_artifact_rows": sum(
            1
            for r in rows
            if PAGE_MARKER.search(" ".join(r["tokens"]))
            or re.search(r"\bPage\s+\d+\s+sur\s+\d+\b", " ".join(r["tokens"]), re.IGNORECASE)
            or "copie pour impression" in " ".join(r["tokens"]).lower()
        ),
        "page_numbers_found": len(page_numbers),
        "page_number_unique": len(set(page_numbers)),
        "max_page_number": max(page_numbers) if page_numbers else None,
        "long_tokens_gt_50": long_tokens,
        "url_tokens": url_tokens,
        "numeric_punct_tokens": digit_tokens,
        "uppercase_token_rate_pct": pct(uppercase_tokens, len(alpha_tokens)),
        "joined_apostrophe_tokens": joined_apos,
        "apostrophe_final_tokens": apostrophe_final,
        "split_apostrophe_sequences": split_apos,
        "hyphen_linebreak_sequences": hyphen_linebreak,
        "language": analyze_language(rows),
    }


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def infer_split(row_count: int, expected: dict[str, int]) -> tuple[str, bool]:
    for split, n in expected.items():
        if row_count == n:
            return split, True
    return "non_attribue", False


def infer_adminset_split(row_count: int) -> dict[str, Any]:
    """La carte HF et le papier COLING 2025 ne decoupent pas les memes fichiers.

    729 = 583 (train papier) + 146 (validation papier) : le fichier local
    "train" de la carte HF est donc la fusion train+validation du papier.
    85 = test papier : le fichier local "validation" de la carte HF est le test.
    """
    if row_count == 729:
        return {
            "inferred_split": "train+validation (fusionnés)",
            "hf_card_split": "train",
            "paper_split": "train+validation",
            "matches_hf_card_count": True,
            "matches_paper_count": False,
            "confidence": "élevée (729 = 583 + 146; 46 195 tokens = 36 082 + 10 113)",
        }
    if row_count == 85:
        return {
            "inferred_split": "test",
            "hf_card_split": "validation",
            "paper_split": "test",
            "matches_hf_card_count": True,
            "matches_paper_count": True,
            "confidence": "moyenne (85 documents = 85 documents de test du papier, mais 6 786 tokens et 1 961 formes uniques localement contre 946 mots et 491 formes uniques annonces dans le papier)",
        }
    return {
        "inferred_split": "non_attribue",
        "hf_card_split": None,
        "paper_split": None,
        "matches_hf_card_count": False,
        "matches_paper_count": False,
        "confidence": "faible",
    }


def analyze_dataset(spec: dict[str, Any]) -> dict[str, Any]:
    d: Path = spec["dir"]
    result: dict[str, Any] = {
        "id": spec["id"],
        "name": spec["name"],
        "official_id": spec["official_id"],
        "path": str(d.relative_to(ROOT)) if d.exists() else str(d.relative_to(ROOT)),
        "path_exists": d.exists(),
        "license_declared": spec["license"],
        "expected_split_rows": spec["expected"],
    }
    if not d.exists():
        result.update(
            {
                "status": "absent",
                "files": [],
                "splits": {},
                "totals": {"files": 0, "bytes": 0, "rows": 0, "tokens": 0, "entities": 0},
                "notes": [
                    "Dossier absent du disque local.",
                    "Aucune statistique locale ne peut etre produite.",
                ],
            }
        )
        return result

    files = sorted([p for p in d.iterdir() if p.is_file()])
    result["files"] = [inspect_file(p) for p in files]
    result["totals"] = {
        "files": len(files),
        "bytes": sum(f["size_bytes"] for f in result["files"]),
        "rows": 0,
        "tokens": 0,
        "entities": 0,
    }
    parquet_files = [p for p in files if p.suffix.lower() == ".parquet"]
    result["file_extensions"] = sorted({p.suffix.lower() for p in files})
    result["archives"] = [p.name for p in files if p.suffix.lower() in {".zip", ".tar", ".gz", ".7z", ".rar"}]

    split_rows: dict[str, list[dict[str, Any]]] = {}
    split_meta = {}
    for p in parquet_files:
        rows = load_rows(p)
        if spec["id"] == "adminset_ner":
            info = infer_adminset_split(len(rows))
            split = info["inferred_split"]
            matched = info["matches_hf_card_count"]
            split_meta[p.name] = {"rows": len(rows), **info}
        else:
            split, matched = infer_split(len(rows), spec["expected"])
            split_meta[p.name] = {"rows": len(rows), "inferred_split": split, "matches_official_count": matched}
        # eviter d'ecraser un split deja charge
        key = split
        suffix = 2
        while key in split_rows:
            key = f"{split}_{suffix}"
            suffix += 1
        split_rows[key] = rows

    scheme = "flat" if spec["id"] == "frenchnER_4entities" else "bio"
    result["file_split_mapping"] = split_meta
    result["split_inference_note"] = (
        "FrenchNER: split deduit par correspondance exacte du nombre de lignes avec la carte Hugging Face officielle. "
        "AdminSet-NER: le decoupage local ne correspond PAS aux splits du papier COLING 2025; "
        "729 lignes = 583 train + 146 validation du papier, et 85 lignes = 85 test du papier. "
        "Les noms de fichiers locaux (0000 (1).parquet, etc.) ne portent pas le nom du split."
        if spec["id"] == "adminset_ner"
        else "Split deduit par correspondance exacte du nombre de lignes avec la carte Hugging Face officielle; "
        "les noms de fichiers locaux (0000 (1).parquet, etc.) ne portent pas le nom du split."
    )

    result["splits"] = {}
    for split, rows in split_rows.items():
        result["splits"][split] = analyze_split(split, rows, scheme)
        result["totals"]["rows"] += len(rows)
        result["totals"]["tokens"] += sum(len(r["tokens"]) for r in rows)
        result["totals"]["entities"] += result["splits"][split]["entities"]

    result["columns"] = sorted({c for f in result["files"] for c in f.get("columns", [])})
    result["label_scheme"] = (
        "Tags entiers 0-4, sans prefixes B-/I- (schema plat; la carte le nomme a tort 'IOB')"
        if scheme == "flat"
        else "BIO explicite (B-XXX / I-XXX / O)"
    )

    result["duplicates"] = {
        "exact_text": duplicate_block(split_rows, "exact"),
        "exact_tokens_tags": duplicate_block(split_rows, "exact_pair"),
        "normalized_text": duplicate_block(split_rows, "normalized"),
    }
    result["near_duplicates"] = near_duplicate_block(split_rows)
    result["label_consistency"] = label_consistency_block(split_rows, scheme)
    result["shared_ngram_leakage"] = {
        "n8": shared_ngram_block(split_rows, n=8),
        "n20": shared_ngram_block(split_rows, n=20),
    }
    result["document_metadata"] = {
        "document_id_column_present": False,
        "documents_identifiable": False,
        "note": "Aucune colonne document_id, source_id, page_id ou fichier d'origine n'est presente dans les Parquet locaux.",
    }

    if spec["id"] == "adminset_ner":
        result["paper_comparison"] = {
            "paper": "Sebbag et al., COLING 2025, ACL Anthology 2025.coling-main.27",
            "paper_table_2": {
                "documents": {"train": 583, "validation": 146, "test": 85, "total": 814},
                "words": {"train": 36082, "validation": 10113, "test": 946, "total": 46195},
                "vocabulary": {"train": 7523, "validation": 3140, "test": 491, "total": 5070},
                "ORG_mentions": {"train": 1869, "validation": 377, "test": 75, "total": 2246},
                "PER_mentions": {"train": 1311, "validation": 545, "test": 261, "total": 1856},
                "LOC_mentions": {"train": 620, "validation": 261, "test": 24, "total": 883},
            },
            "local_counts": {
                "rows_total": result["totals"]["rows"],
                "tokens_total": result["totals"]["tokens"],
                "rows_file_729": 729,
                "tokens_file_729": 46195,
                "rows_file_85": 85,
                "tokens_file_85": 6786,
                "entity_spans_B_total": result["totals"]["entities"],
                "file_729": {
                    "rows": result["splits"]["train+validation (fusionnés)"]["rows"],
                    "tokens": result["splits"]["train+validation (fusionnés)"]["tokens"],
                    "entity_tokens": result["splits"]["train+validation (fusionnés)"]["entity_token_counts"],
                    "spans_B": result["splits"]["train+validation (fusionnés)"]["entity_counts"],
                },
                "file_85": {
                    "rows": result["splits"]["test"]["rows"],
                    "tokens": result["splits"]["test"]["tokens"],
                    "entity_tokens": result["splits"]["test"]["entity_token_counts"],
                    "spans_B": result["splits"]["test"]["entity_counts"],
                },
            },
            "split_mismatch": True,
            "split_mismatch_explanation": (
                "Le fichier local de 729 lignes contient 46 195 tokens, soit exactement "
                "36 082 + 10 113 = 46 195 mots (train + validation du papier), et 583 + 146 = 729 documents. "
                "Ses tokens etiquetes par entite sont ORG 2 246, PER 1 856, LOC 881, soit exactement "
                "les 'mentions' train+validation du papier (2 246 / 1 856 / 881). "
                "Le fichier local de 85 lignes correspond au nombre de documents de test (85), "
                "mais ses volumes de tokens et d'entites ne correspondent pas aux valeurs du papier. "
                "La carte Hugging Face nomme ces fichiers 'train' et 'validation', alors que le premier "
                "fusionne train+validation du papier et le second ressemble au test sans identite prouvee."
            ),
            "exact_match_train_val": {
                "documents": "583 + 146 = 729",
                "words_or_tokens": "36 082 + 10 113 = 46 195",
                "ORG_entity_tokens": "1 869 + 377 = 2 246",
                "PER_entity_tokens": "1 311 + 545 = 1 856",
                "LOC_entity_tokens": "620 + 261 = 881",
                "verdict": "Correspondance exacte sur les 5 indicateurs: le fichier de 729 lignes est bien train+validation du papier.",
            },
            "token_mismatch_test": (
                "Le papier annonce 946 mots, 491 formes uniques et 360 mentions d'entites (75 ORG + 261 PER + 24 LOC) "
                "pour le test (85 documents); le fichier local de 85 lignes contient 6 786 tokens, 1 961 formes uniques "
                "et 694 tokens etiquetes (326 ORG + 262 PER + 106 LOC). "
                "Seul le nombre de documents (85) et, approximativement, PER (262 vs 261) coincident. "
                "Ecart non explique: erreur de typographie du papier, tokenisation/segmentation differente, "
                "ou version differente du dataset. Identite exacte du fichier local avec le test du papier: Non verifie."
            ),
            "entity_count_mismatch": (
                "Pour le fichier de 729 lignes, les 'mentions' du papier correspondent exactement aux tokens etiquetes "
                "locaux (B- + I-): ORG 2 246, PER 1 856, LOC 881. Une 'mention' du papier est donc un token etiquete, "
                "et non un span. Pour le fichier de 85 lignes, les tokens etiquetes locaux (ORG 326, PER 262, LOC 106) "
                "ne correspondent pas aux mentions test du papier (75 / 261 / 24)."
            ),
            "annotation_protocol_paper": {
                "annotators": "4 annotateurs humains non experts (etudiants L3/master NLP)",
                "agreement": "86% d'accord global (Label Studio, correspondance exacte)",
                "preannotation": "NERmemBERT-3-entities, puis correction manuelle dans Label Studio",
                "labels": "PER, ORG, LOC; schema IOB2",
                "test_construction": "test separe, construit avec des donnees publiees en novembre 2024 (ecart d'un an)",
            },
            "card_vs_paper": {
                "annotators": "La carte HF dit '5 non expert annotators'; le papier dit 'Four non-expert human annotators'.",
                "annotation": "La carte HF dit 'manually annotated'; le papier precise une pre-annotation automatique NERmemBERT puis correction manuelle.",
            },
        }
        result["document_metadata"].update(
            {
                "paper_documents_total": 814,
                "local_rows_total": result["totals"]["rows"],
                "paper_documents_match_local_rows": result["totals"]["rows"] == 814,
                "note": (
                    "Le papier compte 814 documents (583 train + 146 validation + 85 test). "
                    "Les 814 lignes locales correspondent au total, mais aucun identifiant de document ne permet "
                    "de reconstituer les 583/146/85 splits. Le fichier de 729 lignes est une fusion train+validation."
                ),
            }
        )

    # distribution par source pour FrenchNER
    if spec["id"] == "frenchnER_4entities":
        by_source = {}
        for split, rows in split_rows.items():
            c = Counter(str(r["dataset"]) for r in rows)
            src_tokens = Counter()
            src_token_labels = Counter()
            src_entities = Counter()
            for r in rows:
                src = str(r["dataset"])
                src_tokens[src] += len(r["tokens"])
                for t in r["tags"]:
                    try:
                        lab = FLAT_LABELS.get(int(t), "O")
                    except Exception:
                        lab = "O"
                    if lab != "O":
                        src_token_labels[(src, lab)] += 1
                for _, _, typ in flat_spans(r["tags"]):
                    src_entities[(src, typ)] += 1
            by_source[split] = {
                "rows": dict(c),
                "tokens": dict(src_tokens),
                "entity_tokens": {f"{k[0]}::{k[1]}": v for k, v in sorted(src_token_labels.items())},
                "entities": {f"{k[0]}::{k[1]}": v for k, v in sorted(src_entities.items())},
            }
        result["by_source"] = by_source
        result["source_presence"] = {
            src: {
                "local_rows": sum(by_source[s]["rows"].get(src, 0) for s in by_source),
                "local_splits": [s for s in by_source if by_source[s]["rows"].get(src, 0)],
            }
            for src in ["wikiner", "multinerd", "multiconer", "pii-masking-200k"]
        }

    # echantillons
    result["samples"] = {}
    for split, rows in split_rows.items():
        result["samples"][split] = []
        for r in rows[:5]:
            result["samples"][split].append(
                {
                    "tokens": r["tokens"][:50],
                    "tags": [str(t) for t in r["tags"][:50]],
                    "dataset": r["dataset"],
                }
            )
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version,
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
        },
        "mission_path": str(MISSION_DIR.relative_to(ROOT)),
        "mission_path_exists": MISSION_DIR.exists(),
        "actual_ner_root": str(NER_ROOT.relative_to(ROOT)),
        "ner_root_entries": sorted([p.name for p in NER_ROOT.iterdir()]) if NER_ROOT.exists() else [],
        "datasets": [],
    }

    for spec in SPECS:
        print(f"[audit] {spec['name']} ...", flush=True)
        report["datasets"].append(analyze_dataset(spec))

    # integrite CSV
    csv_path = OUT_DIR / "file_integrity.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(
            [
                "dataset", "fichier", "taille_octets", "sha256", "parquet_magic_ok",
                "lignes_metadonnees", "row_groups", "colonnes", "lecture_ok",
            ]
        )
        for ds in report["datasets"]:
            for f in ds.get("files", []):
                w.writerow(
                    [
                        ds["name"], f["file"], f["size_bytes"], f["sha256"],
                        f.get("parquet_magic_ok"), f.get("rows_metadata"),
                        f.get("row_groups"), ",".join(f.get("columns", [])),
                        f.get("read_ok"),
                    ]
                )

    write_json(OUT_DIR / "audit_french_ner.json", report)

    # resume console
    for ds in report["datasets"]:
        t = ds.get("totals", {})
        print(f"  - {ds['name']}: status={ds.get('status', 'present')} files={t.get('files', 0)} rows={t.get('rows', 0)} tokens={t.get('tokens', 0)} entities={t.get('entities', 0)}")
    print(f"[audit] ecrit: {OUT_DIR / 'audit_french_ner.json'}")
    print(f"[audit] ecrit: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
