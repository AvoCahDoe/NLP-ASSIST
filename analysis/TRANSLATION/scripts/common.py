# -*- coding: utf-8 -*-
"""Fonctions communes de profilage pour les datasets de traduction."""
import re
import hashlib
import numpy as np
import pyarrow.compute as pc

AR_RE = re.compile(r"[\u0600-\u06FF]")
LAT_RE = re.compile(r"[A-Za-z]")
FR_ACCENT_RE = re.compile(r"[àâçéèêëîïôûùüÿœæÀÂÇÉÈÊËÎÏÔÛÙÜŸŒÆ]")
AR_DIACRITIC_RE = re.compile(r"[\u064B-\u0652]")
RTL_CTRL_RE = re.compile(r"[\u200E\u200F\u061C]")
PRES_FORM_RE = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")
REPL_RE = re.compile("\ufffd")
CTRL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
MOJIBAKE_RE = re.compile(r"Ã|Â|â€|Ø|Ù")
URL_RE = re.compile(r"https?://|www\.")
HTML_RE = re.compile(r"<[a-zA-Z/][^>]{0,80}>")
NEWLINE_RE = re.compile(r"[\r\n]")
TOKEN_RE = re.compile(r"\w+", re.UNICODE)

def h16(s):
    return hashlib.blake2b((s or "").encode("utf-8", "ignore"), digest_size=16).digest()

def h64(s):
    """Hash 64 bits (non signé) pour déduplication économe en mémoire."""
    return int.from_bytes(
        hashlib.blake2b((s or "").encode("utf-8", "ignore"), digest_size=8).digest(),
        "little", signed=False,
    )

def norm_text(s):
    return " ".join((s or "").lower().split())

def has_flag(arr, pattern):
    """Nombre de lignes contenant le motif regex (arr: pyarrow StringArray)."""
    filled = pc.fill_null(arr, "")
    cnt = pc.count_substring_regex(filled, pattern)
    return int(pc.sum(pc.greater(cnt, 0)).as_py() or 0)

def count_ratio_rows(arr, pattern):
    filled = pc.fill_null(arr, "")
    nchar = pc.utf8_length(filled).to_numpy(zero_copy_only=False).astype(np.int64)
    nmatch = pc.count_substring_regex(filled, pattern).to_numpy(zero_copy_only=False).astype(np.int64)
    ratio = np.divide(nmatch, nchar, out=np.zeros_like(nmatch, dtype=float), where=nchar > 0)
    return ratio

def length_buckets(words):
    edges = [0, 1, 5, 10, 20, 40, 80, 160, 10**9]
    labels = ["0", "1-5", "6-10", "11-20", "21-40", "41-80", "81-160", ">160"]
    out = {}
    a = np.asarray(words)
    for i, lab in enumerate(labels):
        lo, hi = edges[i], edges[i + 1]
        if lab == "0":
            n = int(np.sum(a == 0))
        elif lab == "1-5":
            n = int(np.sum((a >= 1) & (a <= 5)))
        elif lab == ">160":
            n = int(np.sum(a > 160))
        else:
            n = int(np.sum((a >= lo) & (a <= hi)))
        out[lab] = n
    return out

def ratio_summary(vals):
    """Percentiles et extrêmes d'un tableau de ratios de longueur (float)."""
    a = np.asarray(vals, dtype=float)
    if a.size == 0:
        return {"count": 0}
    return {
        "count": int(a.size),
        "mean": round(float(a.mean()), 4),
        "median": round(float(np.median(a)), 4),
        "p05": round(float(np.percentile(a, 5)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
    }


def length_stats(words, chars=None):
    a = np.asarray(words, dtype=np.int64)
    res = {}
    if a.size == 0:
        return {"count": 0}
    res.update({
        "count": int(a.size),
        "mean": round(float(a.mean()), 2),
        "median": float(np.median(a)),
        "p05": float(np.percentile(a, 5)),
        "p95": float(np.percentile(a, 95)),
        "min": int(a.min()),
        "max": int(a.max()),
        "buckets": length_buckets(a),
    })
    if chars is not None:
        c = np.asarray(chars, dtype=np.int64)
        res["chars_mean"] = round(float(c.mean()), 2)
        res["chars_median"] = float(np.median(c))
        res["chars_max"] = int(c.max())
    return res

class TextAccumulator:
    def __init__(self, label):
        self.label = label
        self.rows = 0
        self.null = 0
        self.empty = 0
        self.word_chunks = []
        self.char_chunks = []
        self.flags = {
            "replacement_char": 0, "control_char": 0, "mojibake": 0,
            "url": 0, "html": 0, "newline": 0,
            "rtl_controls": 0, "presentation_forms": 0, "arabic_diacritics": 0,
            "french_accents": 0,
        }
        self.arabic_rows = 0
        self.latin_rows = 0
        self.arabic_ratio_sum = 0.0
        self.latin_ratio_sum = 0.0

    def add(self, arr):
        n = len(arr)
        self.rows += n
        self.null += int(pc.sum(pc.is_null(arr)).as_py() or 0)
        filled = pc.fill_null(arr, "")
        self.empty += int(pc.sum(pc.equal(pc.utf8_trim_whitespace(filled), "")).as_py() or 0)

        words = pc.count_substring_regex(filled, r"\S+").to_numpy(zero_copy_only=False).astype(np.int32)
        chars = pc.utf8_length(filled).to_numpy(zero_copy_only=False).astype(np.int32)
        self.word_chunks.append(words)
        self.char_chunks.append(chars)

        self.flags["replacement_char"] += has_flag(arr, "\ufffd")
        self.flags["control_char"] += has_flag(arr, r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
        self.flags["mojibake"] += has_flag(arr, r"Ã|Â|â€|Ø|Ù")
        self.flags["url"] += has_flag(arr, r"https?://|www\.")
        self.flags["html"] += has_flag(arr, r"<[a-zA-Z/][^>]{0,80}>")
        self.flags["newline"] += has_flag(arr, r"[\r\n]")
        self.flags["rtl_controls"] += has_flag(arr, "[\u200E\u200F\u061C]")
        self.flags["presentation_forms"] += has_flag(arr, "[\uFB50-\uFDFF\uFE70-\uFEFF]")
        self.flags["arabic_diacritics"] += has_flag(arr, "[\u064B-\u0652]")
        self.flags["french_accents"] += has_flag(arr, r"[àâçéèêëîïôûùüÿœæÀÂÇÉÈÊËÎÏÔÛÙÜŸŒÆ]")

        ar = count_ratio_rows(arr, "[\u0600-\u06FF]")
        la = count_ratio_rows(arr, "[A-Za-z]")
        self.arabic_rows += int(np.sum(ar > 0.30))
        self.latin_rows += int(np.sum(la > 0.30))
        self.arabic_ratio_sum += float(ar.sum())
        self.latin_ratio_sum += float(la.sum())

    def finalize(self):
        words = np.concatenate(self.word_chunks) if self.word_chunks else np.array([], dtype=np.int64)
        chars = np.concatenate(self.char_chunks) if self.char_chunks else np.array([], dtype=np.int64)
        res = {
            "label": self.label,
            "rows": self.rows,
            "null": self.null,
            "empty": self.empty,
            "too_short_lt3_words": int(np.sum(words < 3)),
            "too_long_gt100_words": int(np.sum(words > 100)),
            "very_long_gt200_words": int(np.sum(words > 200)),
            "lengths": length_stats(words, chars),
            "flags": self.flags,
            "rows_arabic_majority": self.arabic_rows,
            "rows_latin_majority": self.latin_rows,
            "mean_arabic_char_ratio": round(self.arabic_ratio_sum / self.rows, 4) if self.rows else None,
            "mean_latin_char_ratio": round(self.latin_ratio_sum / self.rows, 4) if self.rows else None,
        }
        res["flags_share"] = {k: (round(v / self.rows, 4) if self.rows else None) for k, v in self.flags.items()}
        return res

def vocab_stats(texts, max_texts=None):
    """TTR sur un échantillon (textes déjà sélectionnés)."""
    if max_texts is not None:
        texts = texts[:max_texts]
    total = 0
    uniq = set()
    for t in texts:
        toks = TOKEN_RE.findall((t or "").lower())
        total += len(toks)
        uniq.update(toks)
    return {
        "sample_texts": len(texts),
        "tokens": total,
        "unique_tokens": len(uniq),
        "type_token_ratio": round(len(uniq) / total, 4) if total else None,
    }

def examples_from_pairs(pairs, n=2, maxlen=500):
    out = []
    for src, tgt in pairs:
        if not src or not tgt:
            continue
        out.append({"source": " ".join(src.split())[:maxlen], "target": " ".join(tgt.split())[:maxlen]})
        if len(out) >= n:
            break
    return out
