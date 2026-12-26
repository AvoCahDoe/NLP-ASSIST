# -*- coding: utf-8 -*-
"""Inspections ciblées pour l'analyse NER : normalisation arabe, dialectes,
contresens BIO, exemples MISC, doublons, indices de langue."""

import os
import sys
import json
import re
import collections

import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BASE = os.path.join(ROOT, "DATASETS", "NER")

FR_SPEC = re.compile(r"[\u00e9\u00e8\u00ea\u00eb\u00e0\u00e7\u00f9\u00fb\u00f4\u00ef\u0153]")
RO_SPEC = re.compile(r"[\u0103\u0219\u021b\u015f\u0163]")  # ă ș ț (et cédilles)
AR_TASHKEEL = re.compile(r"[\u064B-\u0652\u0670]")
AR_TATWEEL = re.compile(r"\u0640")
AR_HAMZA = re.compile(r"[\u0623\u0625\u0622]")
AR_ALEF_MAQSURA = re.compile(r"\u0649")
AR_TA_MARBUTA = re.compile(r"\u0629")
FA_CHARS = re.compile(r"[\u067e\u0686\u0698\u06af]")
AR_DIGITS = re.compile(r"[\u0660-\u0669]")
EN_DIGITS = re.compile(r"[0-9]")

DIALECT = ["اللي", "مش", "شو", "كتير", "هلق", "هيك", "بدي", "بدو", "منيح",
           "زين", "وايد", "ماكو", "أكو", "دحين", "ايش", "وش", "ليش", "عشان",
           "بزاف", "دابا", "واخا", "ديال", "كي", "راهو", "توحشتك"]


def tokens_of(path):
    pf = pq.ParquetFile(path)
    cols = pf.schema_arrow.names
    t = pf.read()
    if "word" in cols:
        return [[w or ""] for w in t.column("word").to_pylist()], t.column("tag").to_pylist(), True
    return t.column("tokens").to_pylist(), t.column("ner_tags").to_pylist(), False


def label_names(path):
    md = pq.ParquetFile(path).metadata.metadata or {}
    raw = md.get(b"huggingface") or md.get("huggingface")
    if not raw:
        return None
    info = json.loads(raw.decode("utf-8"))
    if "ner_tags" not in info["info"]["features"]:
        return None
    feat = info["info"]["features"]["ner_tags"]
    return feat.get("feature", feat).get("names")


FILES = [
    ("ANERCorp ar test", os.path.join(BASE, "ANERCorp", "test-00000-of-00001-245173671c05c71a (2).parquet")),
    ("OpenNER ar train", os.path.join(BASE, "OpenNER 1.0", "train-00000-of-00001.parquet")),
    ("OpenNER ar dev", os.path.join(BASE, "OpenNER 1.0", "dev-00000-of-00001.parquet")),
    ("OpenNER ar test", os.path.join(BASE, "OpenNER 1.0", "test-00000-of-00001.parquet")),
    ("OpenNER en train", os.path.join(BASE, "OpenNER 1.0", "train-00000-of-00001 (2).parquet")),
    ("OpenNER en dev", os.path.join(BASE, "OpenNER 1.0", "dev-00000-of-00001 (1).parquet")),
    ("OpenNER en test", os.path.join(BASE, "OpenNER 1.0", "test-00000-of-00001 (2).parquet")),
    ("OpenNER ro train", os.path.join(BASE, "OpenNER 1.0", "train-00000-of-00001 (1).parquet")),
    ("OpenNER ro test", os.path.join(BASE, "OpenNER 1.0", "test-00000-of-00001 (1).parquet")),
    ("WikiANN ar train", os.path.join(BASE, "WikiANN", "train-00000-of-00001 (4).parquet")),
    ("WikiANN ar validation", os.path.join(BASE, "WikiANN", "validation-00000-of-00001 (1).parquet")),
    ("WikiANN ar test", os.path.join(BASE, "WikiANN", "test-00000-of-00001 (4).parquet")),
]

print("### Indices de langue et de normalisation (tous les tokens)")
for label, path in FILES:
    toks, tags, is_aner = tokens_of(path)
    flat = [w for L in toks for w in L]
    s = " ".join(flat)
    n = max(1, len(flat))
    d = {
        "tokens": n,
        "fr_specific_diacritic_tokens": sum(1 for w in flat if FR_SPEC.search(w)),
        "ro_specific_diacritic_tokens": sum(1 for w in flat if RO_SPEC.search(w)),
        "tashkeel_tokens": sum(1 for w in flat if AR_TASHKEEL.search(w)),
        "tatweel_tokens": sum(1 for w in flat if AR_TATWEEL.search(w)),
        "hamza_form_tokens": sum(1 for w in flat if AR_HAMZA.search(w)),
        "alef_maqsura_tokens": sum(1 for w in flat if AR_ALEF_MAQSURA.search(w)),
        "ta_marbuta_tokens": sum(1 for w in flat if AR_TA_MARBUTA.search(w)),
        "persian_chars": sum(1 for w in flat if FA_CHARS.search(w)),
        "arabic_digit_tokens": sum(1 for w in flat if AR_DIGITS.search(w)),
        "ascii_digit_tokens": sum(1 for w in flat if EN_DIGITS.search(w)),
        "dialect_markers": sum(1 for w in flat if w in DIALECT),
        "latin_tokens": sum(1 for w in flat if re.search(r"[A-Za-z]", w)),
        "tokens_with_space": sum(1 for w in flat if " " in w.strip()),
    }
    print(label.ljust(24), json.dumps(d, ensure_ascii=False))

print("\n### ANERCorp : contextes des I- orphelins")
path = FILES[0][1]
t = pq.read_table(path)
words = t.column("word").to_pylist()
tags = t.column("tag").to_pylist()
shown = 0
for i in range(1, len(tags)):
    if tags[i] and str(tags[i]).startswith("I-") and not (tags[i - 1] and tags[i - 1].endswith(tags[i][2:]) and str(tags[i - 1])[0] in "BI"):
        print("  idx", i, "prev=", tags[i - 1], "cur=", tags[i], "ctx=", words[max(0, i - 4):i + 4])
        shown += 1
        if shown >= 8:
            break

print("\n### OpenNER arabe : exemples d'entités MISC")
path = FILES[1][1]
names = label_names(path)
toks, tags, _ = tokens_of(path)
shown = 0
for toks_s, tags_s in zip(toks, tags):
    cur = []
    curtype = None
    for w, t_ in zip(toks_s, tags_s or []):
        nm = names[t_] if t_ is not None and 0 <= t_ < len(names) else "O"
        if nm == "O" or nm == "-":
            if curtype == "MISC" and cur:
                print("  ", " ".join(cur)[:120])
                shown += 1
                if shown >= 8:
                    break
            cur, curtype = [], None
            continue
        pref, base = nm.split("-", 1)
        if pref == "B" or base != curtype:
            if curtype == "MISC" and cur:
                print("  ", " ".join(cur)[:120])
                shown += 1
                if shown >= 8:
                    break
            cur, curtype = [w], base
        else:
            cur.append(w)
    if shown >= 8:
        break

print("\n### Exemples de phrases (2 par configuration)")
seen_cfg = set()
for label, path in FILES:
    cfg = label.rsplit(" ", 1)[0]
    if cfg in seen_cfg:
        continue
    seen_cfg.add(cfg)
    names = label_names(path)
    toks, tags, is_aner = tokens_of(path)
    print("\n--", label)
    for k in range(2):
        if is_aner:
            break
        toks_s = toks[k] or []
        tags_s = tags[k] or []
        out = []
        for w, t_ in zip(toks_s, tags_s):
            nm = names[t_] if t_ is not None and 0 <= t_ < len(names) else "O"
            out.append(f"{w}/{nm}")
        print("  ", " ".join(out)[:400])

print("\n### Doublons WikiANN : exemples de phrases dupliquées")
path = FILES[9][1]  # WikiANN train
toks, tags, _ = tokens_of(path)
seen = {}
dups = []
for L in toks:
    key = " ".join((L or [])).lower()
    if key in seen:
        if len(dups) < 5:
            dups.append(key)
    else:
        seen[key] = 1
for d in dups:
    print("  ", d[:160])

print("\n### Chevauchement inter-splits WikiANN : exemples train ∩ test")
train = {" ".join(L or []).lower() for L in tokens_of(FILES[9][1])[0]}
test = {" ".join(L or []).lower() for L in tokens_of(FILES[11][1])[0]}
common = list(train & test)[:5]
for c in common:
    print("  ", c[:160])
print("  total commun:", len(train & test))
