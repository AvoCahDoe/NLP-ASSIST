# -*- coding: utf-8 -*-
import os, sys, json, glob
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc

sys.path.insert(0, os.path.dirname(__file__))
from common import TextAccumulator, h16, norm_text, vocab_stats, AR_RE, LAT_RE, ratio_summary

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
BASE = os.path.join(ROOT, "DATASETS", "TRANSLATION", "Tatoeba Parallel Sentences")
OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output", "tatoeba.json")

res = {
    "dataset": "Tatoeba Parallel Sentences",
    "format": "Parquet",
    "path": "DATASETS/TRANSLATION/Tatoeba Parallel Sentences",
    "files": [],
    "splits": {},
    "columns": ["english", "non_english"],
    "languages": ["anglais", "arabe (non_english, à confirmer par script)"],
    "directions": ["en-ar", "ar-en"],
    "text_type": "Conversationnel / phrases courtes (Tatoeba)",
    "notes": [],
}

split_sets = {}
all_texts = {"en": [], "ar": []}
all_examples = []
global_dup = {k: 0 for k in ["en", "ar", "pair", "norm_en", "norm_ar"]}

for f in sorted(glob.glob(os.path.join(BASE, "*.parquet"))):
    pf = pq.ParquetFile(f)
    split = os.path.basename(f).split("-")[0].replace(".parquet", "")
    print("TATOEBA", split, pf.metadata.num_rows)
    res["files"].append({"name": os.path.basename(f), "rows": pf.metadata.num_rows,
                         "size_mb": round(os.path.getsize(f) / 1048576, 3)})
    acc_en = TextAccumulator("anglais")
    acc_ar = TextAccumulator("arabe")
    seen = {k: set() for k in ["en", "ar", "pair", "norm_en", "norm_ar"]}
    dup = {k: 0 for k in seen}
    identical = 0
    ratio_ext = 0
    ratio_vals = []
    examples = []
    ar_majority = 0
    latin_majority = 0
    other_script = 0
    multi_en = {}
    multi_ar = {}

    for batch in pf.iter_batches(batch_size=1024, columns=["english", "non_english"]):
        en = batch.column(0)
        ar = batch.column(1)
        acc_en.add(en)
        acc_ar.add(ar)
        for e, a in zip(en.to_pylist(), ar.to_pylist()):
            e = e or ""; a = a or ""
            ne, na = norm_text(e), norm_text(a)
            hs = {"en": h16(e), "ar": h16(a), "pair": h16(e + "\x1f" + a),
                  "norm_en": h16(ne), "norm_ar": h16(na)}
            for k, x in hs.items():
                if x in seen[k]:
                    dup[k] += 1
                else:
                    seen[k].add(x)
            if ne and ne == na:
                identical += 1
            if ne and na:
                we, wa = len(ne.split()), len(na.split())
                if we and wa:
                    r = wa / we
                    ratio_vals.append(r)
                    if r < 1/3 or r > 3:
                        ratio_ext += 1
            # script majoritaire
            if a:
                arn = len(AR_RE.findall(a)) / max(1, len(a))
                lan = len(LAT_RE.findall(a)) / max(1, len(a))
                if arn > 0.30: ar_majority += 1
                elif lan > 0.30: latin_majority += 1
                else: other_script += 1
            if len(examples) < 3:
                examples.append({"source_en": " ".join(e.split())[:450],
                                 "target_ar": " ".join(a.split())[:450]})
            # multiplicité (approximative, par phrase normalisée)
            multi_en[ne] = multi_en.get(ne, 0) + 1
            multi_ar[na] = multi_ar.get(na, 0) + 1

    split_res = {
        "rows": pf.metadata.num_rows,
        "language_stats": {"en": acc_en.finalize(), "ar": acc_ar.finalize()},
        "non_english_script": {
            "arabic_majority": ar_majority,
            "latin_majority": latin_majority,
            "other_or_ambiguous": other_script,
            "share_arabic_majority": round(ar_majority / pf.metadata.num_rows, 4),
        },
        "duplicates_within_file": dup,
        "unique_within_file": {k: len(seen[k]) for k in seen},
        "identical_normalized": identical,
        "length_ratio_extremes": ratio_ext,
        "length_ratio_stats": ratio_summary(ratio_vals),
        "max_translations_per_english": max(multi_en.values()) if multi_en else 0,
        "max_translations_per_arabic": max(multi_ar.values()) if multi_ar else 0,
        "examples": examples,
    }
    res["splits"][split] = split_res
    split_sets[split] = {k: set(seen[k]) for k in seen}
    all_examples.extend(examples)

# cross-split overlap
res["cross_split"] = {}
splits = list(split_sets)
for i in range(len(splits)):
    for j in range(i + 1, len(splits)):
        s1, s2 = splits[i], splits[j]
        res["cross_split"][f"{s1}__{s2}"] = {k: len(split_sets[s1][k] & split_sets[s2][k]) for k in split_sets[s1]}

res["rows_total"] = sum(v["rows"] for v in res["splits"].values())
res["pairs"] = {"en-ar": res["rows_total"], "ar-en": res["rows_total"]}

# vocabulaire complet (relecture)
texts = {"en": [], "ar": []}
for f in sorted(glob.glob(os.path.join(BASE, "*.parquet"))):
    for b in pq.ParquetFile(f).iter_batches(batch_size=1024, columns=["english", "non_english"]):
        texts["en"].extend([x for x in b.column(0).to_pylist() if x])
        texts["ar"].extend([x for x in b.column(1).to_pylist() if x])
res["vocabulary"] = {k: vocab_stats(texts[k]) for k in texts}

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2)
print("written", OUT)
