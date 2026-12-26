# -*- coding: utf-8 -*-
import os, sys, json, glob, re
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc

sys.path.insert(0, os.path.dirname(__file__))
from common import TextAccumulator, h16, norm_text, vocab_stats, length_stats, ratio_summary

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), "DATASETS", "TRANSLATION", "FLORES-200")
OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output", "flores.json")

LANGS = ["arb_Arab", "fra_Latn", "eng_Latn"]
LANG_LABEL = {"arb_Arab": "arabe", "fra_Latn": "français", "eng_Latn": "anglais"}

res = {
    "dataset": "FLORES-200",
    "format": "Parquet",
    "path": "DATASETS/TRANSLATION/FLORES-200",
    "files": [],
    "splits": {},
    "columns": None,
    "num_languages": None,
    "target_columns": LANGS,
    "directions": ["ar-fr", "fr-ar", "ar-en", "en-ar"],
    "text_type": "Général / multi-domaines (benchmark FLORES, non annoté dans les fichiers)",
    "notes": [],
}

col_null = {}
col_empty = {}
global_sets = {k: set() for k in ["ar", "fr", "en", "triplet", "norm_ar", "norm_fr", "norm_en"]}
all_examples = {}
split_sets = {}

for f in sorted(glob.glob(os.path.join(BASE, "*.parquet"))):
    pf = pq.ParquetFile(f)
    split = os.path.basename(f).replace(".parquet", "")
    print("FLORES", split, pf.metadata.num_rows)
    res["files"].append({"name": os.path.basename(f), "rows": pf.metadata.num_rows,
                         "size_mb": round(os.path.getsize(f) / 1048576, 3)})
    if res["columns"] is None:
        res["columns"] = [x.name for x in pf.schema_arrow]
        res["num_languages"] = len(res["columns"])
        res["arabic_script_columns"] = [c for c in res["columns"] if c.endswith("_Arab")]
        res["latin_script_columns_count"] = len([c for c in res["columns"] if c.endswith("_Latn")])

    acc = {k: TextAccumulator(LANG_LABEL[k]) for k in LANGS}
    seen = {k: set() for k in ["ar", "fr", "en", "triplet", "norm_ar", "norm_fr", "norm_en"]}
    dup = {k: 0 for k in seen}
    identical = {"ar_fr": 0, "ar_en": 0, "fr_en": 0}
    ratio_extreme = {"ar_fr": 0, "ar_en": 0, "fr_en": 0}
    ratio_vals = {"ar_fr": [], "ar_en": [], "fr_en": []}
    examples = []

    for batch in pf.iter_batches(batch_size=256):
        # complétude des 204 colonnes
        for c in res["columns"]:
            arr = batch.column(c)
            col_null[c] = col_null.get(c, 0) + int(pc.sum(pc.is_null(arr)).as_py() or 0)
            filled = pc.fill_null(arr, "")
            col_empty[c] = col_empty.get(c, 0) + int(pc.sum(pc.equal(pc.utf8_trim_whitespace(filled), "")).as_py() or 0)

        arrs = {k: batch.column(k) for k in LANGS}
        for k, a in arrs.items():
            acc[k].add(a)

        ar = arrs["arb_Arab"].to_pylist()
        fr = arrs["fra_Latn"].to_pylist()
        en = arrs["eng_Latn"].to_pylist()
        for a, f_, e in zip(ar, fr, en):
            a = a or ""; f_ = f_ or ""; e = e or ""
            na, nf, ne = norm_text(a), norm_text(f_), norm_text(e)
            hs = {
                "ar": h16(a), "fr": h16(f_), "en": h16(e),
                "triplet": h16(a + "\x1f" + f_ + "\x1f" + e),
                "norm_ar": h16(na), "norm_fr": h16(nf), "norm_en": h16(ne),
            }
            for k, x in hs.items():
                if x in seen[k]:
                    dup[k] += 1
                else:
                    seen[k].add(x)
                global_sets[k].add(x)
            if na and na == nf: identical["ar_fr"] += 1
            if na and na == ne: identical["ar_en"] += 1
            if nf and nf == ne: identical["fr_en"] += 1
            if na and nf:
                wa, wf = len(na.split()), len(nf.split())
                if wa and wf:
                    r = wf / wa
                    ratio_vals["ar_fr"].append(r)
                    if r < 1/3 or r > 3: ratio_extreme["ar_fr"] += 1
            if na and ne:
                wa, we = len(na.split()), len(ne.split())
                if wa and we:
                    r = we / wa
                    ratio_vals["ar_en"].append(r)
                    if r < 1/3 or r > 3: ratio_extreme["ar_en"] += 1
            if nf and ne:
                wf, we = len(nf.split()), len(ne.split())
                if wf and we:
                    r = we / wf
                    ratio_vals["fr_en"].append(r)
                    if r < 1/3 or r > 3: ratio_extreme["fr_en"] += 1
            if len(examples) < 3:
                examples.append({"source_ar": " ".join(a.split())[:450],
                                 "target_fr": " ".join(f_.split())[:450],
                                 "target_en": " ".join(e.split())[:450]})

    split_res = {
        "rows": pf.metadata.num_rows,
        "language_stats": {k: acc[k].finalize() for k in LANGS},
        "duplicates_within_file": dup,
        "unique_within_file": {k: len(seen[k]) for k in seen},
        "identical_normalized": identical,
        "length_ratio_extremes": ratio_extreme,
        "length_ratio_stats": {k: ratio_summary(v) for k, v in ratio_vals.items()},
        "examples": examples,
    }
    res["splits"][split] = split_res
    all_examples[split] = examples
    split_sets[split] = {k: set(seen[k]) for k in seen}

# cross-split overlap
res["cross_split"] = {}
splits = list(split_sets)
for i in range(len(splits)):
    for j in range(i + 1, len(splits)):
        s1, s2 = splits[i], splits[j]
        res["cross_split"][f"{s1}__{s2}"] = {
            k: len(split_sets[s1][k] & split_sets[s2][k]) for k in split_sets[s1]
        }
res["all_columns"] = {
    "columns_with_null": {k: v for k, v in col_null.items() if v},
    "columns_with_empty": {k: v for k, v in col_empty.items() if v},
    "total_columns": len(res["columns"]),
}
res["rows_total"] = sum(v["rows"] for v in res["splits"].values())
res["pairs"] = {
    "ar-fr": res["rows_total"],
    "fr-ar": res["rows_total"],
    "ar-en": res["rows_total"],
    "en-ar": res["rows_total"],
}

# vocabulaire (complet, 2009 textes)
# rechargement simple des trois colonnes
texts = {k: [] for k in LANGS}
for f in sorted(glob.glob(os.path.join(BASE, "*.parquet"))):
    for b in pq.ParquetFile(f).iter_batches(batch_size=512, columns=LANGS):
        for k in LANGS:
            texts[k].extend([x for x in b.column(k).to_pylist() if x])
res["vocabulary"] = {k: vocab_stats(texts[k]) for k in LANGS}

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2)
print("written", OUT)
