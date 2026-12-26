# -*- coding: utf-8 -*-
"""Measured classification audit: Arabic News + Multilingual Document Classification."""
import os, json, re, collections, statistics
import pyarrow.parquet as pq

DS = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\DATASETS\CLASSIFICATION"
AR = re.compile(r"[\u0600-\u06FF]")
LAT = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")

def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals: return {}
    s = sorted(vals)
    return {"n": len(vals), "min": s[0], "max": s[-1], "mean": round(sum(vals)/len(vals), 2),
            "median": statistics.median(vals), "p95": s[int(0.95*(len(s)-1))]}

out = {}

# Arabic News
p = os.path.join(DS, "Arabic News Classification", "0000.parquet")
t = pq.read_table(p, columns=["title", "content", "category"])
title = t.column("title").to_pylist(); content = t.column("content").to_pylist(); cat = t.column("category").to_pylist()
alltext = [(x or "") + " " + (y or "") for x, y in zip(title, content)]
out["Arabic News Classification"] = {
    "rows": len(title),
    "columns": ["title", "content", "category"],
    "categories": dict(collections.Counter(cat).most_common()),
    "n_categories": len(set(cat)),
    "null_title": sum(1 for x in title if not x),
    "null_content": sum(1 for x in content if not x),
    "empty_title": sum(1 for x in title if x is not None and not x.strip()),
    "empty_content": sum(1 for x in content if x is not None and not x.strip()),
    "duplicate_titles": len(title) - len(set(title)),
    "duplicate_contents": len(content) - len(set(content)),
    "duplicate_pairs": len(alltext) - len(set(alltext)),
    "title_chars": stats([len(x) for x in title if x]),
    "content_chars": stats([len(x) for x in content if x]),
    "content_words": stats([len(x.split()) for x in content if x]),
    "script": {"arabic_chars": sum(len(AR.findall(x)) for x in alltext),
               "latin_chars": sum(len(LAT.findall(x)) for x in alltext)},
    "split": "single file, no official split",
}

# Multilingual
p = os.path.join(DS, "Multilingual Document Classification", "0000.parquet")
cols = ["id", "translated", "original", "language", "nvidia_domain", "doc_type_v1_primary",
        "doc_type_v2_primary", "doc_type_v1_secondary", "bloom_cognitive_primary",
        "educational_level_primary", "missing_content_primary", "extraction_artifacts_primary"]
t = pq.read_table(p, columns=cols)
d = {c: t.column(c).to_pylist() for c in cols}
langs = collections.Counter(d["language"])
def pref(prefixes):
    if isinstance(prefixes, str):
        prefixes = (prefixes,)
    return {k: v for k, v in langs.items() if k.lower().startswith(tuple(prefixes))}
out["Multilingual Document Classification"] = {
    "rows": len(d["id"]),
    "n_languages": len(langs),
    "languages_top": dict(langs.most_common(25)),
    "languages_all": dict(sorted(langs.items())),
    "arabic_languages": pref(("ara", "arb", "ars", "ary", "arz")),
    "french_languages": pref("fra"),
    "english_languages": pref("eng"),
    "any_eng_source_code": [k for k in langs if k.lower().startswith("eng")],
    "domains": dict(collections.Counter(d["nvidia_domain"]).most_common(20)),
    "doc_type_v1": dict(collections.Counter(d["doc_type_v1_primary"]).most_common(25)),
    "doc_type_v2": dict(collections.Counter(d["doc_type_v2_primary"]).most_common(25)),
    "doc_type_v1_secondary": dict(collections.Counter(d["doc_type_v1_secondary"]).most_common(10)),
    "bloom_primary": dict(collections.Counter(d["bloom_cognitive_primary"]).most_common()),
    "education_primary": dict(collections.Counter(d["educational_level_primary"]).most_common()),
    "missing_content_primary": dict(collections.Counter(d["missing_content_primary"]).most_common()),
    "extraction_artifacts_primary": dict(collections.Counter(d["extraction_artifacts_primary"]).most_common()),
    "duplicate_ids": len(d["id"]) - len(set(d["id"])),
    "duplicate_original": len(d["original"]) - len(set(d["original"])),
    "duplicate_translated": len(d["translated"]) - len(set(d["translated"])),
    "null_original": sum(1 for x in d["original"] if not x),
    "null_translated": sum(1 for x in d["translated"] if not x),
    "original_chars": stats([len(x) for x in d["original"] if x]),
    "translated_chars": stats([len(x) for x in d["translated"] if x]),
    "original_words": stats([len(x.split()) for x in d["original"] if x]),
    "translated_words": stats([len(x.split()) for x in d["translated"] if x]),
    "split": "single file, no official split",
    "label_type": "multi-label metadata (primary/secondary) but one primary label per field",
}

with open(r"ANALYSIS/MASTER/output/classification_stats.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=1)[:12000])
