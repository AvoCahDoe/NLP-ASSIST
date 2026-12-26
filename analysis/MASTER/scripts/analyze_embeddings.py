# -*- coding: utf-8 -*-
"""Measured embeddings audit: MIRACL, WikiMatrix, STS17."""
import os, json, gzip, re, collections, statistics
import pyarrow.parquet as pq

DS = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\DATASETS\EMBEDDINGS"
AR = re.compile(r"[\u0600-\u06FF]")
LAT = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")
CYR = re.compile(r"[\u0400-\u04FF]")
HAN = re.compile(r"[\u4E00-\u9FFF]")
DEVA = re.compile(r"[\u0900-\u097F]")

def script_mix(texts, limit=None):
    a = l = c = h = d = 0
    for s in (texts[:limit] if limit else texts):
        s = s or ""
        a += len(AR.findall(s)); l += len(LAT.findall(s)); c += len(CYR.findall(s))
        h += len(HAN.findall(s)); d += len(DEVA.findall(s))
    total = max(1, a + l + c + h + d)
    return {"arabic_pct": round(100*a/total, 2), "latin_pct": round(100*l/total, 2),
            "cyrillic_pct": round(100*c/total, 2), "han_pct": round(100*h/total, 2),
            "devanagari_pct": round(100*d/total, 2), "total_chars": total}

def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals: return {}
    s = sorted(vals)
    return {"n": len(vals), "mean": round(sum(vals)/len(vals), 2), "median": statistics.median(vals),
            "p95": s[int(0.95*(len(s)-1))], "max": s[-1]}

out = {}

# MIRACL
mi = {}
for fn in sorted(os.listdir(os.path.join(DS, "MIRACL"))):
    if not fn.endswith(".parquet"): continue
    p = os.path.join(DS, "MIRACL", fn)
    t = pq.read_table(p, columns=["anchor", "positive", "negative"])
    a = t.column("anchor").to_pylist(); pos = t.column("positive").to_pylist(); neg = t.column("negative").to_pylist()
    mi[fn] = {
        "rows_triplets": len(a),
        "unique_anchors": len(set(a)),
        "duplicate_anchors": len(a) - len(set(a)),
        "empty_anchor": sum(1 for x in a if not x),
        "empty_positive": sum(1 for x in pos if not x),
        "empty_negative": sum(1 for x in neg if not x),
        "anchor_chars": stats([len(x) for x in a if x]),
        "positive_chars": stats([len(x) for x in pos if x]),
        "script_anchor": script_mix(a),
        "script_positive": script_mix(pos, limit=50000),
    }
out["MIRACL"] = mi

# WikiMatrix
wm = {}
for fn in sorted(os.listdir(os.path.join(DS, "WikiMatrix"))):
    if not fn.endswith(".parquet"): continue
    p = os.path.join(DS, "WikiMatrix", fn)
    t = pq.read_table(p, columns=["english", "non_english"])
    e = t.column("english").to_pylist(); n = t.column("non_english").to_pylist()
    wm[fn] = {
        "rows_pairs": len(e),
        "unique_english": len(set(e)), "duplicate_english": len(e) - len(set(e)),
        "unique_non_english": len(set(n)), "duplicate_non_english": len(e) - len(set(n)),
        "empty_english": sum(1 for x in e if not x),
        "empty_non_english": sum(1 for x in n if not x),
        "english_chars": stats([len(x) for x in e if x]),
        "non_english_chars": stats([len(x) for x in n if x]),
        "script_non_english": script_mix(n, limit=100000),
    }
out["WikiMatrix"] = wm

# STS17
sts = {}
folder = os.path.join(DS, "STS17 Crosslingual STS")
for fn in sorted(os.listdir(folder)):
    if not fn.endswith(".jsonl.gz"): continue
    rows = []
    with gzip.open(os.path.join(folder, fn), "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line: rows.append(json.loads(line))
    keys = sorted(rows[0].keys()) if rows else []
    scores = [r.get("score") for r in rows if r.get("score") is not None]
    sts[fn] = {
        "rows_pairs": len(rows), "keys": keys,
        "score_distribution": dict(collections.Counter(scores).most_common()),
        "score_min": min(scores) if scores else None, "score_max": max(scores) if scores else None,
        "score_mean": round(statistics.mean(scores), 3) if scores else None,
        "duplicate_pairs": len(rows) - len(set((r.get("sentence1"), r.get("sentence2")) for r in rows)),
        "sample": {k: (str(v)[:100] if not isinstance(v, (int, float)) else v) for k, v in (rows[0] if rows else {}).items()},
    }
out["STS17"] = sts

with open(r"ANALYSIS/MASTER/output/embeddings_stats.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

for k, v in out.items():
    print("=" * 60, k)
    print(json.dumps(v, ensure_ascii=False, indent=1)[:7000])
