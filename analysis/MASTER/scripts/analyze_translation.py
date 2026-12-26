# -*- coding: utf-8 -*-
"""Measured translation audit: FLORES-200 and MultiUN local shards."""
import os, json, collections, statistics
import pyarrow.parquet as pq

DS = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\DATASETS\TRANSLATION"

def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals: return {}
    s = sorted(vals)
    return {"n": len(vals), "min": s[0], "max": s[-1], "mean": round(sum(vals)/len(vals), 2),
            "median": statistics.median(vals), "p95": s[int(0.95*(len(s)-1))]}

out = {}

# FLORES
fl = {}
for split, fn in [("dev", "dev.parquet"), ("devtest", "devtest.parquet")]:
    p = os.path.join(DS, "FLORES-200", fn)
    t = pq.read_table(p)
    cols = t.schema.names
    n = t.num_rows
    nulls = {c: sum(1 for x in t.column(c).to_pylist() if not x) for c in cols}
    lens = {c: [len(x) for x in t.column(c).to_pylist() if x] for c in cols}
    fl[split] = {
        "rows": n, "n_columns": len(cols),
        "has_arb_Arab": "arb_Arab" in cols,
        "has_fra_Latn": "fra_Latn" in cols,
        "has_eng_Latn": "eng_Latn" in cols,
        "columns_sample": cols[:10] + ["..."] + cols[-5:],
        "columns_total": len(cols),
        "null_counts_nonzero": {k: v for k, v in nulls.items() if v},
        "mean_chars_arb": round(statistics.mean(lens["arb_Arab"]), 2) if "arb_Arab" in lens else None,
        "mean_chars_fra": round(statistics.mean(lens["fra_Latn"]), 2) if "fra_Latn" in lens else None,
        "mean_chars_eng": round(statistics.mean(lens["eng_Latn"]), 2) if "eng_Latn" in lens else None,
        "duplicate_arb": len(lens.get("arb_Arab", [])) - len(set(t.column("arb_Arab").to_pylist())) if "arb_Arab" in cols else None,
        "duplicate_fra": len(lens.get("fra_Latn", [])) - len(set(t.column("fra_Latn").to_pylist())) if "fra_Latn" in cols else None,
        "duplicate_eng": len(lens.get("eng_Latn", [])) - len(set(t.column("eng_Latn").to_pylist())) if "eng_Latn" in cols else None,
    }
# overlap dev/devtest by arb sentence
d1 = set(pq.read_table(os.path.join(DS, "FLORES-200", "dev.parquet"), columns=["arb_Arab"]).column("arb_Arab").to_pylist())
d2 = set(pq.read_table(os.path.join(DS, "FLORES-200", "devtest.parquet"), columns=["arb_Arab"]).column("arb_Arab").to_pylist())
fl["dev_devtest_arb_overlap"] = len(d1 & d2)
out["FLORES-200"] = fl

# MultiUN
mu = {}
for fn in sorted(os.listdir(os.path.join(DS, "MultiUN"))):
    if not fn.endswith(".parquet"): continue
    p = os.path.join(DS, "MultiUN", fn)
    t = pq.read_table(p)
    col = t.column("translation").to_pylist()
    keys = collections.Counter()
    bad = 0
    ar_texts = []
    lengths = collections.defaultdict(list)
    for x in col:
        if not isinstance(x, dict):
            bad += 1; continue
        for k, v in x.items():
            keys[k] += 1
            if v: lengths[k].append(len(v))
        if x.get("ar"): ar_texts.append(x["ar"])
    md = pq.ParquetFile(p).schema_arrow.metadata or {}
    hf = md.get(b"huggingface")
    meta = {}
    if hf:
        try:
            meta = json.loads(hf.decode("utf-8")).get("info", {})
        except Exception:
            pass
    mu[fn] = {
        "rows": len(col), "keys": dict(keys), "bad_rows": bad,
        "n_ar": len(ar_texts), "duplicate_ar": len(ar_texts) - len(set(ar_texts)),
        "mean_chars": {k: round(statistics.mean(v), 2) for k, v in lengths.items()},
        "shard_info": fn,
        "hf_features": list(meta.get("features", {}).keys()),
        "hf_splits": meta.get("splits"),
    }
# cross-config Arabic overlap
a = set()
b = set()
for x in pq.read_table(os.path.join(DS, "MultiUN", "train-00000-of-00009.parquet"), columns=["translation"]).column("translation").to_pylist():
    if isinstance(x, dict) and x.get("ar"): a.add(x["ar"])
for x in pq.read_table(os.path.join(DS, "MultiUN", "train-00000-of-00010.parquet"), columns=["translation"]).column("translation").to_pylist():
    if isinstance(x, dict) and x.get("ar"): b.add(x["ar"])
mu["cross_config_ar_overlap"] = len(a & b)
out["MultiUN"] = mu

with open(r"ANALYSIS/MASTER/output/translation_stats.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=1))
