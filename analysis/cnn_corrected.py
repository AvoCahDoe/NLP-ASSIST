# -*- coding: utf-8 -*-
import os, glob, hashlib, json, statistics
import pyarrow.parquet as pq
import pyarrow.compute as pc

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "DATASETS", "Summarization", "04_CNN_DAILYMAIL_EN")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def h16(s):
    return hashlib.blake2b(s.encode("utf-8", "ignore"), digest_size=16).digest()

def pct(v, p):
    v = sorted(v); k = (len(v) - 1) * p; f = int(k); c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)

files = sorted(glob.glob(os.path.join(BASE, "*.parquet")))
groups = {}
for f in files:
    groups.setdefault(sha256(f), []).append(f)
kept = [fs[0] for fs in groups.values()]

agg = {}
global_docs = {}
for f in kept:
    b = os.path.basename(f).lower()
    split = "train" if b.startswith("train") else "validation" if b.startswith("validation") else "test"
    a = agg.setdefault(split, {"files": [], "rows": 0, "dw": [], "sw": [],
                               "flags": {"html": 0, "url": 0, "repl": 0, "multispace": 0},
                               "sum_ge_doc": 0, "short_doc": 0, "short_sum": 0})
    a["files"].append(os.path.basename(f))
    for batch in pq.ParquetFile(f).iter_batches(batch_size=2048, columns=["article", "highlights"]):
        a["rows"] += batch.num_rows
        d = pc.fill_null(batch.column(0), "")
        s = pc.fill_null(batch.column(1), "")
        x = pc.count_substring_regex(d, r"\S+").to_pylist()
        y = pc.count_substring_regex(s, r"\S+").to_pylist()
        a["dw"].extend(x); a["sw"].extend(y)
        a["flags"]["html"] += pc.sum(pc.greater(pc.count_substring_regex(d, r"<[a-zA-Z/][^>]{0,80}>"), 0)).as_py() or 0
        a["flags"]["url"] += pc.sum(pc.greater(pc.count_substring_regex(d, r"(https?://|www\.)"), 0)).as_py() or 0
        a["flags"]["repl"] += pc.sum(pc.greater(pc.count_substring_regex(d, "\ufffd"), 0)).as_py() or 0
        a["flags"]["multispace"] += pc.sum(pc.greater(pc.count_substring_regex(d, r"[ \t]{2,}"), 0)).as_py() or 0
        for wd, ws, dd in zip(x, y, d.to_pylist()):
            if ws >= wd: a["sum_ge_doc"] += 1
            if wd < 10: a["short_doc"] += 1
            if ws < 3: a["short_sum"] += 1
            global_docs.setdefault(h16(dd), set()).add(split)

res = {"files_used": [os.path.basename(f) for f in kept], "splits": {}}
for split, a in agg.items():
    res["splits"][split] = {
        "files": a["files"], "rows": a["rows"],
        "doc_words": {"mean": round(statistics.mean(a["dw"]), 1), "median": pct(a["dw"], .5),
                      "p95": pct(a["dw"], .95), "max": max(a["dw"])},
        "sum_words": {"mean": round(statistics.mean(a["sw"]), 1), "median": pct(a["sw"], .5),
                      "p95": pct(a["sw"], .95), "max": max(a["sw"])},
        "ratio": round(sum(a["sw"]) / sum(a["dw"]), 4),
        "sum_ge_doc": a["sum_ge_doc"], "doc_under_10w": a["short_doc"], "summary_under_3w": a["short_sum"],
        "flags": a["flags"],
    }
res["total_rows"] = sum(v["rows"] for v in res["splits"].values())
res["unique_docs_global"] = len(global_docs)
res["cross_split_docs"] = sum(1 for v in global_docs.values() if len(v) > 1)
print(json.dumps(res, indent=2, ensure_ascii=False))

with open(os.path.join(OUT, "cnn_corrected_full.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2)
