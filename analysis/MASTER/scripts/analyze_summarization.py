# -*- coding: utf-8 -*-
"""Measured summarization audit: XSum, CNN/DailyMail, XL-Sum Arabic."""
import os, json, re, collections, statistics, hashlib
import pyarrow.parquet as pq

DS = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\DATASETS\Summarization"
AR = re.compile(r"[\u0600-\u06FF]")
LAT = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")

def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals: return {}
    s = sorted(vals)
    return {"n": len(vals), "min": s[0], "max": s[-1], "mean": round(sum(vals)/len(vals), 2),
            "median": statistics.median(vals), "p95": s[int(0.95*(len(s)-1))]}

def analyze_file(path, doc_col, sum_col):
    t = pq.read_table(path, columns=[doc_col, sum_col])
    docs = t.column(doc_col).to_pylist()
    sums = t.column(sum_col).to_pylist()
    pairs = [(d, s) for d, s in zip(docs, sums) if d and s]
    dl = [len(d) for d, _ in pairs]
    sl = [len(s) for _, s in pairs]
    dw = [len(d.split()) for d, _ in pairs]
    sw = [len(s.split()) for _, s in pairs]
    ratios = [len(s)/len(d) for d, s in pairs if len(d) > 0]
    alltext = " ".join(d for d, _ in pairs) + " " + " ".join(s for _, s in pairs)
    return {
        "rows": len(docs),
        "non_empty_pairs": len(pairs),
        "null_docs": sum(1 for d in docs if not d),
        "null_summaries": sum(1 for s in sums if not s),
        "duplicate_documents": len(docs) - len(set(docs)),
        "duplicate_summaries": len(sums) - len(set(sums)),
        "duplicate_pairs": len(docs) - len(set(zip(docs, sums))),
        "doc_chars": stats(dl), "summary_chars": stats(sl),
        "doc_words": stats(dw), "summary_words": stats(sw),
        "compression_ratio_chars": {"mean": round(statistics.mean(ratios), 4),
                                     "median": round(statistics.median(ratios), 4)} if ratios else {},
        "script": {"arabic_chars": len(AR.findall(alltext)), "latin_chars": len(LAT.findall(alltext))},
        "doc_set_sample": list(set(docs))[:0],
    }

out = {}
# XSum
for split in ["train", "validation", "test"]:
    out[f"XSum/{split}"] = analyze_file(os.path.join(DS, "03_XSUM_EN", f"{split}.parquet"), "document", "summary")

# CNN/DM
cnn = {}
for fn in sorted(os.listdir(os.path.join(DS, "04_CNN_DAILYMAIL_EN"))):
    if fn.endswith(".parquet"):
        cnn[fn] = analyze_file(os.path.join(DS, "04_CNN_DAILYMAIL_EN", fn), "article", "highlights")
out["CNN_DailyMail"] = cnn

# XL-Sum
for split in ["train", "validation", "test"]:
    out[f"XLSum_AR/{split}"] = analyze_file(os.path.join(DS, "XL_SUM_ARABIC", f"{split}.parquet"), "text", "summary")

# Cross-split duplicates by exact document text
def split_docs(task, path_map, doc_col):
    sets = {}
    for split, p in path_map.items():
        t = pq.read_table(p, columns=[doc_col])
        sets[split] = set(t.column(doc_col).to_pylist())
    res = {}
    ks = list(sets)
    for i in range(len(ks)):
        for j in range(i+1, len(ks)):
            inter = sets[ks[i]] & sets[ks[j]]
            res[f"{ks[i]}__{ks[j]}"] = len(inter)
    return res

out["XSum_cross_split_dup"] = split_docs("xsum", {
    "train": os.path.join(DS, "03_XSUM_EN", "train.parquet"),
    "validation": os.path.join(DS, "03_XSUM_EN", "validation.parquet"),
    "test": os.path.join(DS, "03_XSUM_EN", "test.parquet")}, "document")
out["XLSum_cross_split_dup"] = split_docs("xlsum", {
    "train": os.path.join(DS, "XL_SUM_ARABIC", "train.parquet"),
    "validation": os.path.join(DS, "XL_SUM_ARABIC", "validation.parquet"),
    "test": os.path.join(DS, "XL_SUM_ARABIC", "test.parquet")}, "text")

# physical duplicate check CNN train shard 2
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1024*1024), b""): h.update(c)
    return h.hexdigest()
a = os.path.join(DS, "04_CNN_DAILYMAIL_EN", "train-00002-of-00003.parquet")
b = os.path.join(DS, "04_CNN_DAILYMAIL_EN", "train-00002-of-00003 (1).parquet")
out["CNN_shard2_identical"] = {"sha_a": sha(a), "sha_b": sha(b), "same": sha(a) == sha(b)}

with open(r"ANALYSIS/MASTER/output/summarization_stats.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

for k, v in out.items():
    if isinstance(v, dict) and "rows" in v:
        print(k, "rows", v["rows"], "pairs", v["non_empty_pairs"], "dup_docs", v["duplicate_documents"],
              "doc_words_med", v["doc_words"].get("median"), "sum_words_med", v["summary_words"].get("median"))
    else:
        print(k, json.dumps(v, ensure_ascii=False)[:300])
