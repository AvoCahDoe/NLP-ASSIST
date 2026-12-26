# -*- coding: utf-8 -*-
"""Vérifications ciblées: shard CNN dupliqué, outliers ARXIV, style des résumés arabes, artefacts LaTeX."""
import os, glob, json, hashlib, re, statistics
from collections import Counter
import pyarrow.parquet as pq
import pyarrow.compute as pc

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "DATASETS", "Summarization")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT, exist_ok=True)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def h16(s):
    return hashlib.blake2b(s.encode("utf-8", "ignore"), digest_size=16).digest()

def wc(s):
    return len(re.findall(r"\S+", s or ""))

res = {}

# ---------- 1. CNN: recalcul en excluant le shard strictement dupliqué ----------
print("=" * 90)
print("CNN/DAILYMAIL - recalcul sans le fichier dupliqué")
files = sorted(glob.glob(os.path.join(BASE, "04_CNN_DAILYMAIL_EN", "*.parquet")))
groups = {}
for f in files:
    groups.setdefault(sha256(f), []).append(f)
kept, skipped = [], []
for h, fs in groups.items():
    kept.append(fs[0])
    skipped.extend(fs[1:])
print("Fichiers ignorés (doublons exacts):", [os.path.basename(x) for x in skipped])

cnn = {"files_used": [os.path.basename(x) for x in kept], "files_skipped": [os.path.basename(x) for x in skipped], "splits": {}}
agg = {}
for f in kept:
    b = os.path.basename(f).lower()
    split = "train" if b.startswith("train") else "validation" if b.startswith("validation") else "test"
    a = agg.setdefault(split, {"rows": 0, "empty_doc": 0, "empty_sum": 0, "seen_doc": set(),
                               "seen_pair": set(), "seen_sum": set(), "ids": set(), "files": []})
    a["files"].append(os.path.basename(f))
    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(batch_size=4096, columns=["article", "highlights", "id"]):
        a["rows"] += batch.num_rows
        d = batch.column(0)
        s = batch.column(1)
        a["empty_doc"] += pc.sum(pc.equal(pc.fill_null(pc.utf8_trim_whitespace(d), ""), "")).as_py() or 0
        a["empty_sum"] += pc.sum(pc.equal(pc.fill_null(pc.utf8_trim_whitespace(s), ""), "")).as_py() or 0
        a["ids"].update(batch.column(2).to_pylist())
        for dd, ss in zip(d.to_pylist(), s.to_pylist()):
            dd = dd or ""; ss = ss or ""
            a["seen_doc"].add(h16(dd))
            a["seen_pair"].add(h16(dd + "\x1f" + ss))
            a["seen_sum"].add(h16(ss))
for split, a in agg.items():
    cnn["splits"][split] = {"files": a["files"], "rows": a["rows"], "empty_doc": a["empty_doc"],
                            "empty_sum": a["empty_sum"], "unique_docs": len(a["seen_doc"]),
                            "dup_docs": a["rows"] - len(a["seen_doc"]),
                            "unique_pairs": len(a["seen_pair"]), "dup_pairs": a["rows"] - len(a["seen_pair"]),
                            "unique_summaries": len(a["seen_sum"]), "dup_summaries": a["rows"] - len(a["seen_sum"]),
                            "unique_ids": len(a["ids"])}
cnn["total_rows_effective"] = sum(v["rows"] for v in cnn["splits"].values())
cnn["total_rows_if_all_files"] = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
print(json.dumps(cnn, indent=2, ensure_ascii=False))
res["cnn_corrected"] = cnn

# ---------- 2. ARXIV: outliers et artefacts ----------
print("=" * 90)
print("ARXIV - outliers / artefacts")
arx = {"splits": {}, "outlier_examples": []}
for f in sorted(glob.glob(os.path.join(BASE, "05_ARXIV_EN", "*.parquet"))):
    split = "train" if "train" in os.path.basename(f) else "test"
    rows = 0
    buckets = Counter()
    latex_docs = latex_xmath = latex_xcite = backslash = 0
    sum_w, doc_w = [], []
    worst = []
    for batch in pq.ParquetFile(f).iter_batches(batch_size=1024, columns=["article", "abstract"]):
        rows += batch.num_rows
        docs = batch.column(0).to_pylist(); sums = batch.column(1).to_pylist()
        for dd, ss in zip(docs, sums):
            dd = dd or ""; ss = ss or ""
            a, b = wc(dd), wc(ss)
            doc_w.append(a); sum_w.append(b)
            if "@xmath" in dd: latex_xmath += 1
            if "@xcite" in dd: latex_xcite += 1
            if "@" in dd: latex_docs += 1
            if "\\" in dd: backslash += 1
            if b > 400: buckets[">400"] += 1
            if b > 800: buckets[">800"] += 1
            if b > 2000: buckets[">2000"] += 1
            if a > 20000: buckets["doc>20000"] += 1
            if b >= a: buckets["sum>=doc"] += 1
            if b > 400:
                worst.append({"doc_words": a, "sum_words": b, "doc_head": dd[:300], "sum_head": ss[:500], "sum_tail": ss[-300:]})
    worst.sort(key=lambda x: -x["sum_words"])
    arx["splits"][split] = {
        "rows": rows, "outlier_buckets": dict(buckets),
        "docs_with_@": latex_docs, "docs_with_@xmath": latex_xmath, "docs_with_@xcite": latex_xcite,
        "docs_with_backslash": backslash,
        "doc_words_mean": round(statistics.mean(doc_w), 1), "sum_words_mean": round(statistics.mean(sum_w), 1),
        "sum_words_median": statistics.median(sum_w), "sum_words_p95": sorted(sum_w)[int(.95 * (len(sum_w) - 1))],
        "sum_words_max": max(sum_w),
    }
    arx["outlier_examples"].extend(worst[:3])
print(json.dumps(arx["splits"], indent=2, ensure_ascii=False))
print("Exemple outlier:", json.dumps(arx["outlier_examples"][0], ensure_ascii=False)[:900] if arx["outlier_examples"] else "aucun")
res["arxiv_checks"] = arx

# ---------- 3. Arabe: style meta-descriptif, titres, doublons normalisés ----------
print("=" * 90)
print("ARABE - style des résumés")
PREFIXES = ["يقدم المقال", "يعرّف المقال", "يحلل المقال", "يستعرض المقال", "يوضح المقال", "يتناول المقال",
            "يناقش المقال", "يسلط المقال", "يشرح المقال", "يركز المقال", "يتطرق المقال", "يصف المقال",
            "يستعرض", "يناقش", "يتناول", "يعرّف", "يحلل", "يوضح", "يقدم"]
ar = {"splits": {}}
for f in sorted(glob.glob(os.path.join(BASE, "02_ARABIC_SUMMARIZATION", "*.parquet"))):
    split = os.path.basename(f).replace(".parquet", "")
    rows = meta = title_eq = title_in_sum = 0
    prefix_counter = Counter()
    samples = []
    for batch in pq.ParquetFile(f).iter_batches(batch_size=2048, columns=["title", "article", "summary", "topic"]):
        rows += batch.num_rows
        for t, a, s, top in zip(*[batch.column(i).to_pylist() for i in range(4)]):
            s = s or ""; t = t or ""
            hit = next((p for p in PREFIXES if s.strip().startswith(p)), None)
            if hit:
                meta += 1
                prefix_counter[hit] += 1
            if t.strip() and t.strip() == s.strip(): title_eq += 1
            if t.strip() and t.strip() in s: title_in_sum += 1
            if len(samples) < 5:
                samples.append({"title": t, "summary": s[:350], "topic": top})
    ar["splits"][split] = {"rows": rows, "meta_prefix": meta, "share_meta_prefix": round(meta / rows, 4),
                           "title_equals_summary": title_eq, "title_in_summary": title_in_sum,
                           "top_prefixes": dict(prefix_counter.most_common(8))}
    if split == "train":
        ar["samples"] = samples
print(json.dumps(ar["splits"], indent=2, ensure_ascii=False))
res["arabic_style"] = ar

# ---------- 4. XL-Sum: outliers / titres ----------
print("=" * 90)
print("XL-SUM - outliers / titres")
xl = {"splits": {}}
for f in sorted(glob.glob(os.path.join(BASE, "XL_SUM_ARABIC", "*.parquet"))):
    split = os.path.basename(f).replace(".parquet", "")
    rows = short = long_sum = title_eq = 0
    for batch in pq.ParquetFile(f).iter_batches(batch_size=2048, columns=["title", "summary", "text"]):
        rows += batch.num_rows
        for t, s, tx in zip(*[batch.column(i).to_pylist() for i in range(3)]):
            s = s or ""; t = t or ""; tx = tx or ""
            w = wc(s)
            if w < 3: short += 1
            if w > 100: long_sum += 1
            if t.strip() and t.strip() == s.strip(): title_eq += 1
    xl["splits"][split] = {"rows": rows, "summary_under_3w": short, "summary_over_100w": long_sum,
                           "title_equals_summary": title_eq}
print(json.dumps(xl, indent=2, ensure_ascii=False))
res["xlsum_checks"] = xl

with open(os.path.join(OUT, "deep_checks.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print("\nEcrit:", os.path.join(OUT, "deep_checks.json"))
