# -*- coding: utf-8 -*-
"""Embeddings audit v2: unique examples, language identification, overlaps."""
import os, json, gzip, collections, re, statistics
import pyarrow.parquet as pq

DS = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\DATASETS\EMBEDDINGS"
out = {}

# MIRACL grouped configs
groups = {
    "Arabic": ["train-00000-of-00003.parquet", "train-00001-of-00003.parquet", "train-00002-of-00003.parquet"],
    "English": ["train-00000-of-00003 (1).parquet", "train-00001-of-00003 (1).parquet", "train-00002-of-00003 (1).parquet"],
    "French": ["train-00000-of-00001.parquet"],
}
mi = {}
for cfg, files in groups.items():
    trip = set(); anchors = set(); pos = set(); neg = set(); nrows = 0
    per = {}
    for fn in files:
        t = pq.read_table(os.path.join(DS, "MIRACL", fn), columns=["anchor", "positive", "negative"])
        a = t.column("anchor").to_pylist(); p = t.column("positive").to_pylist(); n = t.column("negative").to_pylist()
        per[fn] = {"rows": len(a), "unique_anchors": len(set(a)), "unique_triplets": len(set(zip(a, p, n)))}
        nrows += len(a)
        anchors.update(a); pos.update(p); neg.update(n)
        trip.update(zip(a, p, n))
    mi[cfg] = {"files": files, "rows": nrows, "unique_triplets": len(trip),
               "unique_anchors": len(anchors), "unique_positives": len(pos),
               "unique_negatives": len(neg), "per_file": per,
               "duplicate_rows_vs_unique": nrows - len(trip),
               "avg_positive_per_query": round(len(trip)/max(1,len(anchors)), 2)}
out["MIRACL"] = mi

# WikiMatrix language heuristic
LANG_HINTS = {
    "fr": ["le", "la", "les", "des", "une", "est", "dans", "pour", "avec", "sur", "pas", "qui"],
    "es": ["el", "la", "los", "las", "una", "es", "en", "para", "con", "por", "que", "del"],
    "de": ["der", "die", "das", "und", "ist", "in", "den", "von", "mit", "auf", "nicht", "ein"],
    "it": ["il", "la", "le", "di", "che", "è", "per", "con", "una", "dei", "non", "del"],
    "pt": ["o", "a", "os", "as", "de", "que", "e", "para", "com", "uma", "não", "do"],
    "nl": ["de", "het", "een", "van", "en", "in", "is", "dat", "op", "voor", "niet", "met"],
    "en": ["the", "of", "and", "to", "in", "is", "that", "for", "with", "on", "as", "was"],
}
def guess_lang(texts):
    counts = {k: 0 for k in LANG_HINTS}
    for s in texts:
        toks = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", (s or "").lower())
        for k, words in LANG_HINTS.items():
            counts[k] += sum(1 for w in toks if w in words)
    return dict(sorted(counts.items(), key=lambda x: -x[1]))

wm = {}
for fn in ["train-00000-of-00001 (1).parquet", "dev-00000-of-00001 (1).parquet"]:
    t = pq.read_table(os.path.join(DS, "WikiMatrix", fn), columns=["english", "non_english"])
    e = t.column("english").to_pylist(); n = t.column("non_english").to_pylist()
    wm[fn] = {"rows": len(e), "unique_pairs": len(set(zip(e, n))),
              "duplicate_pairs": len(e) - len(set(zip(e, n))),
              "lang_guess_sample_2000": guess_lang(n[:2000]),
              "sample_non_english": n[:8]}
out["WikiMatrix"] = wm

# STS17 language fields + overlaps
sts = {}
folder = os.path.join(DS, "STS17 Crosslingual STS")
sets = {}
for fn in sorted(os.listdir(folder)):
    if not fn.endswith(".jsonl.gz"): continue
    rows = []
    with gzip.open(os.path.join(folder, fn), "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip(): rows.append(json.loads(line))
    lang = collections.Counter(r.get("lang") for r in rows)
    sets[fn] = set((r.get("sentence1"), r.get("sentence2")) for r in rows)
    sts[fn] = {"rows": len(rows), "lang_field": dict(lang),
               "unique_pairs": len(sets[fn]),
               "score_mean": round(statistics.mean([r["score"] for r in rows]), 3)}
out["STS17"] = sts
# overlaps
ov = {}
ks = list(sets)
for i in range(len(ks)):
    for j in range(i+1, len(ks)):
        ov[f"{ks[i]}__{ks[j]}"] = len(sets[ks[i]] & sets[ks[j]])
out["STS17_overlaps"] = ov

with open(r"ANALYSIS/MASTER/output/embeddings_stats_v2.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=1))
