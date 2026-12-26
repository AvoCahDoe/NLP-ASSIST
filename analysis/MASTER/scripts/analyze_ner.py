# -*- coding: utf-8 -*-
"""Measured NER audit for all parquet NER datasets present."""
import os, json, glob, re, collections
import pyarrow.parquet as pq

DS = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\DATASETS"
NER = os.path.join(DS, "NER")

AR = re.compile(r"[\u0600-\u06FF]")
LAT = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")
CYR = re.compile(r"[\u0400-\u04FF]")

def script_of(tokens):
    s = " ".join(tokens)
    a, l, c = len(AR.findall(s)), len(LAT.findall(s)), len(CYR.findall(s))
    if a > l and a > c: return "ar", a, l, c
    if c > l and c > a: return "cyr", a, l, c
    return "lat", a, l, c

def bio_entities(tags):
    ents = []
    cur = None
    for t in tags:
        t = str(t)
        if t == "O" or t == "0":
            if cur: ents.append(cur); cur = None
            continue
        if "-" in t:
            pref, typ = t.split("-", 1)
        else:
            pref, typ = "B", t
        if pref == "B" or cur is None or cur["type"] != typ:
            if cur: ents.append(cur)
            cur = {"type": typ, "len": 1}
        else:
            cur["len"] += 1
    if cur: ents.append(cur)
    return ents

def load(path, cols):
    return pq.read_table(path, columns=cols)

out = {}

# ---------- ANERCorp
p = glob.glob(os.path.join(NER, "ANERCorp", "*.parquet"))[0]
t = load(p, ["word", "tag"])
words = t.column("word").to_pylist()
tags = [str(x) for x in t.column("tag").to_pylist()]
ents = bio_entities(tags)
out["ANERCorp"] = {
    "files": [os.path.basename(p)], "rows_tokens": len(words),
    "sentences": None, "sentence_note": "token-level file; no sentence boundary available",
    "unique_forms": len(set(words)),
    "tag_counts": dict(collections.Counter(tags).most_common()),
    "entity_count": len(ents),
    "entity_types": dict(collections.Counter(e["type"] for e in ents).most_common()),
    "script": {"arabic_chars": len(AR.findall(" ".join(words))), "latin_chars": len(LAT.findall(" ".join(words)))},
    "null_words": sum(1 for w in words if w is None or w == ""),
    "splits": {"test": len(words)},
}

# ---------- AdminSet-NER
admin = {}
for p in sorted(glob.glob(os.path.join(NER, "AdminSet-NER", "*.parquet"))):
    t = load(p, ["tokens", "ner_tags"])
    toks = t.column("tokens").to_pylist()
    tags = t.column("ner_tags").to_pylist()
    n_tok = sum(len(x) for x in toks)
    all_tags = [str(y) for x in tags for y in x]
    ents = []
    for x in tags:
        ents.extend(bio_entities([str(y) for y in x]))
    admin[os.path.basename(p)] = {
        "segments": len(toks), "tokens": n_tok,
        "tag_counts": dict(collections.Counter(all_tags).most_common()),
        "entity_count": len(ents),
        "entity_types": dict(collections.Counter(e["type"] for e in ents).most_common()),
        "empty_tokens_rows": sum(1 for x in toks if not x),
        "script": script_of([w for x in toks for w in x]),
        "sample": toks[0][:35] if toks else [],
    }
out["AdminSet-NER"] = admin

# ---------- FrenchNER 4 Entities
fr = {}
for p in sorted(glob.glob(os.path.join(NER, "FrenchNER 4 Entities", "*.parquet"))):
    t = load(p, ["tokens", "ner_tags", "dataset"])
    toks = t.column("tokens").to_pylist()
    tags = t.column("ner_tags").to_pylist()
    dss = t.column("dataset").to_pylist()
    vals = collections.Counter(str(y) for x in tags for y in x)
    examples = {}
    for x, y in zip(toks, tags):
        for tok, lab in zip(x, y):
            if str(lab) not in examples and str(lab) != "0":
                examples[str(lab)] = tok
    fr[os.path.basename(p)] = {
        "segments": len(toks), "tokens": sum(len(x) for x in toks),
        "tag_values": dict(vals.most_common()),
        "tag_examples": examples,
        "dataset_sources": dict(collections.Counter(dss).most_common()),
        "script": script_of([w for x in toks for w in x]),
    }
out["FrenchNER 4 Entities"] = fr

# ---------- OpenNER 1.0
op = {}
for p in sorted(glob.glob(os.path.join(NER, "OpenNER 1.0", "*.parquet"))):
    t = load(p, ["tokens", "ner_tags"])
    toks = t.column("tokens").to_pylist()
    tags = t.column("ner_tags").to_pylist()
    vals = collections.Counter(str(y) for x in tags for y in x)
    ents = []
    for x in tags:
        ents.extend(bio_entities([str(y) for y in x]))
    op[os.path.basename(p)] = {
        "sentences": len(toks), "tokens": sum(len(x) for x in toks),
        "tag_value_count": len(vals),
        "entity_count": len(ents),
        "entity_types": dict(collections.Counter(e["type"] for e in ents).most_common()),
        "script": script_of([w for x in toks for w in x]),
        "sample_tokens": toks[0][:15] if toks else [],
    }
out["OpenNER 1.0"] = op

# cross-split duplicates for OpenNER, per config; and FrenchNER
def dup_check(files):
    seqs = {}
    for label, p in files.items():
        t = load(p, ["tokens"])
        seqs[label] = {" ".join(x) for x in t.column("tokens").to_pylist()}
    res = {}
    labels = list(seqs)
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            inter = seqs[a] & seqs[b]
            res[f"{a}__{b}"] = len(inter)
    return res

op_files = {}
for p in glob.glob(os.path.join(NER, "OpenNER 1.0", "*.parquet")):
    b = os.path.basename(p)
    split = b.split("-")[0]
    if "(" in b:
        cfg = b[b.index("("):b.index(")") + 1]
    else:
        cfg = "main"
    op_files[(cfg, split)] = p
out["OpenNER_duplicates"] = dup_check({f"{k[0]}:{k[1]}": v for k, v in op_files.items()})

fr_files = {}
for p in glob.glob(os.path.join(NER, "FrenchNER 4 Entities", "*.parquet")):
    fr_files[os.path.basename(p)] = p
out["FrenchNER_duplicates"] = dup_check(fr_files)

with open(r"ANALYSIS/MASTER/output/ner_stats.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=1)[:8000])
