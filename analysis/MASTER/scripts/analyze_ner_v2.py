# -*- coding: utf-8 -*-
"""NER audit v2: decode ClassLabel indices, entity spans, duplicates per config."""
import os, json, glob, re, collections
import pyarrow.parquet as pq

DS = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\DATASETS"
NER = os.path.join(DS, "NER")
AR = re.compile(r"[\u0600-\u06FF]")
LAT = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")

def label_names(path):
    md = pq.ParquetFile(path).schema_arrow.metadata or {}
    raw = md.get(b"huggingface")
    if not raw: return {}
    info = json.loads(raw.decode("utf-8"))
    out = {}
    for k, spec in info.get("info", {}).get("features", {}).items():
        if isinstance(spec, dict) and spec.get("_type") == "ClassLabel":
            out[k] = spec["names"]
        elif isinstance(spec, dict) and spec.get("_type") == "List":
            feat = spec.get("feature")
            if isinstance(feat, dict) and feat.get("_type") == "ClassLabel":
                out[k] = feat["names"]
    return out

def bio_entities(tags):
    ents, cur = [], None
    for t in tags:
        if t == "O" or t == 0 or t == "0":
            if cur: ents.append(cur); cur = None
            continue
        if "-" in str(t):
            pref, typ = str(t).split("-", 1)
        else:
            pref, typ = "B", str(t)
        if pref == "B" or cur is None or cur["type"] != typ:
            if cur: ents.append(cur)
            cur = {"type": typ, "len": 1}
        else:
            cur["len"] += 1
    if cur: ents.append(cur)
    return ents

def script_of(tokens):
    s = " ".join(tokens)
    a, l = len(AR.findall(s)), len(LAT.findall(s))
    return {"arabic_chars": a, "latin_chars": l,
            "dominant": "ar" if a > l else "lat"}

out = {}

# ---- ANERCorp stays token-level
p = glob.glob(os.path.join(NER, "ANERCorp", "*.parquet"))[0]
t = pq.read_table(p, columns=["word", "tag"])
words = t.column("word").to_pylist()
tags = [str(x) for x in t.column("tag").to_pylist()]
ents = bio_entities(tags)
out["ANERCorp"] = {"rows_tokens": len(words), "sentences": None,
                   "unique_forms": len(set(words)),
                   "tag_counts": dict(collections.Counter(tags).most_common()),
                   "entities": len(ents),
                   "entity_types": dict(collections.Counter(e["type"] for e in ents).most_common()),
                   "script": script_of(words), "splits": {"test": len(words)},
                   "empty_tokens": sum(1 for w in words if not w)}

# ---- AdminSet
admin = {}
for p in sorted(glob.glob(os.path.join(NER, "AdminSet-NER", "*.parquet"))):
    t = pq.read_table(p, columns=["tokens", "ner_tags"])
    toks = t.column("tokens").to_pylist(); tags = t.column("ner_tags").to_pylist()
    all_tags = [str(y) for x in tags for y in x]
    ents = []
    for x in tags: ents.extend(bio_entities([str(y) for y in x]))
    admin[os.path.basename(p)] = {"segments": len(toks), "tokens": sum(len(x) for x in toks),
        "tag_counts": dict(collections.Counter(all_tags).most_common()),
        "entities": len(ents),
        "entity_types": dict(collections.Counter(e["type"] for e in ents).most_common()),
        "script": script_of([w for x in toks for w in x])}
out["AdminSet-NER"] = admin

# ---- FrenchNER (token-level labels, group consecutive)
fr = {}
for p in sorted(glob.glob(os.path.join(NER, "FrenchNER 4 Entities", "*.parquet"))):
    t = pq.read_table(p, columns=["tokens", "ner_tags", "dataset"])
    toks = t.column("tokens").to_pylist(); tags = t.column("ner_tags").to_pylist()
    dss = t.column("dataset").to_pylist()
    val_counts = collections.Counter()
    span_counts = collections.Counter()
    examples = {}
    per_src = collections.defaultdict(collections.Counter)
    for x, y, src in zip(toks, tags, dss):
        cur = 0
        for tok, lab in zip(x, y):
            lab = int(lab)
            val_counts[lab] += 1
            per_src[src][lab] += 1
            if lab != 0:
                if lab not in examples:
                    examples[lab] = tok
                if lab != cur:
                    span_counts[lab] += 1
            cur = lab
    fr[os.path.basename(p)] = {"segments": len(toks), "tokens": sum(len(x) for x in toks),
        "label_token_counts": dict(val_counts.most_common()),
        "label_span_counts": dict(span_counts.most_common()),
        "label_examples": examples,
        "sources": dict(collections.Counter(dss).most_common()),
        "label_counts_by_source": {k: dict(v.most_common()) for k, v in per_src.items()},
        "script": script_of([w for x in toks for w in x])}
out["FrenchNER 4 Entities"] = fr

# ---- OpenNER with decoded labels
op = {}
for p in sorted(glob.glob(os.path.join(NER, "OpenNER 1.0", "*.parquet"))):
    names = label_names(p).get("ner_tags", [])
    t = pq.read_table(p, columns=["tokens", "ner_tags"])
    toks = t.column("tokens").to_pylist(); tags = t.column("ner_tags").to_pylist()
    decoded = [[names[i] if 0 <= i < len(names) else str(i) for i in x] for x in tags]
    ents = []
    for x in decoded: ents.extend(bio_entities(x))
    op[os.path.basename(p)] = {"sentences": len(toks), "tokens": sum(len(x) for x in toks),
        "labels_present": len(set(y for x in decoded for y in x)),
        "tag_counts": dict(collections.Counter(y for x in decoded for y in x).most_common()),
        "entities": len(ents),
        "entity_types": dict(collections.Counter(e["type"] for e in ents).most_common()),
        "script": script_of([w for x in toks for w in x])}
out["OpenNER 1.0"] = op

# duplicates per config
def dup(files):
    seqs = {}
    for lab, p in files.items():
        t = pq.read_table(p, columns=["tokens"])
        seqs[lab] = {" ".join(x) for x in t.column("tokens").to_pylist()}
    res = {}
    ks = list(seqs)
    for i in range(len(ks)):
        for j in range(i+1, len(ks)):
            inter = seqs[ks[i]] & seqs[ks[j]]
            if inter:
                res[f"{ks[i]}__{ks[j]}"] = len(inter)
    return res

groups = collections.defaultdict(dict)
for p in glob.glob(os.path.join(NER, "OpenNER 1.0", "*.parquet")):
    b = os.path.basename(p)
    split = b.split("-")[0]
    cfg = b[b.index("("):b.index(")")+1] if "(" in b else "main"
    groups[cfg][split] = p
out["OpenNER_duplicates"] = {cfg: dup(d) for cfg, d in groups.items()}

fr_files = {os.path.basename(p): p for p in glob.glob(os.path.join(NER, "FrenchNER 4 Entities", "*.parquet"))}
out["FrenchNER_duplicates"] = dup(fr_files)

# totals
tot_rows = out["ANERCorp"]["rows_tokens"] + sum(v["tokens"] for v in admin.values()) + sum(v["tokens"] for v in fr.values()) + sum(v["tokens"] for v in op.values())
out["TOTAL_TOKENS_ALL_NER"] = tot_rows
out["TOTAL_OPENNER_TOKENS"] = sum(v["tokens"] for v in op.values())

with open(r"ANALYSIS/MASTER/output/ner_stats_v2.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

for name, d in [("ADMIN", admin), ("FR", fr), ("OPENNER", op)]:
    print("=" * 60, name)
    print(json.dumps(d, ensure_ascii=False, indent=1)[:6000])
print("TOTALS", tot_rows, out["TOTAL_OPENNER_TOKENS"])
print("OPENNER DUP", json.dumps(out["OpenNER_duplicates"], indent=1))
print("FR DUP", out["FrenchNER_duplicates"])
