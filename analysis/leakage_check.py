# -*- coding: utf-8 -*-
"""Détection de fuite: le résumé (ou ses phrases) apparaît-il dans le document ?"""
import os, glob, json, re
import pyarrow.parquet as pq

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "DATASETS", "Summarization")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

CFG = {
    "02_ARABIC_SUMMARIZATION": ("article", "summary"),
    "03_XSUM_EN": ("document", "summary"),
    "04_CNN_DAILYMAIL_EN": ("article", "highlights"),
    "05_ARXIV_EN": ("article", "abstract"),
    "XL_SUM_ARABIC": ("text", "summary"),
}

def norm(s):
    return re.sub(r"\s+", " ", (s or "").lower()).strip()

res = {}
for ds, (dc, sc) in CFG.items():
    files = sorted(glob.glob(os.path.join(BASE, ds, "*.parquet")))
    # éviter le shard CNN dupliqué
    if ds == "04_CNN_DAILYMAIL_EN":
        files = [f for f in files if "(1)" not in os.path.basename(f)]
    n = 0
    full_in = 0
    first100_in = 0
    any_sentence_in = 0
    sent_checked = 0
    examples = []
    for f in files:
        pf = pq.ParquetFile(f)
        n_file = 0
        for b in pf.iter_batches(batch_size=512, columns=[dc, sc]):
            for d, s in zip(b.column(0).to_pylist(), b.column(1).to_pylist()):
                if n_file >= 300:
                    break
                d = norm(d); s = norm(s)
                if not d or not s:
                    continue
                n += 1; n_file += 1
                if s in d:
                    full_in += 1
                    if len(examples) < 2:
                        examples.append({"type": "full", "doc": d[:300], "sum": s[:300]})
                if s[:100] in d:
                    first100_in += 1
                # phrases (split naïf sur . ! ? et retour ligne déjà normalisé)
                sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", s) if len(x.strip()) > 20]
                if sents:
                    sent_checked += 1
                    if any(x in d for x in sents):
                        any_sentence_in += 1
            if n_file >= 300:
                break
    res[ds] = {"sampled": n, "full_summary_in_doc": full_in,
               "rate_full": round(full_in / n, 4) if n else None,
               "first100_chars_in_doc": first100_in,
               "rate_first100": round(first100_in / n, 4) if n else None,
               "rows_with_at_least_one_sentence_in_doc": any_sentence_in,
               "rate_any_sentence": round(any_sentence_in / sent_checked, 4) if sent_checked else None,
               "examples": examples}
    print(ds, json.dumps({k: v for k, v in res[ds].items() if k != "examples"}, ensure_ascii=False))
    for ex in examples:
        print("   DOC:", ex["doc"][:160])
        print("   SUM:", ex["sum"][:160])

with open(os.path.join(OUT, "leakage_check.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2)
