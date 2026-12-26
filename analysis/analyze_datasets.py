# -*- coding: utf-8 -*-
"""
Analyse en lecture seule des 5 datasets de summarization.
Aucune modification des fichiers sources.
"""
import os, glob, json, hashlib, re, statistics, sys
from collections import Counter, defaultdict
import pyarrow.parquet as pq
import pyarrow.compute as pc

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "DATASETS", "Summarization")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT, exist_ok=True)

CONFIG = {
    "02_ARABIC_SUMMARIZATION": {"doc": "article", "sum": "summary", "id": None, "domain": "Actualités arabes (titre/article/résumé/topic)"},
    "03_XSUM_EN": {"doc": "document", "sum": "summary", "id": "id", "domain": "Actualités britanniques (BBC)"},
    "04_CNN_DAILYMAIL_EN": {"doc": "article", "sum": "highlights", "id": "id", "domain": "Actualités anglaises (CNN/DailyMail)"},
    "05_ARXIV_EN": {"doc": "article", "sum": "abstract", "id": None, "domain": "Articles scientifiques arXiv"},
    "XL_SUM_ARABIC": {"doc": "text", "sum": "summary", "id": "id", "domain": "Actualités arabes multilingues (XL-Sum)"},
}

AR_RE = re.compile(r"[\u0600-\u06FF]")
LAT_RE = re.compile(r"[A-Za-z]")
HTML_RE = re.compile(r"<[a-zA-Z/][^>]{0,80}>")
URL_RE = re.compile(r"(https?://|www\.)")
MULTISPACE_RE = re.compile(r"[ \t]{2,}")
REPL_RE = re.compile("\ufffd")

def h16(s):
    return hashlib.blake2b(s.encode("utf-8", "ignore"), digest_size=16).digest()

def norm(s):
    return " ".join(s.lower().split())

def discover(ds):
    files = sorted(glob.glob(os.path.join(BASE, ds, "*.parquet")))
    splits = defaultdict(list)
    for f in files:
        b = os.path.basename(f).lower()
        if b.startswith("train"):
            splits["train"].append(f)
        elif b.startswith("validation") or b.startswith("val"):
            splits["validation"].append(f)
        elif b.startswith("test"):
            splits["test"].append(f)
        else:
            splits["unknown"].append(f)
    return files, splits

def pct(vals, p):
    if not vals:
        return None
    vals = sorted(vals)
    k = (len(vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    return vals[f] + (vals[c] - vals[f]) * (k - f)

report = {}
errors = []

for ds, cfg in CONFIG.items():
    print("\n" + "=" * 100)
    print("ANALYSE:", ds)
    files, splits = discover(ds)
    dcol, scol = cfg["doc"], cfg["sum"]
    entry = {
        "dataset": ds,
        "domain": cfg["domain"],
        "files": [os.path.basename(f) for f in files],
        "splits": {},
        "columns": None,
        "schema": None,
        "examples": [],
        "language": {},
        "quality": {},
        "totals": {},
    }

    # schema (from first file)
    pf0 = pq.ParquetFile(files[0])
    entry["columns"] = [f.name for f in pf0.schema_arrow]
    entry["schema"] = [(f.name, str(f.type)) for f in pf0.schema_arrow]
    entry["num_columns"] = len(entry["columns"])

    global_doc_hashes = {}
    global_pair_hashes = {}
    global_sum_hashes = {}
    all_docs_words = []
    all_sums_words = []
    all_ratios = []
    sample_docs, sample_sums = [], []
    examples = []
    topic_counter = Counter()
    id_counter = Counter()
    total_rows = 0
    total_nulls = Counter()
    total_empty = Counter()

    for split, sfiles in splits.items():
        rows = 0
        nulls = Counter()
        empty = Counter()
        char_len_doc, char_len_sum = [], []
        word_len_doc, word_len_sum = [], []
        flags = Counter()
        exact_doc_dup = exact_sum_dup = exact_pair_dup = norm_doc_dup = 0
        seen_doc, seen_sum, seen_pair, seen_ndoc = set(), set(), set(), set()
        summ_ge_doc = short_doc = short_sum = 0
        ratios = []

        for f in sfiles:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=2048, columns=[dcol, scol]):
                d = batch.column(0)
                s = batch.column(1)
                n = batch.num_rows
                rows += n
                total_rows += n

                for name, arr in ((dcol, d), (scol, s)):
                    nulls[name] += pc.sum(pc.is_null(arr)).as_py() or 0
                    trimmed = pc.fill_null(pc.utf8_trim_whitespace(arr), "")
                    empty[name] += pc.sum(pc.equal(trimmed, "")).as_py() or 0

                dfill = pc.fill_null(d, "")
                sfill = pc.fill_null(s, "")

                # caracteres / mots
                cld = pc.utf8_length(dfill).to_pylist()
                cls = pc.utf8_length(sfill).to_pylist()
                wld = pc.count_substring_regex(dfill, r"\S+").to_pylist()
                wls = pc.count_substring_regex(sfill, r"\S+").to_pylist()
                char_len_doc.extend([x or 0 for x in cld])
                char_len_sum.extend([x or 0 for x in cls])
                word_len_doc.extend([x or 0 for x in wld])
                word_len_sum.extend([x or 0 for x in wls])
                all_docs_words.extend([x or 0 for x in wld])
                all_sums_words.extend([x or 0 for x in wls])

                # flags qualite
                flags["html_tags"] += pc.sum(pc.greater(pc.count_substring_regex(dfill, r"<[a-zA-Z/][^>]{0,80}>"), 0)).as_py() or 0
                flags["urls"] += pc.sum(pc.greater(pc.count_substring_regex(dfill, r"(https?://|www\.)"), 0)).as_py() or 0
                flags["replacement_char"] += pc.sum(pc.greater(pc.count_substring_regex(dfill, "\ufffd"), 0)).as_py() or 0
                flags["multispace"] += pc.sum(pc.greater(pc.count_substring_regex(dfill, r"[ \t]{2,}"), 0)).as_py() or 0
                flags["newlines"] += pc.sum(pc.greater(pc.count_substring_regex(dfill, r"[\r\n]"), 0)).as_py() or 0

                # listes python pour doublons / ratios / echantillons
                dl = d.to_pylist()
                sl = s.to_pylist()
                for i in range(n):
                    dd = dl[i] if dl[i] is not None else ""
                    ss = sl[i] if sl[i] is not None else ""
                    # doublons exacts
                    hd = h16(dd)
                    hs = h16(ss)
                    hp = h16(dd + "\x1f" + ss)
                    if hd in seen_doc:
                        exact_doc_dup += 1
                    else:
                        seen_doc.add(hd)
                    if hs in seen_sum:
                        exact_sum_dup += 1
                    else:
                        seen_sum.add(hs)
                    if hp in seen_pair:
                        exact_pair_dup += 1
                    else:
                        seen_pair.add(hp)
                    hnd = h16(norm(dd))
                    if hnd in seen_ndoc:
                        norm_doc_dup += 1
                    else:
                        seen_ndoc.add(hnd)
                    global_doc_hashes.setdefault(hd, set()).add(split)
                    global_pair_hashes.setdefault(hp, set()).add(split)
                    global_sum_hashes.setdefault(hs, set()).add(split)

                    wd = wld[i] or 0
                    ws = wls[i] or 0
                    if ws >= wd:
                        summ_ge_doc += 1
                    if wd < 10:
                        short_doc += 1
                    if ws < 3:
                        short_sum += 1
                    if wd > 0:
                        ratios.append(ws / wd)
                        all_ratios.append(ws / wd)

                    if len(examples) < 3 and split == "train" and i < 3 and f == sfiles[0]:
                        examples.append({
                            "split": split,
                            "document": dd[:900],
                            "summary": ss[:500],
                            "doc_words": wd,
                            "summary_words": ws,
                        })
                    if len(sample_docs) < 400:
                        sample_docs.append(dd[:3000])
                        sample_sums.append(ss[:1000])

        # stats split
        split_info = {
            "files": [os.path.basename(x) for x in sfiles],
            "rows": rows,
            "nulls": {k: v for k, v in nulls.items()},
            "empty_strings": {k: v for k, v in empty.items()},
            "doc_chars": {"mean": round(statistics.mean(char_len_doc), 1) if char_len_doc else None,
                          "median": pct(char_len_doc, .5), "p95": pct(char_len_doc, .95), "max": max(char_len_doc) if char_len_doc else None},
            "sum_chars": {"mean": round(statistics.mean(char_len_sum), 1) if char_len_sum else None,
                          "median": pct(char_len_sum, .5), "p95": pct(char_len_sum, .95), "max": max(char_len_sum) if char_len_sum else None},
            "doc_words": {"mean": round(statistics.mean(word_len_doc), 1) if word_len_doc else None,
                          "median": pct(word_len_doc, .5), "p95": pct(word_len_doc, .95), "max": max(word_len_doc) if word_len_doc else None},
            "sum_words": {"mean": round(statistics.mean(word_len_sum), 1) if word_len_sum else None,
                          "median": pct(word_len_sum, .5), "p95": pct(word_len_sum, .95), "max": max(word_len_sum) if word_len_sum else None},
            "summary_to_doc_ratio_mean": round(statistics.mean(ratios), 4) if ratios else None,
            "exact_duplicate_docs": exact_doc_dup,
            "exact_duplicate_summaries": exact_sum_dup,
            "exact_duplicate_pairs": exact_pair_dup,
            "normalized_duplicate_docs": norm_doc_dup,
            "summary_ge_doc": summ_ge_doc,
            "doc_under_10_words": short_doc,
            "summary_under_3_words": short_sum,
            "quality_flags": dict(flags),
        }
        entry["splits"][split] = split_info

        # colonnes supplementaires (topic, id)
        extra = []
        if "topic" in entry["columns"]:
            extra.append("topic")
        if cfg["id"]:
            extra.append(cfg["id"])
        for col in extra:
            vals = []
            for f in sfiles:
                for b in pq.ParquetFile(f).iter_batches(batch_size=4096, columns=[col]):
                    vals.extend(b.column(0).to_pylist())
            if col == "topic":
                topic_counter.update([v for v in vals if v])
                entry["topics"] = dict(topic_counter.most_common(20))
            if col == cfg["id"]:
                id_counter.update([v for v in vals if v is not None])

    entry["examples"] = examples
    entry["num_examples"] = total_rows

    # global dup / leakage
    def cross_split(d):
        vals = [s for s in d.values() if len(s) > 1]
        return len(vals), sum(1 for v in d.values() if len(v) > 1)

    entry["cross_split"] = {
        "documents_in_multiple_splits": sum(1 for v in global_doc_hashes.values() if len(v) > 1),
        "pairs_in_multiple_splits": sum(1 for v in global_pair_hashes.values() if len(v) > 1),
        "summaries_in_multiple_splits": sum(1 for v in global_sum_hashes.values() if len(v) > 1),
    }
    entry["totals"] = {
        "rows": total_rows,
        "unique_docs": len(global_doc_hashes),
        "unique_pairs": len(global_pair_hashes),
        "unique_summaries": len(global_sum_hashes),
        "exact_duplicate_docs": total_rows - len(global_doc_hashes),
        "exact_duplicate_pairs": total_rows - len(global_pair_hashes),
        "exact_duplicate_summaries": total_rows - len(global_sum_hashes),
    }
    if id_counter:
        entry["id_stats"] = {"total": sum(id_counter.values()), "unique": len(id_counter),
                             "duplicate_ids": sum(id_counter.values()) - len(id_counter)}
    entry["length_global"] = {
        "doc_words": {"mean": round(statistics.mean(all_docs_words), 1), "median": pct(all_docs_words, .5),
                      "p05": pct(all_docs_words, .05), "p95": pct(all_docs_words, .95), "max": max(all_docs_words)},
        "sum_words": {"mean": round(statistics.mean(all_sums_words), 1), "median": pct(all_sums_words, .5),
                      "p05": pct(all_sums_words, .05), "p95": pct(all_sums_words, .95), "max": max(all_sums_words)},
        "ratio_mean": round(statistics.mean(all_ratios), 4),
    }

    # langue (scripts) sur echantillon
    ar_doc = [len(AR_RE.findall(t)) / max(1, len(t)) for t in sample_docs]
    la_doc = [len(LAT_RE.findall(t)) / max(1, len(t)) for t in sample_docs]
    ar_sum = [len(AR_RE.findall(t)) / max(1, len(t)) for t in sample_sums]
    la_sum = [len(LAT_RE.findall(t)) / max(1, len(t)) for t in sample_sums]
    n = len(sample_docs)
    entry["language"] = {
        "sample_size_docs": n,
        "mean_arabic_char_ratio_docs": round(statistics.mean(ar_doc), 4) if ar_doc else None,
        "mean_latin_char_ratio_docs": round(statistics.mean(la_doc), 4) if la_doc else None,
        "mean_arabic_char_ratio_summaries": round(statistics.mean(ar_sum), 4) if ar_sum else None,
        "mean_latin_char_ratio_summaries": round(statistics.mean(la_sum), 4) if la_sum else None,
        "share_docs_majority_arabic": round(sum(1 for x in ar_doc if x > 0.30) / n, 4) if n else None,
        "share_docs_majority_latin": round(sum(1 for x in la_doc if x > 0.30) / n, 4) if n else None,
    }

    # abstractivite: couverture lexicale du resume par le document (echantillon)
    covs = []
    for dd, ss in zip(sample_docs[:250], sample_sums[:250]):
        dw = set(re.findall(r"\w+", dd.lower()))
        sw = set(re.findall(r"\w+", ss.lower()))
        if sw:
            covs.append(len(dw & sw) / len(sw))
    entry["lexical_coverage_summary_by_doc"] = round(statistics.mean(covs), 4) if covs else None
    entry["lexical_coverage_sample"] = len(covs)

    report[ds] = entry
    print(f"  rows={total_rows}  unique_docs={len(global_doc_hashes)}  dup_docs={total_rows-len(global_doc_hashes)}")
    print(f"  doc_words_mean={entry['length_global']['doc_words']['mean']}  sum_words_mean={entry['length_global']['sum_words']['mean']}")
    print(f"  arabic_ratio_docs={entry['language']['mean_arabic_char_ratio_docs']}  latin_ratio_docs={entry['language']['mean_latin_char_ratio_docs']}")
    print(f"  coverage={entry['lexical_coverage_summary_by_doc']}  cross_split_docs={entry['cross_split']['documents_in_multiple_splits']}")

with open(os.path.join(OUT, "analysis.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print("\nJSON écrit:", os.path.join(OUT, "analysis.json"))
print("Erreurs:", errors if errors else "aucune")
