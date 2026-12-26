# -*- coding: utf-8 -*-
"""Analyse MultiUN : scan complet (nulls, vides, doublons, longueurs, ratios, scripts,
caractères suspects) + échantillon systématique de 100 000 lignes par fichier pour le
vocabulaire. Aucune donnée n'est modifiée."""

import os
import sys
import json
import glob

import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc

sys.path.insert(0, os.path.dirname(__file__))
from common import (
    TextAccumulator, h64, norm_text, vocab_stats, ratio_summary, has_flag,
    count_ratio_rows,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
BASE = os.path.join(ROOT, "DATASETS", "TRANSLATION", "MultiUN")
OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output", "multiun.json")
META_OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output", "metadata_parquet.json")

BATCH = 32768
VOCAB_MAX = 100_000
AR_PAT = "[\u0600-\u06FF]"
LAT_PAT = "[A-Za-z]"


def process_file(path):
    pf = pq.ParquetFile(path)
    n = pf.metadata.num_rows
    stype = pf.schema_arrow.field("translation").type
    field_names = [stype.field(i).name for i in range(stype.num_fields)]
    src_name, tgt_name = field_names[0], field_names[1]
    print(f"\n=== {os.path.basename(path)} | lignes={n:,} | champs={field_names} ===", flush=True)

    acc_src = TextAccumulator(src_name)
    acc_tgt = TextAccumulator(tgt_name)

    ar_h = np.empty(n, dtype=np.uint64)      # hash arabe brut
    arn_h = np.empty(n, dtype=np.uint64)     # hash arabe normalisé
    tg_h = np.empty(n, dtype=np.uint64)      # hash cible brut
    pair_h = np.empty(n, dtype=np.uint64)    # hash paire brute
    pairn_h = np.empty(n, dtype=np.uint64)   # hash paire normalisée

    ratio_chunks = []
    vocab_src, vocab_tgt = [], []
    step = max(1, n // VOCAB_MAX)

    identical_norm = 0
    ratio_extreme = 0
    src_latin_majority = 0
    tgt_arabic_majority = 0
    tgt_not_latin = 0
    src_not_arabic = 0
    tgt_nbsp = 0
    src_nbsp = 0
    tgt_leading_trailing_ws = 0
    src_leading_trailing_ws = 0

    examples = []
    idx = 0
    for b in pf.iter_batches(batch_size=BATCH, columns=["translation"]):
        sa = b.column(0)
        src = sa.field(0)
        tgt = sa.field(1)
        acc_src.add(src)
        acc_tgt.add(tgt)

        src_words = pc.count_substring_regex(pc.fill_null(src, ""), r"\S+").to_numpy(zero_copy_only=False).astype(np.int64)
        tgt_words = pc.count_substring_regex(pc.fill_null(tgt, ""), r"\S+").to_numpy(zero_copy_only=False).astype(np.int64)
        ratio = np.divide(tgt_words, src_words, out=np.zeros(src_words.shape, dtype=float), where=src_words > 0)
        ratio_chunks.append(ratio)
        ratio_extreme += int(np.sum((ratio > 0) & ((ratio < 1 / 3) | (ratio > 3))))
        identical_norm += int(np.sum(pc.equal(pc.utf8_trim_whitespace(pc.utf8_lower(pc.fill_null(src, ""))),
                                            pc.utf8_trim_whitespace(pc.utf8_lower(pc.fill_null(tgt, "")))).to_numpy(zero_copy_only=False)))

        src_ar = count_ratio_rows(src, AR_PAT)
        src_lat = count_ratio_rows(src, LAT_PAT)
        tgt_ar = count_ratio_rows(tgt, AR_PAT)
        tgt_lat = count_ratio_rows(tgt, LAT_PAT)
        src_not_arabic += int(np.sum(src_ar <= 0.30))
        src_latin_majority += int(np.sum((src_ar <= 0.30) & (src_lat > 0.30)))
        tgt_arabic_majority += int(np.sum(tgt_ar > 0.30))
        tgt_not_latin += int(np.sum(tgt_lat <= 0.30))

        tgt_nbsp += has_flag(tgt, "\u00a0")
        src_nbsp += has_flag(src, "\u00a0")
        src_trim = pc.utf8_trim_whitespace(pc.fill_null(src, ""))
        tgt_trim = pc.utf8_trim_whitespace(pc.fill_null(tgt, ""))
        src_leading_trailing_ws += int(pc.sum(pc.not_equal(src_trim, pc.fill_null(src, ""))).as_py() or 0)
        tgt_leading_trailing_ws += int(pc.sum(pc.not_equal(tgt_trim, pc.fill_null(tgt, ""))).as_py() or 0)

        src_list = src.to_pylist()
        tgt_list = tgt.to_pylist()

        for k in range(len(src_list)):
            a = src_list[k] or ""
            t = tgt_list[k] or ""
            na, nt = norm_text(a), norm_text(t)

            ar_h[idx] = h64(a)
            arn_h[idx] = h64(na)
            tg_h[idx] = h64(t)
            pair_h[idx] = h64(a + "\x1f" + t)
            pairn_h[idx] = h64(na + "\x1f" + nt)

            if len(examples) < 3 and a and t:
                examples.append({
                    "source": " ".join(a.split())[:600],
                    "target": " ".join(t.split())[:600],
                })

            idx += 1
            if idx % step == 0 and len(vocab_src) < VOCAB_MAX:
                if a:
                    vocab_src.append(a)
                if t:
                    vocab_tgt.append(t)

    return {
        "file": os.path.basename(path),
        "rows": n,
        "size_mb": round(os.path.getsize(path) / 1048576, 3),
        "field_names": field_names,
        "source_language": src_name,
        "target_language": tgt_name,
        "source_stats": acc_src.finalize(),
        "target_stats": acc_tgt.finalize(),
        "duplicates": {
            "source_rows_duplicated": int(n - len(np.unique(ar_h))),
            "source_normalized_rows_duplicated": int(n - len(np.unique(arn_h))),
            "target_rows_duplicated": int(n - len(np.unique(tg_h))),
            "pair_rows_duplicated": int(n - len(np.unique(pair_h))),
            "pair_normalized_rows_duplicated": int(n - len(np.unique(pairn_h))),
            "unique_source": int(len(np.unique(ar_h))),
            "unique_source_normalized": int(len(np.unique(arn_h))),
            "unique_target": int(len(np.unique(tg_h))),
            "unique_pair": int(len(np.unique(pair_h))),
        },
        "identical_source_target_normalized": identical_norm,
        "length_ratio_extremes": ratio_extreme,
        "length_ratio_stats": ratio_summary(np.concatenate(ratio_chunks) if ratio_chunks else []),
        "script_checks": {
            "rows_source_not_arabic_majority": src_not_arabic,
            "rows_source_latin_majority": src_latin_majority,
            "rows_target_arabic_majority": tgt_arabic_majority,
            "rows_target_not_latin_majority": tgt_not_latin,
            "rows_source_with_nbsp": src_nbsp,
            "rows_target_with_nbsp": tgt_nbsp,
            "rows_source_leading_trailing_ws": src_leading_trailing_ws,
            "rows_target_leading_trailing_ws": tgt_leading_trailing_ws,
        },
        "vocabulary": {
            src_name: vocab_stats(vocab_src),
            tgt_name: vocab_stats(vocab_tgt),
            "sampling": f"1 ligne sur {step} (échantillon systématique, max {VOCAB_MAX} lignes)",
        },
        "examples": examples,
        "_ar_unique_norm": np.unique(arn_h),
    }


def inspect_anomalies(path, limit=5):
    """Exemples concrets de lignes suspectes (latin dans l'arabe, arabe dans la cible)."""
    pf = pq.ParquetFile(path)
    out = {"latin_in_source": [], "arabic_in_target": [], "very_long": []}
    for b in pf.iter_batches(batch_size=8192, columns=["translation"]):
        sa = b.column(0)
        src = sa.field(0).to_pylist()
        tgt = sa.field(1).to_pylist()
        for a, t in zip(src, tgt):
            a = a or ""
            t = t or ""
            if not a or not t:
                continue
            arn = sum(1 for c in a if "\u0600" <= c <= "\u06ff") / max(1, len(a))
            lan = sum(1 for c in a if ("a" <= c <= "z") or ("A" <= c <= "Z")) / max(1, len(a))
            arn_t = sum(1 for c in t if "\u0600" <= c <= "\u06ff") / max(1, len(t))
            if lan > 0.30 and len(out["latin_in_source"]) < limit:
                out["latin_in_source"].append({"source": " ".join(a.split())[:300], "target": " ".join(t.split())[:300]})
            if arn > 0.30 and arn_t > 0.30 and len(out["arabic_in_target"]) < limit:
                out["arabic_in_target"].append({"source": " ".join(a.split())[:300], "target": " ".join(t.split())[:300]})
            if a.count(" ") > 199 and len(out["very_long"]) < limit:
                out["very_long"].append({"words_source": a.count(" ") + 1, "source": " ".join(a.split())[:300]})
        if all(len(v) >= limit for v in out.values()):
            break
    return out


res = {
    "dataset": "MultiUN",
    "format": "Parquet",
    "path": "DATASETS/TRANSLATION/MultiUN",
    "files": [],
    "directions": [],
    "text_type": "Documents officiels des Nations Unies (administratif / diplomatique / juridique)",
    "splits": {},
    "notes": [],
}
metadata_dump = {}

ar_sets = {}
for f in sorted(glob.glob(os.path.join(BASE, "*.parquet"))):
    fr = process_file(f)
    fr["direction"] = f"ar-{fr['target_language']}"
    fr["anomaly_examples"] = inspect_anomalies(f)
    res["directions"].append(fr["direction"])
    res["files"].append({k: v for k, v in fr.items() if not k.startswith("_")})
    ar_sets[os.path.basename(f)] = fr["_ar_unique_norm"]

    md = pq.ParquetFile(f).metadata.metadata or {}
    metadata_dump[os.path.basename(f)] = {
        k.decode("utf-8", "ignore"): v.decode("utf-8", "ignore")[:4000] for k, v in md.items()
    }

res["rows_total"] = sum(f["rows"] for f in res["files"])
res["pairs_total"] = res["rows_total"]
res["cross_file"] = {}
names = list(ar_sets)
if len(names) == 2:
    a, b = ar_sets[names[0]], ar_sets[names[1]]
    common = int(len(np.intersect1d(a, b)))
    res["cross_file"] = {
        f"{names[0]}__{names[1]}": {
            "unique_source_shared": common,
            "share_of_smaller_file": round(common / min(len(a), len(b)), 4) if min(len(a), len(b)) else None,
        }
    }
res["splits"] = {
    "train": res["rows_total"],
    "validation": 0,
    "test": 0,
    "comment": "Aucun fichier validation/test présent ; splits à créer soi-même.",
}

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2)
with open(META_OUT, "w", encoding="utf-8") as fh:
    json.dump(metadata_dump, fh, ensure_ascii=False, indent=2)

print("\nECRIT", OUT)
print("ECRIT", META_OUT)
