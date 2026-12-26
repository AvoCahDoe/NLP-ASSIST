# -*- coding: utf-8 -*-
"""Measured FLEURS audit (local parquet files)."""
import os, json, collections, statistics
import pyarrow.parquet as pq

DS = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\DATASETS\Speech\FLEURS"
out = {}
for fn in sorted(os.listdir(DS)):
    if not fn.endswith(".parquet"): continue
    p = os.path.join(DS, fn)
    t = pq.read_table(p, columns=["num_samples", "language", "lang_id", "gender", "transcription", "raw_transcription"])
    ns = t.column("num_samples").to_pylist()
    lang = t.column("language").to_pylist()
    lid = t.column("lang_id").to_pylist()
    gen = t.column("gender").to_pylist()
    tr = t.column("transcription").to_pylist()
    raw = t.column("raw_transcription").to_pylist()
    # lang_id is ClassLabel index -> names via metadata
    md = pq.ParquetFile(p).schema_arrow.metadata or {}
    names = []
    try:
        info = json.loads(md[b"huggingface"].decode("utf-8"))
        spec = info["info"]["features"]["lang_id"]
        names = spec.get("names", [])
    except Exception:
        pass
    lid_names = [names[i] if 0 <= i < len(names) else str(i) for i in lid]
    out[fn] = {
        "rows": len(ns),
        "languages": dict(collections.Counter(lang).most_common()),
        "lang_ids": dict(collections.Counter(lid_names).most_common()),
        "gender": dict(collections.Counter(gen).most_common()),
        "total_samples": sum(ns),
        "duration_hours_at_16k": round(sum(ns) / 16000 / 3600, 4),
        "duration_seconds": round(sum(ns) / 16000, 2),
        "mean_seconds": round(statistics.mean(ns) / 16000, 3),
        "empty_transcription": sum(1 for x in tr if not x),
        "duplicate_transcriptions": len(tr) - len(set(tr)),
        "duplicate_raw_transcriptions": len(raw) - len(set(raw)),
    }
with open(r"ANALYSIS/MASTER/output/fleurs_stats.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
for k, v in out.items():
    print(k, v["rows"], v["languages"], v["lang_ids"], round(v["duration_hours_at_16k"], 3), "h", "dup", v["duplicate_transcriptions"])
