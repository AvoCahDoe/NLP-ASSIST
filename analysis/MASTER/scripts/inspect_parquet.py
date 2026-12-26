# -*- coding: utf-8 -*-
"""Inspect every parquet: schema, row count, first rows (truncated)."""
import os, json, glob
import pyarrow.parquet as pq

ROOT = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\DATASETS"

def brief(v, maxlen=160):
    if isinstance(v, bytes):
        return f"<bytes {len(v)}>"
    s = str(v)
    if len(s) > maxlen:
        s = s[:maxlen] + "…"
    return s

out = {}
for p in glob.glob(os.path.join(ROOT, "**", "*.parquet"), recursive=True):
    rel = os.path.relpath(p, ROOT)
    try:
        pf = pq.ParquetFile(p)
        md = pf.metadata
        info = {
            "rows": md.num_rows,
            "row_groups": md.num_row_groups,
            "columns": pf.schema_arrow.names,
            "schema": str(pf.schema_arrow),
        }
        # first row
        try:
            t = pf.read_row_group(0).slice(0, 2)
            row = {k: brief(t.column(k)[0].as_py()) for k in t.schema.names}
            info["sample"] = row
        except Exception as e:
            info["sample_error"] = str(e)
        out[rel] = info
    except Exception as e:
        out[rel] = {"error": str(e)}

print(json.dumps(out, ensure_ascii=False, indent=2))
