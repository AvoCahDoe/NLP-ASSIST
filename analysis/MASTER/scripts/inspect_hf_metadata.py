# -*- coding: utf-8 -*-
"""Inspect HuggingFace schema metadata: features and ClassLabel names."""
import os, json, glob
import pyarrow.parquet as pq

DS = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\DATASETS"
for p in sorted(glob.glob(os.path.join(DS, "**", "*.parquet"), recursive=True)):
    rel = os.path.relpath(p, DS)
    if not (rel.startswith("NER") or rel.startswith("Speech") or rel.startswith("CLASSIFICATION")):
        continue
    print("=" * 90)
    print(rel)
    md = pq.ParquetFile(p).schema_arrow.metadata or {}
    raw = md.get(b"huggingface")
    if not raw:
        print(" no huggingface metadata")
        continue
    try:
        info = json.loads(raw.decode("utf-8"))
    except Exception as e:
        print(" parse error", e)
        continue
    feats = info.get("info", {}).get("features", {})
    for name, spec in feats.items():
        if isinstance(spec, dict) and spec.get("_type") == "ClassLabel":
            print(f"  ClassLabel {name}: {spec.get('names')}")
        elif isinstance(spec, dict):
            print(f"  {name}: {spec.get('_type')}" + (f" -> {spec.get('feature')}" if spec.get('feature') else ""))
        else:
            print(f"  {name}: {spec}")
