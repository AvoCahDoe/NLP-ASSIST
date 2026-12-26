# -*- coding: utf-8 -*-
import pyarrow.parquet as pq
import pyarrow.compute as pc
import os, glob, json

BASE = r"DATASETS/TRANSLATION"

# FLORES columns
for f in ["dev.parquet", "devtest.parquet"]:
    p = os.path.join(BASE, "FLORES-200", f)
    pf = pq.ParquetFile(p)
    cols = [x.name for x in pf.schema_arrow]
    print("FLORES", f, "rows", pf.metadata.num_rows)
    for c in ["arb_Arab", "fra_Latn", "eng_Latn", "arb_Latn"]:
        print("  ", c, "present:", c in cols)
    arab_cols = [c for c in cols if c.endswith("_Arab")]
    print("  Arabic-script columns:", len(arab_cols), arab_cols[:20])
    b = next(pf.iter_batches(batch_size=1, columns=["arb_Arab", "fra_Latn", "eng_Latn"]))
    print("  first row:", {c: b.column(c).to_pylist()[0][:120] for c in ["arb_Arab", "fra_Latn", "eng_Latn"]})

# MultiUN struct fields
for f in sorted(glob.glob(os.path.join(BASE, "MultiUN", "*.parquet"))):
    pf = pq.ParquetFile(f)
    sch = pf.schema_arrow
    print("MultiUN", os.path.basename(f), "rows", pf.metadata.num_rows)
    print("  field:", sch.field("translation").type)
    b = next(pf.iter_batches(batch_size=1))
    print("  py sample type:", type(b.column(0)), b.column(0).type)
    print("  struct fields:", b.column(0).field(0).to_pylist()[:1], b.column(0).field(1).to_pylist()[:1])

# Tatoeba language check sample
for f in sorted(glob.glob(os.path.join(BASE, "Tatoeba Parallel Sentences", "*.parquet"))):
    pf = pq.ParquetFile(f)
    print("Tatoeba", os.path.basename(f), "rows", pf.metadata.num_rows)
    b = next(pf.iter_batches(batch_size=3))
    print("  ", b.to_pylist())
