# -*- coding: utf-8 -*-
import os, glob, json
import pyarrow.parquet as pq

BASE = r"DATASETS/TRANSLATION"
out = {}
for ds in sorted(os.listdir(BASE)):
    dsp = os.path.join(BASE, ds)
    if not os.path.isdir(dsp):
        continue
    print("=" * 100)
    print("DATASET:", ds)
    out[ds] = {}
    for f in sorted(glob.glob(os.path.join(dsp, "*.parquet"))):
        pf = pq.ParquetFile(f)
        cols = [x.name for x in pf.schema_arrow]
        print(f"  {os.path.basename(f)} | rows={pf.metadata.num_rows} | rowgroups={pf.metadata.num_row_groups} | size={os.path.getsize(f)/1048576:.2f}MB")
        print("    schema:", [(x.name, str(x.type)) for x in pf.schema_arrow])
        # sample first 2 rows
        b = next(pf.iter_batches(batch_size=2))
        print("    sample:")
        for r in b.to_pylist():
            print("      ", {k: (str(v)[:160] + ("..." if v and len(str(v)) > 160 else "")) for k, v in r.items()})
        out[ds][os.path.basename(f)] = {
            "rows": pf.metadata.num_rows,
            "rowgroups": pf.metadata.num_row_groups,
            "size_mb": round(os.path.getsize(f)/1048576, 3),
            "columns": cols,
            "schema": [(x.name, str(x.type)) for x in pf.schema_arrow],
        }
with open(os.path.join("analysis_translation_structure.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=2)
