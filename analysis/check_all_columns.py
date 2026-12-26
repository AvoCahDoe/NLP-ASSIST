# -*- coding: utf-8 -*-
import os, glob, json
import pyarrow.parquet as pq
import pyarrow.compute as pc

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "DATASETS", "Summarization")
out = {}
for ds in sorted(os.listdir(BASE)):
    dsp = os.path.join(BASE, ds)
    if not os.path.isdir(dsp):
        continue
    out[ds] = {}
    for f in sorted(glob.glob(os.path.join(dsp, "*.parquet"))):
        pf = pq.ParquetFile(f)
        cols = [x.name for x in pf.schema_arrow]
        nulls = {c: 0 for c in cols}
        empties = {c: 0 for c in cols}
        n = 0
        for b in pf.iter_batches(batch_size=8192, columns=cols):
            n += b.num_rows
            for c in cols:
                arr = b.column(c)
                nulls[c] += pc.sum(pc.is_null(arr)).as_py() or 0
                if str(arr.type) == "string":
                    empties[c] += pc.sum(pc.equal(pc.fill_null(pc.utf8_trim_whitespace(arr), ""), "")).as_py() or 0
        out[ds][os.path.basename(f)] = {"rows": n, "nulls": nulls, "empty": empties}
    print("=" * 80)
    print(ds)
    for f, v in out[ds].items():
        nz = {k: x for k, x in v["nulls"].items() if x}
        ne = {k: x for k, x in v["empty"].items() if x}
        print(f"  {f}: rows={v['rows']} nulls={nz or 'none'} empty={ne or 'none'}")

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "all_columns_missing.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=2)
