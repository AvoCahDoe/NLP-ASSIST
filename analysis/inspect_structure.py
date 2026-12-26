import pyarrow.parquet as pq
import os, glob, hashlib

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "DATASETS", "Summarization")

def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

for ds in sorted(os.listdir(BASE)):
    dsp = os.path.join(BASE, ds)
    if not os.path.isdir(dsp):
        continue
    print("=" * 90)
    print("DATASET:", ds)
    for f in sorted(glob.glob(os.path.join(dsp, "*.parquet"))):
        pf = pq.ParquetFile(f)
        print(f"  {os.path.basename(f):42s} rows={pf.metadata.num_rows:>8d}  rowgroups={pf.metadata.num_row_groups:>3d}  sizeMB={os.path.getsize(f)/1048576:7.2f}")
        print("      schema:", [(x.name, str(x.type)) for x in pf.schema_arrow])
        if "(1)" in os.path.basename(f):
            print("      SHA256:", sha256(f))
    # detect identical shard files
    files = sorted(glob.glob(os.path.join(dsp, "*.parquet")))
    hashes = {}
    for f in files:
        hashes.setdefault(sha256(f), []).append(os.path.basename(f))
    dups = {h: v for h, v in hashes.items() if len(v) > 1}
    print("  Identical file groups:", dups if dups else "none")
