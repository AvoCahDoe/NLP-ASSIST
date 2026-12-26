# -*- coding: utf-8 -*-
"""Inspect archive members without extracting: ZIP central directory and TAR.GZ listing."""
import os, zipfile, tarfile, json, hashlib, sys

DS = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\DATASETS"

def human(n):
    for u in ["B", "Ko", "Mo", "Go", "To"]:
        if n < 1024:
            return f"{n:.2f} {u}" if u != "B" else f"{n} B"
        n /= 1024
    return f"{n:.2f} Po"

# ---- ZIPs
zips = []
for dirpath, dirnames, filenames in os.walk(DS):
    for fn in filenames:
        if fn.lower().endswith(".zip"):
            zips.append(os.path.join(dirpath, fn))

for z in zips:
    print("=" * 100)
    print("ZIP:", os.path.relpath(z, DS), human(os.path.getsize(z)))
    try:
        with zipfile.ZipFile(z) as zf:
            infos = zf.infolist()
            print("members:", len(infos))
            ext = {}
            total_uncomp = 0
            for i in infos:
                e = os.path.splitext(i.filename)[1].lower() or "(none)"
                ext[e] = ext.get(e, 0) + 1
                total_uncomp += i.file_size
            print("extensions:", ext)
            print("uncompressed total:", human(total_uncomp))
            # print first 25 and any pdf/annotation names
            print("first members:")
            for i in infos[:15]:
                print(f"   {i.filename} | {i.file_size} B")
            interesting = [i.filename for i in infos if i.filename.lower().endswith((".json", ".pdf", ".conllu", ".txt", ".tsv", ".csv"))]
            print("interesting count:", len(interesting))
            for name in interesting[:40]:
                print("   *", name)
    except Exception as e:
        print("ERROR:", e)

# ---- TAR.GZ (full listing, counts only)
tars = []
for dirpath, dirnames, filenames in os.walk(DS):
    for fn in filenames:
        if fn.lower().endswith((".tar.gz", ".tgz")):
            tars.append(os.path.join(dirpath, fn))

for t in tars:
    print("=" * 100)
    print("TAR:", os.path.relpath(t, DS), human(os.path.getsize(t)))
    try:
        n = 0
        ext = {}
        total = 0
        first = []
        with tarfile.open(t, "r:gz") as tf:
            for m in tf:
                n += 1
                if len(first) < 15:
                    first.append((m.name, m.size, m.isfile()))
                if m.isfile():
                    e = os.path.splitext(m.name)[1].lower() or "(none)"
                    ext[e] = ext.get(e, 0) + 1
                    total += m.size
        print("members:", n, "extensions:", ext, "uncompressed:", human(total))
        for f in first:
            print("   ", f)
    except Exception as e:
        print("ERROR:", e)
