# -*- coding: utf-8 -*-
"""List every file in DATASETS with size and SHA256 for archives/small files."""
import os, hashlib, json

ROOT = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT"
DS = os.path.join(ROOT, "DATASETS")

def human(n):
    for u in ["B", "Ko", "Mo", "Go", "To"]:
        if n < 1024:
            return f"{n:.2f} {u}" if u != "B" else f"{n} B"
        n /= 1024
    return f"{n:.2f} Po"

rows = []
for dirpath, dirnames, filenames in os.walk(DS):
    for fn in sorted(filenames):
        p = os.path.join(dirpath, fn)
        try:
            sz = os.path.getsize(p)
        except OSError:
            continue
        rel = os.path.relpath(p, DS)
        rows.append((rel, sz))

for rel, sz in rows:
    print(f"{human(sz):>12} | {sz:>12} | {rel}")

print(f"\nTOTAL files={len(rows)} bytes={sum(r[1] for r in rows)}")
