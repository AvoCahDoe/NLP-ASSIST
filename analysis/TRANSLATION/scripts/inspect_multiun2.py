# -*- coding: utf-8 -*-
"""Contrôles MultiUN : doublons fréquents, lignes identiques, artefacts, ordre des fichiers."""
import os
import sys

import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc

sys.path.insert(0, os.path.dirname(__file__))
from common import h64, norm_text

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
MUN = os.path.join(ROOT, "DATASETS", "TRANSLATION", "MultiUN")
F1 = os.path.join(MUN, "train-00000-of-00009.parquet")
F2 = os.path.join(MUN, "train-00000-of-00010.parquet")

print("### Lignes identiques source==cible (échantillon)")
for path in (F1, F2):
    pf = pq.ParquetFile(path)
    shown = 0
    for b in pf.iter_batches(batch_size=8192, columns=["translation"]):
        sa = b.column(0)
        for a, t in zip(sa.field(0).to_pylist(), sa.field(1).to_pylist()):
            if a and t and norm_text(a) == norm_text(t):
                print("  ", (a[:160], t[:160]))
                shown += 1
                if shown >= 4:
                    break
        if shown >= 4:
            break

print("\n### Paires les plus dupliquées (ar-en)")
pf = pq.ParquetFile(F1)
counts = {}
for b in pf.iter_batches(batch_size=65536, columns=["translation"]):
    sa = b.column(0)
    for a, t in zip(sa.field(0).to_pylist(), sa.field(1).to_pylist()):
        k = norm_text(a) + "\x1f" + norm_text(t)
        counts[k] = counts.get(k, 0) + 1
top = sorted(counts.items(), key=lambda kv: -kv[1])[:6]
for k, c in top:
    a, t = k.split("\x1f")
    print(f"  x{c}: {a[:110]!r} -> {t[:110]!r}")

print("\n### Artefacts : source littéralement 'Arabic' / vide / ponctuation seule")
for path in (F1, F2):
    pf = pq.ParquetFile(path)
    n_arabic = 0
    n_punct = 0
    for b in pf.iter_batches(batch_size=65536, columns=["translation"]):
        src = pc.fill_null(b.column(0).field(0), "")
        n_arabic += int(pc.sum(pc.equal(src, "Arabic")).as_py() or 0)
        n_punct += int(pc.sum(pc.match_substring_regex(src, r"^[\s\W_]+$")).as_py() or 0)
    print(f"  {os.path.basename(path)}: 'Arabic'={n_arabic}, ponctuation/espaces seuls={n_punct}")

print("\n### Alignement positionnel des deux fichiers (200 000 premières lignes)")
n = 200_000
def head_ar(path, n):
    out = []
    pf = pq.ParquetFile(path)
    for b in pf.iter_batches(batch_size=65536, columns=["translation"]):
        out.extend(b.column(0).field(0).to_pylist())
        if len(out) >= n:
            break
    return out[:n]

a1 = head_ar(F1, n)
a2 = head_ar(F2, n)
same = sum(1 for x, y in zip(a1, a2) if norm_text(x) == norm_text(y))
print(f"  identiques positionnellement: {same}/{n} ({same / n:.2%})")
print("  exemple 1er écart:")
for i, (x, y) in enumerate(zip(a1, a2)):
    if norm_text(x) != norm_text(y):
        print("   idx", i)
        print("   F1:", (x or "")[:160])
        print("   F2:", (y or "")[:160])
        break
