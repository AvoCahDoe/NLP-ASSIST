# -*- coding: utf-8 -*-
"""Contrôles ciblés : lignes atypiques Tatoeba, mojibake FLORES, alignements MultiUN."""
import os
import sys
import re

import pyarrow.parquet as pq
import pyarrow.compute as pc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
TAT = os.path.join(ROOT, "DATASETS", "TRANSLATION", "Tatoeba Parallel Sentences")
FLO = os.path.join(ROOT, "DATASETS", "TRANSLATION", "FLORES-200")
MUN = os.path.join(ROOT, "DATASETS", "TRANSLATION", "MultiUN")

AR = re.compile(r"[\u0600-\u06FF]")
LAT = re.compile(r"[A-Za-z]")
MOJI = re.compile(r"Ã|Â|â€|Ø|Ù")


def ar_ratio(s):
    if not s:
        return 0.0
    return len(AR.findall(s)) / len(s)


def lat_ratio(s):
    if not s:
        return 0.0
    return len(LAT.findall(s)) / len(s)


print("### TATOEBA : lignes non_english sans majorité arabe")
for f in sorted(os.listdir(TAT)):
    if not f.endswith(".parquet"):
        continue
    pf = pq.ParquetFile(os.path.join(TAT, f))
    shown = 0
    for bi, b in enumerate(pf.iter_batches(batch_size=2048, columns=["english", "non_english"])):
        en = b.column(0).to_pylist()
        ne = b.column(1).to_pylist()
        for i, (e, a) in enumerate(zip(en, ne)):
            if ar_ratio(a) <= 0.30:
                shown += 1
                print(f"  {f} batch={bi} i={i} ar_ratio={ar_ratio(a):.3f} lat_ratio={lat_ratio(a):.3f}")
                print("    EN:", (e or "")[:180])
                print("    NE:", (a or "")[:180])
                if shown >= 12:
                    break
        if shown >= 12:
            break

print("\n### FLORES : lignes françaises contenant des motifs de mojibake")
for f in ["dev.parquet", "devtest.parquet"]:
    pf = pq.ParquetFile(os.path.join(FLO, f))
    shown = 0
    for bi, b in enumerate(pf.iter_batches(batch_size=256, columns=["arb_Arab", "fra_Latn", "eng_Latn"])):
        fr = b.column(1).to_pylist()
        ar = b.column(0).to_pylist()
        for i, t in enumerate(fr):
            if t and MOJI.search(t):
                shown += 1
                m = MOJI.search(t)
                pos = m.start()
                print(f"  {f} batch={bi} i={i} match={m.group(0)!r} context={t[max(0,pos-60):pos+60]!r}")
                print("    AR:", (ar[i] or "")[:160])
                if shown >= 6:
                    break
        if shown >= 6:
            break

print("\n### MULTIUN : paires suspectes (source latine majoritaire)")
for f in sorted(os.listdir(MUN)):
    if not f.endswith(".parquet"):
        continue
    pf = pq.ParquetFile(os.path.join(MUN, f))
    shown = 0
    for b in pf.iter_batches(batch_size=8192, columns=["translation"]):
        sa = b.column(0)
        src = sa.field(0).to_pylist()
        tgt = sa.field(1).to_pylist()
        for a, t in zip(src, tgt):
            if a and t and lat_ratio(a) > 0.5:
                shown += 1
                print(f"  {f} | SRC: {a[:150]!r}")
                print(f"          TGT: {t[:150]!r}")
                if shown >= 6:
                    break
        if shown >= 6:
            break

print("\n### MULTIUN : distribution des très longues lignes (>500 mots)")
import numpy as np
for f in sorted(os.listdir(MUN)):
    if not f.endswith(".parquet"):
        continue
    pf = pq.ParquetFile(os.path.join(MUN, f))
    tot500 = tot1000 = 0
    for b in pf.iter_batches(batch_size=32768, columns=["translation"]):
        sa = b.column(0)
        src = sa.field(0)
        w = pc.count_substring_regex(pc.fill_null(src, ""), r"\S+").to_numpy(zero_copy_only=False)
        tot500 += int((w > 500).sum())
        tot1000 += int((w > 1000).sum())
    print(f"  {f}: >500 mots = {tot500}, >1000 mots = {tot1000}")

print("\n### MULTIUN : contrôle diacritiques arabes (5 exemples)")
pf = pq.ParquetFile(os.path.join(MUN, "train-00000-of-00009.parquet"))
shown = 0
for b in pf.iter_batches(batch_size=4096, columns=["translation"]):
    for a in b.column(0).field(0).to_pylist():
        if a and re.search(r"[\u064B-\u0652]", a):
            print("  ", a[:140])
            shown += 1
            if shown >= 5:
                break
    if shown >= 5:
        break
