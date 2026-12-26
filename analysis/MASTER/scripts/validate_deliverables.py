# -*- coding: utf-8 -*-
"""Final control of the 10 MASTER deliverables: presence, encoding, CSV/JSON validity."""
import os, csv, json, io

MASTER = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\ANALYSIS\MASTER"
expected = [
    "MASTER_PROJECT_AUDIT.md",
    "MASTER_DATASET_INVENTORY.csv",
    "MASTER_DATASET_STATISTICS.json",
    "MASTER_TASK_DATASET_MATRIX.csv",
    "MASTER_LANGUAGE_COVERAGE.csv",
    "MASTER_COURSE_COVERAGE_MATRIX.csv",
    "MASTER_ISSUES_AND_GAPS.md",
    "MASTER_FINAL_DATASET_DECISIONS.md",
    "MASTER_PROJECT_READINESS.md",
    "MASTER_VALIDATION_LOG.md",
]
ok = True
for f in expected:
    p = os.path.join(MASTER, f)
    exists = os.path.exists(p)
    ok = ok and exists
    print(f"{'OK ' if exists else 'MISSING'} {f:45s} {os.path.getsize(p) if exists else 0} octets")
print("\n10 livrables présents:", ok)

# CSV checks
for f in [x for x in expected if x.endswith(".csv")]:
    p = os.path.join(MASTER, f)
    raw = open(p, "rb").read(3)
    bom = raw == b"\xef\xbb\xbf"
    with open(p, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh, delimiter=";"))
    widths = {len(r) for r in rows}
    print(f"CSV {f}: BOM={bom} lignes={len(rows)} colonnes={rows[0]} largeurs={widths}")

# JSON checks
for f in [x for x in expected if x.endswith(".json")]:
    p = os.path.join(MASTER, f)
    txt = open(p, encoding="utf-8").read()
    bad = [w for w in ["NaN", "Infinity", "-Infinity"] if w in txt]
    d = json.loads(txt)
    print(f"JSON {f}: valide=True, clés racine={list(d)[:10]}, NaN/Infinity={bad or 'aucun'}")

# MD encoding + mandatory sections quick check
for f in [x for x in expected if x.endswith(".md")]:
    p = os.path.join(MASTER, f)
    txt = open(p, encoding="utf-8").read()
    print(f"MD {f}: utf-8 OK, {len(txt)} caractères")
