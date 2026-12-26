# -*- coding: utf-8 -*-
"""Validate the 11 MODEL_SELECTION deliverables: presence, encoding, CSV structure."""
import os, csv

D = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\ANALYSIS\MODEL_SELECTION"
expected = [
    "MODEL_SELECTION_MASTER_REPORT.md",
    "MODEL_SELECTION_MATRIX.csv",
    "FINAL_MODEL_DECISION_MATRIX.csv",
    "ACADEMIC_MODELS_MATRIX.csv",
    "PRODUCTION_MODELS_MATRIX.csv",
    "MODEL_RESOURCE_REQUIREMENTS.md",
    "MODEL_LICENSES_AND_PROVENANCE.md",
    "MODEL_BENCHMARK_COMPARISON.md",
    "MODEL_ARCHITECTURE_DESIGN.md",
    "MODEL_SELECTION_DECISIONS.md",
    "MODEL_SELECTION_VALIDATION_LOG.md",
]
ok = True
for f in expected:
    p = os.path.join(D, f)
    e = os.path.exists(p)
    ok = ok and e
    print(f"{'OK ' if e else 'MISSING'} {f:45s} {os.path.getsize(p) if e else 0}")
print("\n11 livrables presents:", ok)

for f in [x for x in expected if x.endswith(".csv")]:
    p = os.path.join(D, f)
    bom = open(p, "rb").read(3) == b"\xef\xbb\xbf"
    with open(p, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh, delimiter=";"))
    widths = {len(r) for r in rows}
    print(f"CSV {f}: BOM={bom} lignes={len(rows)} colonnes={len(rows[0])} largeurs={widths}")

for f in [x for x in expected if x.endswith(".md")]:
    p = os.path.join(D, f)
    txt = open(p, encoding="utf-8").read()
    print(f"MD {f}: utf-8 OK, {len(txt)} caracteres")
