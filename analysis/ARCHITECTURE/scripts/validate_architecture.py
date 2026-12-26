# -*- coding: utf-8 -*-
"""Validate PHASE 06 deliverables: presence, encoding, CSV shape, Mermaid blocks."""
import csv, glob, os, re

D = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\ANALYSIS\ARCHITECTURE"
REQUIRED = [
    "SYSTEM_ARCHITECTURE.md",
    "MODULE_ARCHITECTURE.md",
    "TECHNOLOGY_STACK_DECISIONS.md",
    "MODEL_INTEGRATION_DESIGN.md",
    "DATA_FLOW_DESIGN.md",
    "API_DESIGN.md",
    "DATABASE_AND_STORAGE_DESIGN.md",
    "UI_UX_STRUCTURE.md",
    "RESOURCE_AND_DEPLOYMENT_ARCHITECTURE.md",
    "ACADEMIC_EXPERIMENTS_MAPPING.md",
    "IMPLEMENTATION_ROADMAP.md",
    "ARCHITECTURE_VALIDATION_REPORT.md",
]
ok = True
print("== 1. Deliverables ==")
for f in REQUIRED:
    p = os.path.join(D, f)
    e = os.path.exists(p)
    ok &= e
    print(f"{'OK ' if e else 'MISSING'} {f:45s} {os.path.getsize(p) if e else 0:>7} B")
print(f"12/12 present: {ok}\n")

print("== 2. Encoding (UTF-8) + size ==")
for f in REQUIRED:
    p = os.path.join(D, f)
    raw = open(p, "rb").read()
    try:
        txt = raw.decode("utf-8")
        status = "utf-8 OK"
    except UnicodeDecodeError as ex:
        status = f"DECODE FAIL {ex}"
        ok = False
    print(f"{f:45s} {len(txt):>6} chars  bom={raw[:3] == b'\xef\xbb\xbf'}  {status}")

print("\n== 3. Academic mapping CSV ==")
p = os.path.join(D, "ACADEMIC_EXPERIMENTS_MAPPING.csv")
raw = open(p, "rb").read()
print(f"BOM = {raw[:3] == b'\xef\xbb\xbf'}")
with open(p, encoding="utf-8-sig", newline="") as fh:
    rows = list(csv.reader(fh, delimiter=";"))
widths = {len(r) for r in rows}
print(f"lines={len(rows)} (data={len(rows)-1}) columns={len(rows[0])} widths={widths}")
print(f"header: {' | '.join(rows[0])}")
missing = [r[1] for r in rows[1:] if len(r) < 8 or not all(c.strip() for c in r)]
print(f"rows with empty/incomplete cells: {missing if missing else 'none'}")
statuts = {}
for r in rows[1:]:
    statuts[r[7]] = statuts.get(r[7], 0) + 1
print(f"statuts: {statuts}  total={sum(statuts.values())}")

print("\n== 4. Mermaid blocks ==")
total = 0
for f in REQUIRED:
    txt = open(os.path.join(D, f), encoding="utf-8").read()
    blocks = re.findall(r"```mermaid\n(.*?)```", txt, flags=re.S)
    for i, b in enumerate(blocks, 1):
        first = next((l.strip() for l in b.splitlines() if l.strip()), "")
        kw = first.split()[0] if first else "?"
        n_open = b.count("[")
        n_close = b.count("]")
        bal = "quotes-ok" if b.count('"') % 2 == 0 else "QUOTE-ODD"
        print(f"{f:45s} #{i} kw={kw:16s} []={n_open}/{n_close} {bal}")
        total += 1
print(f"total blocks: {total}")

print("\n== 5. Placeholders / forbidden content ==")
bad = []
for f in REQUIRED:
    txt = open(os.path.join(D, f), encoding="utf-8").read()
    for pat in ["TODO", "FIXME", "XXX", "lorem ipsum"]:
        if pat.lower() in txt.lower():
            bad.append((f, pat))
print(f"placeholders: {bad if bad else 'none'}")

print("\n== 6. Cross-check key numbers ==")
txt_all = "\n".join(open(os.path.join(D, f), encoding="utf-8").read() for f in REQUIRED)
for token in ["86", "15,81", "106,69", "12 000", "27,620", "Whisper-small", "Stanza", "bge-m3",
              "LICENSE_MODE", "DOCLayNet", "8 192"]:
    print(f"  '{token}' occurrences: {txt_all.count(token)}")

print("\n== 7. Files in folder ==")
for p in sorted(glob.glob(os.path.join(D, "*"))):
    print("  ", os.path.basename(p), os.path.getsize(p))

print(f"\nRESULT: {'PASS' if ok else 'FAIL'}")
