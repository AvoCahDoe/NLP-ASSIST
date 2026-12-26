# -*- coding: utf-8 -*-
"""Rewrite the academic mapping CSV as UTF-8 with BOM, delimiter ';' (project convention)."""
import csv, io, os

P = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\ANALYSIS\ARCHITECTURE\ACADEMIC_EXPERIMENTS_MAPPING.csv"

with open(P, encoding="utf-8-sig", newline="") as fh:
    rows = list(csv.reader(fh, delimiter=";"))

buf = io.StringIO()
writer = csv.writer(buf, delimiter=";", lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL)
writer.writerows(rows)

with open(P, "wb") as fh:
    fh.write(b"\xef\xbb\xbf")
    fh.write(buf.getvalue().encode("utf-8"))

raw = open(P, "rb").read()
print("BOM:", raw[:3] == b"\xef\xbb\xbf", "| bytes:", len(raw), "| data rows:", len(rows) - 1)
