# -*- coding: utf-8 -*-
import json, sys
p = sys.argv[1]
d = json.load(open(p, encoding="utf-8"))
print("DATASET", d.get("dataset"), "rows_total", d.get("rows_total"), "files", d.get("files"))
print("num_languages", d.get("num_languages"), "target", d.get("target_columns"))
print("all_columns", d.get("all_columns"))
print("cross_split", d.get("cross_split"))
for s, v in d.get("splits", {}).items():
    print("\nSPLIT", s, "rows", v.get("rows"))
    for lang, st in v.get("language_stats", {}).items():
        print(" ", lang, "null", st.get("null"), "empty", st.get("empty"))
        print("    len", {k: st.get("lengths", {}).get(k) for k in ["mean", "median", "p05", "p95", "min", "max"]})
        print("    buckets", st.get("lengths", {}).get("buckets"))
        print("    flags", st.get("flags"))
        print("    ar_ratio", st.get("mean_arabic_char_ratio"), "lat_ratio", st.get("mean_latin_char_ratio"),
              "ar_rows", st.get("rows_arabic_majority"), "lat_rows", st.get("rows_latin_majority"))
    print(" dups", v.get("duplicates_within_file"), "unique", v.get("unique_within_file"))
    print(" identical", v.get("identical_normalized"), "ratio_ext", v.get("length_ratio_extremes"))
print("\nVOCAB", d.get("vocabulary"))
