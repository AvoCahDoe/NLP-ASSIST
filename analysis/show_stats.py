# -*- coding: utf-8 -*-
import json, os
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "analysis.json")
with open(p, encoding="utf-8") as f:
    r = json.load(f)

for ds, e in r.items():
    print("=" * 90)
    print(ds, "| rows:", e["num_examples"], "| cols:", e["columns"])
    print("splits:", {k: v["rows"] for k, v in e["splits"].items()})
    for sp, v in e["splits"].items():
        print(f"  [{sp}] rows={v['rows']} nulls={v['nulls']} empty={v['empty_strings']}")
        print(f"      doc_words mean/med/p95/max = {v['doc_words']['mean']}/{v['doc_words']['median']}/{v['doc_words']['p95']}/{v['doc_words']['max']}")
        print(f"      sum_words mean/med/p95/max = {v['sum_words']['mean']}/{v['sum_words']['median']}/{v['sum_words']['p95']}/{v['sum_words']['max']}")
        print(f"      dup_docs={v['exact_duplicate_docs']} dup_sum={v['exact_duplicate_summaries']} dup_pairs={v['exact_duplicate_pairs']} norm_dup_docs={v['normalized_duplicate_docs']}")
        print(f"      sum>=doc={v['summary_ge_doc']} doc<10w={v['doc_under_10_words']} sum<3w={v['summary_under_3_words']} ratio={v['summary_to_doc_ratio_mean']}")
        print(f"      flags={v['quality_flags']}")
    print("totals:", e["totals"])
    print("cross_split:", e["cross_split"])
    print("id_stats:", e.get("id_stats"))
    print("topics:", e.get("topics"))
    print("language:", e["language"])
    print("coverage:", e["lexical_coverage_summary_by_doc"], "n=", e["lexical_coverage_sample"])
    print("length_global:", e["length_global"])
    for i, ex in enumerate(e["examples"]):
        print(f"  -- EX{i+1} ({ex['doc_words']}w -> {ex['summary_words']}w) --")
        print("  DOC:", ex["document"][:300].replace("\n", " "))
        print("  SUM:", ex["summary"][:300].replace("\n", " "))
