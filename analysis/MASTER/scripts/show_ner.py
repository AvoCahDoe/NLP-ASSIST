# -*- coding: utf-8 -*-
import json
d = json.load(open(r"ANALYSIS/MASTER/output/ner_stats_v2.json", encoding="utf-8"))
print("TOTAL TOKENS ALL:", d["TOTAL_TOKENS_ALL_NER"])
print("TOTAL OPENNER:", d["TOTAL_OPENNER_TOKENS"])
print("\nOPENNER:")
for f, v in d["OpenNER 1.0"].items():
    print(f"{f}: sent={v['sentences']} tok={v['tokens']} labels={v['labels_present']} ents={v['entities']} script={v['script']['dominant']}")
    print("  types:", v["entity_types"])
print("\nOPENNER DUP:", json.dumps(d["OpenNER_duplicates"], indent=1))
print("\nFR source totals:", {k: sum(v["sources"].get(k, 0) for v in d["FrenchNER 4 Entities"].values()) for k in ["multinerd", "wikiner", "multiconer"]})
print("FR segments total:", sum(v["segments"] for v in d["FrenchNER 4 Entities"].values()))
print("FR tokens total:", sum(v["tokens"] for v in d["FrenchNER 4 Entities"].values()))
print("Admin segments/tokens/ents:", sum(v["segments"] for v in d["AdminSet-NER"].values()), sum(v["tokens"] for v in d["AdminSet-NER"].values()), sum(v["entities"] for v in d["AdminSet-NER"].values()))
