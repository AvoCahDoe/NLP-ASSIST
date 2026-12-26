# -*- coding: utf-8 -*-
import json
d = json.load(open(r"ANALYSIS/MASTER/output/ud_stats.json", encoding="utf-8"))
for name, ds in d["datasets"].items():
    print("=" * 70)
    print(name)
    print("license:", ds["license"].get("LICENSE.txt", {}).get("head", "")[:150].replace("\n", " "))
    for sp, s in ds["splits"].items():
        print(f" {sp}: sent={s['sentences']} tok={s['tokens']} forms={s['unique_forms']} lemmas={s['unique_lemmas']} mwt={s['multiword_tokens']} empty={s['empty_nodes']} malformed={s['malformed_lines']}")
        print("   missing:", s["missing"])
        print("   len mean/median/max:", s["sentence_length"]["mean"], s["sentence_length"]["median"], s["sentence_length"]["max"])
        print("   upos top:", list(s["upos"].items())[:8])
        print("   xpos top:", list(s["xpos"].items())[:5])
        print("   dep:", s["dep"])
    print(" cross dup:", ds["cross_split_duplicates"])
    print(" within dup:", ds["within_split_duplicate_sentences"])
print("IDENTITY:")
print(json.dumps(d["pos_parsing_identity"], indent=1))
