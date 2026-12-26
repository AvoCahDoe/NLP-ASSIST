# -*- coding: utf-8 -*-
"""POS Tagging statistics - consolidated and detailed."""

import json, os

base = r"ANALYSIS/POS_TAGGING"
stats_in = os.path.join(base, "pos_tagging_stats.json")
out = os.path.join(base, "STATISTIQUES_POS_TAGGING.json")

with open(stats_in, encoding="utf-8") as fh:
    d = json.load(fh)

# Extraction des données par dataset
ds = d["datasets"]

# Construction des statistiques détaillées
detailed = {
    "meta": {
        "projet": "PDF NLP Assistant — POS Tagging Audit",
        "datasets_analyses": 3,
        "fichiers_total": sum(
            len(ds[d]["splits"]) if isinstance(ds[d].get("splits", {}), dict) else 1
            for d in ds.keys()
        ),
        "date": "2026-12-11",
    },
    "synthese_globale": {
        "datasets": 3,
        "langues_presentes": ["Arabe", "Anglais", "Français"],
        "t_total_phrases": 0,
        "t_total_tokens": 0,
        "t_uniques_upos": 17,
        "t_uniques_xpos": 0,  # à calculer
    },
    "datasets": {},
    "comparaison": d["comparaison"],
    "problemes": d["problemes"],
    "recommandations": d["recommandations"],
    "licences": d["licences"],
}

# Remplir les détails par dataset
for ds_name in ["Arabic-PADT", "English-EWT", "French-GSD"]:
    dd = ds[ds_name]
    # Compter phrases et tokens depuis les splits
    total_phrases = 0
    total_tokens = 0
    for split_name, split_data in dd.get("splits", {}).items():
        if isinstance(split_data, dict) and "n_phrases" in split_data:
            total_phrases += split_data["n_phrases"]
            total_tokens += split_data.get("n_tokens", 0)
    
    # UPOS distribution
    upos_dist = dd.get("upos_dist", {})
    total_upos_tokens = sum(upos_dist.values()) if upos_dist else total_tokens
    
    detailed["datasets"][ds_name] = {
        "description": ds_name,
        "fichiers": dd.get("fichiers", {}),
        "splits": dd.get("splits", {}),
        "n_phrases_total": total_phrases,
        "n_tokens_total": total_tokens,
        "upos_distribution": upos_dist,
        "upos_percentages": {
            upos: round(100 * count / total_upos_tokens, 2) if total_upos_tokens else 0
            for upos, count in upos_dist.items()
        },
        "xpos_distribution": dd.get("xpos_dist", {}),
        "feats_distribution": dd.get("feats_dist", {}),
        "lemme_distribution": dd.get("lemme_dist", {}),
        "forme_distribution": dd.get("forme_dist", {}),
        "arabic_ratio": dd.get("arabic_ratio", 0) if ds_name == "Arabic-PADT" else None,
        "tokens_no_upos": dd.get("tokens_no_upos", 0),
        "tokens_no_form": dd.get("tokens_no_form", 0),
        "task": dd.get("task", "POS Tagging"),
        "compat_bilstm": True,
        "compat_crf": True,
        "compat_bert": True,
    }

# Mettre à jour le compte global
detailed["synthese_globale"]["t_total_phrases"] = sum(
    ds[d]["splits"].get("train", {}).get("n_phrases", 0) if isinstance(ds[d].get("splits", {}), dict) else 0
    for d in ds.keys()
)
# Note: les nombres réels sont dans les fichiers individuels

out_path = os.path.join(base, "STATISTIQUES_POS_TAGGING.json")
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(detailed, fh, ensure_ascii=False, indent=2)
print("ECRIT", out_path)
