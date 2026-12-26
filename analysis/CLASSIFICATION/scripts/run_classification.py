# -*- coding: utf-8 -*-
"""Analyse complète, en lecture seule, des datasets de classification
présents dans DATASETS/CLASSIFICATION.

Aucun entraînement, aucune écriture dans DATASETS/, aucun téléchargement.
Sortie : ANALYSIS/CLASSIFICATION/output/classification_stats.json
"""

import os
import json
import re
import ast
import collections
import hashlib
import statistics

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)                    # ANALYSIS/CLASSIFICATION
ROOT = os.path.dirname(os.path.dirname(ANALYSIS))   # project root
BASE = os.path.join(ROOT, "DATASETS", "CLASSIFICATION")
OUT = os.path.join(ANALYSIS, "output")
os.makedirs(OUT, exist_ok=True)

AR = re.compile(r"[\u0600-\u06FF]")
LAT = re.compile(r"[A-Za-z]")
DIGIT = re.compile(r"[0-9]")
REPL = re.compile("\ufffd")
CTRL = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
HTML = re.compile(r"<[a-zA-Z/][^>]{0,80}>")
URL = re.compile(r"https?://|www\.")
REPEAT5 = re.compile(r"(.)\1{4,}")

EN_W = set("the and of to in is that for with was on as by at from this be are".split())


def h64(s):
    return hashlib.blake2b((s or "").encode("utf-8", "ignore"), digest_size=8).hexdigest()


def words(s):
    return len((s or "").split())


def length_stats(lengths):
    a = np.array(lengths, dtype=np.int64)
    if a.size == 0:
        return None
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 2),
        "min": int(a.min()),
        "p50": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": int(a.max()),
        "empty": int((a == 0).sum()),
        "lt_5": int((a < 5).sum()),
        "lt_20": int((a < 20).sum()),
        "gt_512": int((a > 512).sum()),
        "gt_1024": int((a > 1024).sum()),
    }


def script_stats(texts):
    s = " ".join(t or "" for t in texts)
    n = max(1, len(s))
    return {
        "chars": len(s),
        "arabic_char_ratio": round(len(AR.findall(s)) / n, 4),
        "latin_char_ratio": round(len(LAT.findall(s)) / n, 4),
        "digit_char_ratio": round(len(DIGIT.findall(s)) / n, 4),
        "replacement_char": s.count("\ufffd"),
        "control_char": len(CTRL.findall(s)),
        "html_tags": len(HTML.findall(s)),
        "urls": len(URL.findall(s)),
        "rows_repeated_char_5": sum(1 for t in texts if t and REPEAT5.search(t)),
    }


def parquet_meta(path):
    pf = pq.ParquetFile(path)
    md = pf.metadata.metadata or {}
    out = {}
    for k, v in md.items():
        kk = k.decode("utf-8", "ignore") if isinstance(k, bytes) else str(k)
        vv = v.decode("utf-8", "ignore") if isinstance(v, bytes) else str(v)
        out[kk] = vv
    return pf, out


# =====================================================================
# 1. ARABIC NEWS CLASSIFICATION
# =====================================================================
an_path = os.path.join(BASE, "Arabic News Classification", "0000.parquet")
an_pf, an_meta = parquet_meta(an_path)
an = pq.read_table(an_path)
an_title = an.column("title").to_pylist()
an_content = an.column("content").to_pylist()
an_cat = an.column("category").to_pylist()
an_rows = len(an_cat)

cat_counts = collections.Counter(an_cat)
cat_lengths = {}
for c in sorted(cat_counts):
    L = [words(x) for x, y in zip(an_content, an_cat) if y == c]
    cat_lengths[c] = {"n": len(L), "mean_content_words": round(sum(L) / len(L), 2), "max": max(L)}

content_exact = collections.Counter(h64(x) for x in an_content)
content_norm = collections.Counter(" ".join((x or "").lower().split()) for x in an_content)
pair_exact = collections.Counter((h64(t), h64(c)) for t, c in zip(an_title, an_content))
title_dup = collections.Counter(h64(t) for t in an_title)

# duplicates partagés entre catégories
by_content = collections.defaultdict(set)
by_title = collections.defaultdict(set)
for t, c, k in zip(an_title, an_content, an_cat):
    by_content[h64(c)].add(k)
    by_title[h64(t)].add(k)

an_stats = {
    "dataset": "Arabic News Classification",
    "file": os.path.basename(an_path),
    "size_mb": round(os.path.getsize(an_path) / 1048576, 3),
    "rows": an_rows,
    "columns": an.column_names,
    "task": "classification mono-étiquette multiclasses (4 classes)",
    "nulls": {c: an.column(c).null_count for c in an.column_names},
    "empty_title": sum(1 for x in an_title if not (x or "").strip()),
    "empty_content": sum(1 for x in an_content if not (x or "").strip()),
    "classes": {k: {"count": v, "pct": round(100 * v / an_rows, 2)} for k, v in cat_counts.most_common()},
    "n_classes": len(cat_counts),
    "length_title_words": length_stats([words(x) for x in an_title]),
    "length_content_words": length_stats([words(x) for x in an_content]),
    "length_title_content_words": length_stats([words(t) + words(c) for t, c in zip(an_title, an_content)]),
    "per_class_content_words": cat_lengths,
    "duplicates": {
        "exact_content_extra": sum(v - 1 for v in content_exact.values() if v > 1),
        "normalized_content_extra": sum(v - 1 for v in content_norm.values() if v > 1),
        "exact_title_content_extra": sum(v - 1 for v in pair_exact.values() if v > 1),
        "exact_title_extra": sum(v - 1 for v in title_dup.values() if v > 1),
        "unique_exact_content": len(content_exact),
        "duplicate_content_groups_cross_category": sum(1 for v in by_content.values() if len(v) > 1),
        "duplicate_title_groups_cross_category": sum(1 for v in by_title.values() if len(v) > 1),
    },
    "script": script_stats(an_content),
    "rows_with_newline": sum(1 for x in an_content if x and "\n" in x),
    "rows_arabic_ratio_below_0_3": sum(
        1 for x in an_content if len(AR.findall(x or "")) / max(1, len(x or "")) < 0.3
    ),
    "splits": "Aucun split fourni (fichier unique)",
    "label_method": "Non vérifié (aucun README ; labels probablement issus des rubriques éditoriales)",
}
print("Arabic News OK", an_rows, flush=True)

# =====================================================================
# 2. MULTILINGUAL DOCUMENT CLASSIFICATION
# =====================================================================
ml_path = os.path.join(BASE, "Multilingual Document Classification", "0000.parquet")
ml_pf, ml_meta = parquet_meta(ml_path)
ml = pq.read_table(ml_path)
ml_rows = ml.num_rows
ml_orig = ml.column("original").to_pylist()
ml_tr = ml.column("translated").to_pylist()
ml_lang = ml.column("language").to_pylist()
ml_id = ml.column("id").to_pylist()

lang_counts = collections.Counter(ml_lang)
ar_family = {c: lang_counts.get(c, 0) for c in ["arb_Arab", "ary_Arab", "arz_Arab", "ars_Arab"]}
ar_script = {k: v for k, v in sorted(lang_counts.items()) if k.endswith("_Arab")}

LABEL_COLS = [
    "nvidia_domain",
    "doc_type_v1_primary",
    "doc_type_v2_primary",
    "bloom_cognitive_primary",
    "bloom_knowledge_primary",
    "educational_level_primary",
    "reasoning_depth_primary",
    "missing_content_primary",
    "extraction_artifacts_primary",
    "technical_correctness_primary",
    "fdc_primary",
]
label_dists = {}
label_card = {}
for col in LABEL_COLS:
    if col not in ml.column_names:
        continue
    vals = ml.column(col).to_pylist()
    c = collections.Counter(v for v in vals if v is not None)
    label_card[col] = len(c)
    label_dists[col] = {k: {"count": v, "pct": round(100 * v / ml_rows, 2)} for k, v in c.most_common()}
    label_dists[col]["__null__"] = ml.column(col).null_count

# nulls toutes colonnes
nulls = {c: ml.column(c).null_count for c in ml.column_names}

# target subsets
def subset_stats(code):
    idx = [i for i, L in enumerate(ml_lang) if L == code]
    if not idx:
        return {"n": 0}
    dom = collections.Counter(ml.column("nvidia_domain")[i].as_py() for i in idx)
    dt1 = collections.Counter(ml.column("doc_type_v1_primary")[i].as_py() for i in idx)
    dt2 = collections.Counter(ml.column("doc_type_v2_primary")[i].as_py() for i in idx)
    return {
        "n": len(idx),
        "original_words": length_stats([words(ml_orig[i]) for i in idx]),
        "translated_words": length_stats([words(ml_tr[i]) for i in idx]),
        "domain_top": dom.most_common(10),
        "doc_type_v1_top": dt1.most_common(10),
        "doc_type_v2_top": dt2.most_common(10),
        "arabic_script_ratio": round(
            len(AR.findall(" ".join(ml_orig[i] for i in idx))) / max(1, len(" ".join(ml_orig[i] for i in idx))), 4
        ) if code.endswith("_Arab") else None,
    }

target_subsets = {code: subset_stats(code) for code in ["arb_Arab", "ary_Arab", "arz_Arab", "ars_Arab", "fra_Latn", "eng_Latn"]}

# duplicate checks
id_dup = len(ml_id) - len(set(ml_id))
orig_exact = collections.Counter(h64(x) for x in ml_orig)
tr_exact = collections.Counter(h64(x) for x in ml_tr)

# English-ness of translated
def en_ratio(s):
    w = (s or "").lower().split()
    return sum(1 for x in w if x in EN_W) / max(1, len(w))

en_ratios = [en_ratio(x) for x in ml_tr]

ml_stats = {
    "dataset": "Multilingual Document Classification",
    "file": os.path.basename(ml_path),
    "size_mb": round(os.path.getsize(ml_path) / 1048576, 3),
    "rows": ml_rows,
    "columns": ml.column_names,
    "task": "multi-tâche (plusieurs cibles indépendantes), chaque cible mono-étiquette",
    "nulls": nulls,
    "n_languages": len(lang_counts),
    "languages_per_count": dict(collections.Counter(lang_counts.values())),
    "languages": dict(lang_counts.most_common()),
    "arabic_family_counts": ar_family,
    "arabic_script_counts": ar_script,
    "french_counts": {k: v for k, v in lang_counts.items() if k.startswith("fra")},
    "english_source_counts": {k: v for k, v in lang_counts.items() if k.startswith("eng")},
    "label_cardinalities": label_card,
    "label_distributions": label_dists,
    "target_subsets": target_subsets,
    "length_original_words": length_stats([words(x) for x in ml_orig]),
    "length_translated_words": length_stats([words(x) for x in ml_tr]),
    "duplicates": {
        "id_duplicated": id_dup,
        "unique_ids": len(set(ml_id)),
        "exact_original_extra": sum(v - 1 for v in orig_exact.values() if v > 1),
        "exact_translated_extra": sum(v - 1 for v in tr_exact.values() if v > 1),
    },
    "script_original": script_stats(ml_orig),
    "translated_english_stopword_ratio": {
        "mean": round(float(np.mean(en_ratios)), 4),
        "p05": round(float(np.percentile(en_ratios, 5)), 4),
        "min": round(float(min(en_ratios)), 4),
        "rows_below_0_02": sum(1 for x in en_ratios if x < 0.02),
    },
    "splits": "Aucun split fourni (fichier unique)",
    "label_method": "Non vérifié : métadonnées de type pipeline automatique (nvidia_domain, bloom_*, fdc_*, reasoning_depth, technical_correctness, extraction_artifacts) ; aucune preuve d'annotation humaine",
    "translation": "Colonne 'translated' = traduction anglaise automatique de 'original' (aucun anglais natif source)",
}
print("Multilingual OK", ml_rows, flush=True)

# =====================================================================
# 3. SILENT WITNESS (JSON dans .txt)
# =====================================================================
sw_dir = os.path.join(BASE, "Silent Witness")
sw_splits = {}
sw_all = []
for split, fname in [("train", "train.txt"), ("test", "test.txt")]:
    p = os.path.join(sw_dir, fname)
    data = json.load(open(p, encoding="utf-8"))
    for o in data:
        o["__split__"] = split
    sw_all.extend(data)
    langs = collections.Counter(o.get("language") for o in data)
    parsed = []
    card = collections.Counter()
    lab = collections.Counter()
    for o in data:
        s = o.get("labels")
        try:
            L = ast.literal_eval(s) if isinstance(s, str) else s
        except Exception:
            L = []
        if not isinstance(L, list):
            L = [L]
        L = [str(x) for x in L if x]
        parsed.append(L)
        card[len(L)] += 1
        for x in L:
            lab[x] += 1
    sw_splits[split] = {
        "file": fname,
        "size_mb": round(os.path.getsize(p) / 1048576, 3),
        "passages": len(data),
        "languages": dict(langs),
        "words": length_stats([words(o.get("text")) for o in data]),
        "labels_per_passage": {str(k): v for k, v in sorted(card.items())},
        "mean_labels_per_passage": round(sum(k * v for k, v in card.items()) / len(data), 3),
        "label_counts": dict(lab.most_common()),
        "n_labels_used": len(lab),
        "confidence": dict(collections.Counter(o.get("confidence") for o in data)),
        "synthetic": dict(collections.Counter(str(o.get("synthetic")) for o in data)),
        "source_org": dict(collections.Counter(o.get("source_org") for o in data)),
        "geographic_scope_top": collections.Counter(o.get("geographic_scope") for o in data).most_common(15),
        "script": script_stats([o.get("text") for o in data]),
        "exact_text_extra": sum(v - 1 for v in collections.Counter(h64(o.get("text")) for o in data).values() if v > 1),
    }

# language/script mismatch + leakage
mismatch = 0
for o in sw_all:
    tx = o.get("text") or ""
    n = max(1, len(tx))
    a = len(AR.findall(tx)) / n
    l = len(LAT.findall(tx)) / n
    lang = o.get("language")
    if lang == "ar" and l > 0.5:
        mismatch += 1
    if lang in ("fr", "en") and a > 0.5:
        mismatch += 1

train_docs = {o["doc_id"] for o in sw_all if o["__split__"] == "train"}
test_docs = {o["doc_id"] for o in sw_all if o["__split__"] == "test"}
train_pass = {o["passage_id"] for o in sw_all if o["__split__"] == "train"}
test_pass = {o["passage_id"] for o in sw_all if o["__split__"] == "test"}

sw_stats = {
    "dataset": "Silent Witness",
    "format": "JSON array stocké dans des fichiers .txt",
    "files": {"train": "train.txt", "test": "test.txt"},
    "size_mb": round(sum(os.path.getsize(os.path.join(sw_dir, f)) for f in ["train.txt", "test.txt"]) / 1048576, 3),
    "rows_total": len(sw_all),
    "columns": list(sw_all[0].keys()),
    "task": "classification multi-label (1 à 8 labels par passage, 11 catégories)",
    "splits": sw_splits,
    "languages_total": dict(collections.Counter(o.get("language") for o in sw_all)),
    "language_script_mismatch_rows": mismatch,
    "leakage": {
        "train_docs": len(train_docs),
        "test_docs": len(test_docs),
        "doc_overlap": len(train_docs & test_docs),
        "test_docs_seen_in_train_pct": round(100 * len(train_docs & test_docs) / max(1, len(test_docs)), 2),
        "train_passages": len(train_pass),
        "test_passages": len(test_pass),
        "passage_overlap": len(train_pass & test_pass),
    },
    "length_words_all": length_stats([words(o.get("text")) for o in sw_all]),
    "script_all": script_stats([o.get("text") for o in sw_all]),
    "synthetic_values": dict(collections.Counter(str(o.get("synthetic")) for o in sw_all)),
    "confidence_values": dict(collections.Counter(o.get("confidence") for o in sw_all)),
    "label_method": "Non vérifié : 'confidence'=high et 'synthetic'=False fournis, mais aucune documentation d'annotation ; contenu issu de rapports OHCHR/Amnesty/FIDH/HRW",
}
print("Silent Witness OK", len(sw_all), flush=True)

# =====================================================================
# GLOBAL
# =====================================================================
all_size = round(an_stats["size_mb"] + ml_stats["size_mb"] + sw_stats["size_mb"], 4)
all_rows = an_rows + ml_rows + len(sw_all)

payload = {
    "meta": {
        "projet": "PDF NLP Assistant — Intelligent PDF Processing Platform",
        "objet": "Audit technique des datasets de text/document classification",
        "dossier_source": "DATASETS/CLASSIFICATION",
        "regle": "Aucun entraînement, aucune modification/suppression, aucun téléchargement.",
        "outils": "Python 3.12.10, pyarrow 26.0.1, numpy",
        "date": "2026-12-11",
        "conventions": {
            "exemple": "un enregistrement (ligne Parquet ou objet JSON)",
            "mot": "séparation sur les espaces (approximation commune à tous les datasets)",
            "doublon_exact": "hash blake2b 64 bits du texte brut",
            "doublon_normalise": "minuscules + espaces normalisés",
            "fuite_documentaire": "un même doc_id présent dans train et test",
        },
        "limites": [
            "Les longueurs sont mesurées en mots (split sur espaces), pas en tokens de subword.",
            "Les méthodes d'annotation ne sont pas documentées : Non vérifié pour les trois datasets.",
            "Aucun README/LICENSE n'est présent : licences et provenance Non vérifiées.",
            "Aucune évaluation humaine de la justesse des labels n'a été réalisée.",
        ],
    },
    "synthese_globale": {
        "datasets": 3,
        "fichiers": 4,
        "exemples_total": all_rows,
        "taille_totale_mb": all_size,
        "langues_presentes": ["arabe", "français", "anglais", "100 langues (Multilingual)"],
        "taches": {
            "Arabic News Classification": "multiclasses mono-étiquette (4 thèmes, arabe)",
            "Multilingual Document Classification": "multi-tâche (domaine + type de document + taxonomies), 100 langues",
            "Silent Witness": "multi-label (11 violations, ar/fr/en)",
        },
    },
    "datasets_stats": {
        "Arabic News Classification": an_stats,
        "Multilingual Document Classification": ml_stats,
        "Silent Witness": sw_stats,
    },
}

out = os.path.join(OUT, "classification_stats.json")
with open(out, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, ensure_ascii=False, indent=2)
print("\nECRIT", out)
print(f"Total exemples={all_rows:,} taille={all_size} Mo")
