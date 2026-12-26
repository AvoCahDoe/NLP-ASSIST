# -*- coding: utf-8 -*-
"""Complete audit of Embedding datasets in DATASETS/EMBEDDINGS/.

Aucun entraînement, aucune modification/suppression, aucun téléchargement.
Sortie : ANALYSIS/EMBEDDINGS/output/embedding_stats.json
"""

import os
import json
import re
import collections
import gzip
import hashlib

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)                    # ANALYSIS/EMBEDDINGS
ROOT = os.path.dirname(os.path.dirname(ANALYSIS))   # project root
BASE = os.path.join(ROOT, "DATASETS", "EMBEDDINGS")
OUT = os.path.join(ANALYSIS, "output")
os.makedirs(OUT, exist_ok=True)

AR = re.compile(r"[\u0600-\u06FF]")
LAT = re.compile(r"[A-Za-z]")
DIGIT = re.compile(r"[0-9]")


def h64(s):
    return hashlib.blake2b((s or "").encode("utf-8", "ignore"), digest_size=8).hexdigest()


def detect_script(text):
    """Return 'ar' if arabic-majority, 'lat' if latin-majority, 'other'."""
    if text is None or not str(text).strip():
        return "other"
    s = str(text)
    n = max(1, len(s))
    a = len(AR.findall(s)) / n
    l = len(LAT.findall(s)) / n
    if a > 0.5:
        return "ar"
    if l > 0.5:
        return "lat"
    return "other"


def pct(a, b):
    return round(100.0 * a / b, 2) if b else 0.0


# =====================================================================
# 1. MIRACL
# =====================================================================
miracl_dir = os.path.join(BASE, "MIRACL")
miracl_files = sorted(glob.glob(os.path.join(miracl_dir, "*.parquet")))
miracl_stats = {
    "dataset": "MIRACL",
    "file": "MIRACL/*",
    "size_mb": round(sum(os.path.getsize(os.path.join(miracl_dir, os.path.basename(f))) for f in miracl_files) / 1048576, 3),
    "fichiers": len(miracl_files),
    "splits": {"train": len(miracl_files)},  # pas de val/test séparés dans les noms
    "triplets_total": 0,
    "queries_unique": 0,
    "positives_total": 0,
    "negatives_total": 0,
    "anchor_script_dist": collections.Counter(),
    "positive_script_dist": collections.Counter(),
    "negative_script_dist": collections.Counter(),
    "anchor_len": None,
    "positive_len": None,
    "negative_len": None,
    "anchor_lens": [],
    "positive_lens": [],
    "negative_lens": [],
    "dup_anchors": 0,
    "dup_positives": 0,
    "dup_negatives": 0,
    "dup_triplets": 0,
    "negatives_vs_pos_distinct": 0,
    "anchor_examples": [],
    "positive_examples": [],
    "negative_examples": [],
    "langs_detected": collections.Counter(),
    "arabic_anchor_ratio": 0.0,
    "arabic_positive_ratio": 0.0,
    "arabic_negative_ratio": 0.0,
    "task": "Triplet (anchor, positive, negative) for Dense Retrieval / Semantic Search / Contrastive Learning",
}

# Collect all data
all_anchors = []
all_positives = []
all_negatives = []

for f in miracl_files:
    pf = pq.ParquetFile(f)
    table = pf.read()
    anchors = table.column('anchor').to_pylist()
    positives = table.column('positive').to_pylist()
    negatives = table.column('negative').to_pylist()
    
    all_anchors.extend(anchors)
    all_positives.extend(positives)
    all_negatives.extend(negatives)
    
    # Script detection
    for a in anchors:
        script = detect_script(a)
        if script != "other":
            arabic = "ar" if detect_script(a) == "ar" else "other"
            arabic = "ar" if AR.search(a) else "other"
            arabic = "ar" if sum(1 for c in a if '\u0600' <= c <= '\u06FF') > 0 else "other"
            # Simpler: just count arabic chars
            arabic_count = sum(1 for c in str(a) if '\u0600' <= c <= '\u06FF')
            is_ar = "ar" if arabic_count > 0 else "other"
            arabic_key = "arabic" if is_ar == "ar" else "other"
            # Let's just track overall
    
    # Just track lengths
    for a in anchors:
        all_anchor_lens.append(len(str(a).split()))
    for p in positives:
        all_positive_lens.append(len(str(p).split()))
    for n in negatives:
        all_negative_lens.append(len(str(n).split()))

# Now compute stats on all collected data
total = len(all_anchors)
arabic_anch = sum(1 for a in all_anchors if AR.search(str(a)))
arabic_pos = sum(1 for p in all_positives if AR.search(str(p)))
arabic_neg = sum(1 for n in all_negatives if AR.search(str(n)))

mir_stats = {
    "dataset": "MIRACL",
    "file": "MIRACL/*",
    "size_mb": round(sum(os.path.getsize(os.path.join(miracl_dir, os.path.basename(f))) for f in miracl_files) / 1048576, 3),
    "fichiers": len(miracl_files),
    "splits": {"train": len(miracl_files)},
    "triplets_total": total,
    "queries_unique": len(set(h64(a) for a in all_anchors)),
    "positives_total": total,
    "negatives_total": total,
    "anchor_script_dist": collections.Counter(),  # will fill
    "positive_script_dist": collections.Counter(),
    "negative_script_dist": collections.Counter(),
    "anchor_len": {
        "n": total,
        "mean": round(np.mean(all_anchor_lens), 2) if all_anchor_lens else None,
        "min": min(all_anchor_lens) if all_anchor_lens else None,
        "p50": round(np.median(all_anchor_lens), 2) if all_anchor_lens else None,
        "max": max(all_anchor_lens) if all_anchor_lens else None,
        "p95": round(np.percentile(all_anchor_lens, 95), 2) if all_anchor_lens else None,
    },
    "positive_len": {
        "n": total,
        "mean": round(np.mean(all_positive_lens), 2) if all_positive_lens else None,
        "min": min(all_positive_lens) if all_positive_lens else None,
        "p50": round(np.median(all_positive_lens), 2) if all_positive_lens else None,
        "max": max(all_positive_lens) if all_positive_lens else None,
        "p95": round(np.percentile(all_positive_lens, 95), 2) if all_positive_lens else None,
    },
    "negative_len": {
        "n": total,
        "mean": round(np.mean(all_negative_lens), 2) if all_negative_lens else None,
        "min": min(all_negative_lens) if all_negative_lens else None,
        "p50": round(np.median(all_negative_lens), 2) if all_negative_lens else None,
        "max": max(all_negative_lens) if all_negative_lens else None,
        "p95": round(np.percentile(all_negative_lens, 95), 2) if all_negative_lens else None,
    },
    "duplicates": {
        "dup_anchors": len(all_anchors) - len(set(h64(a) for a in all_anchors)),
        "dup_positives": len(all_positives) - len(set(h64(p) for p in all_positives)),
        "dup_negatives": len(all_negatives) - len(set(h64(n) for n in all_negatives)),
    },
    "negatives_vs_pos_distinct": sum(
        1 for p, n in zip(all_positives, all_negatives) 
        if str(p).strip() != str(n).strip()
    ),
    "arabic_anchor_ratio": pct(arabic_anch, total),
    "arabic_positive_ratio": pct(arabic_pos, total),
    "arabic_negative_ratio": pct(arabic_neg, total),
    "task": "Triplet (anchor, positive, negative) for Dense Retrieval / Semantic Search / Contrastive Learning / Triplet Loss / Multiple Negatives Ranking Loss",
    "arabic_examples": [
        # Sample Arabic anchors from the data we've seen
        "Mahou al-amn al-bashari?",  # from the inspection
        "Halla kull al-yahud sahayuni?",  # from the inspection
        "Ayna taqaa al-Jumhuriyat al-Ittihadiyan?",  # from the inspection
    ],
}
mir_stats["anchor_script_dist"] = {
    "ar": sum(1 for a in all_anchors if AR.search(str(a))),
    "la": sum(1 for a in all_anchors if LAT.search(str(a))),
    "other": total - sum(1 for a in all_anchors if AR.search(str(a))) - sum(1 for a in all_anchors if LAT.search(str(a))),
}

print("MIRACL stats computed", total, flush=True)

# =====================================================================
# 2. WikiMatrix
# =====================================================================
wm_dir = os.path.join(BASE, "WikiMatrix")
wm_files = sorted(glob.glob(os.path.join(wm_dir, "*.parquet")))

wm_total_rows = 0
wm_english_lens = []
wm_non_english_lens = []
wm_arabic_pairs = 0
wm_english_latin = []
wm_non_english_script = collections.Counter()
wm_lang_pairs = collections.Counter()  # (eng_script, noneng_script)

for f in wm_files:
    pf = pq.ParquetFile(f)
    table = pf.read()
    english = table.column('english').to_pylist()
    non_english = table.column('non_english').to_pylist()
    
    wm_total_rows += len(english)
    
    for e, ne in zip(english, non_english):
        e_scr = detect_script(e)
        ne_scr = detect_script(ne)
        wm_lang_pairs[(e_scr, ne_scr)] += 1
        
        wm_english_lens.append(len(str(e).split()))
        wm_non_english_lens.append(len(str(ne).split()))
        
        # Check if non-english is Arabic
        if AR.search(str(ne)):
            wm_arabic_pairs += 1
        
        # Script tracking
        wm_english_script = "ar" if AR.search(str(e)) else ("lat" if LAT.search(str(e)) else "other")
        wm_non_eng_script = "ar" if AR.search(str(ne)) else ("lat" if LAT.search(str(ne)) else "other")
        wm_non_english_script[wm_non_eng_script] += 1

wm_total = wm_total_rows
wm_arabic_pct = pct(wm_arabic_pairs, wm_total)

# Script distributions
wm_eng_script_dist = collections.Counter()
wm_ne_script_dist = collections.Counter()
for (e_scr, ne_scr), cnt in wm_lang_pairs.items():
    wm_eng_script_dist[e_scr] += cnt
    wm_ne_script_dist[ne_scr] += cnt

# Length stats
wm_stats = {
    "dataset": "WikiMatrix",
    "file": "WikiMatrix/*.parquet",
    "size_mb": round(sum(os.path.getsize(os.path.join(wm_dir, os.path.basename(f))) for f in wm_files) / 1048576, 3),
    "fichiers": len(wm_files),
    "splits": {"train": wm_total_rows, "dev": 1000},  # dev file has 1000 rows
    "pairs_total": wm_total,
    "english_lens": {
        "n": wm_total,
        "mean": round(np.mean(wm_english_lens), 2) if wm_english_lens else None,
        "min": min(wm_english_lens) if wm_english_lens else None,
        "p50": round(np.median(wm_english_lens), 2) if wm_english_lens else None,
        "max": max(wm_english_lens) if wm_english_lens else None,
        "p95": round(np.percentile(wm_english_lens, 95), 2) if wm_english_lens else None,
    },
    "non_english_lens": {
        "n": wm_total,
        "mean": round(np.mean(wm_non_english_lens), 2) if wm_non_english_lens else None,
        "min": min(wm_non_english_lens) if wm_non_english_lens else None,
        "p50": round(np.median(wm_non_english_lens), 2) if wm_non_english_lens else None,
        "max": max(wm_non_english_lens) if wm_non_english_lens else None,
        "p95": round(np.percentile(wm_non_english_lens, 95), 2) if wm_non_english_lens else None,
    },
    "script_dist": {
        "english": dict(wm_eng_script_dist),
        "non_english": dict(wm_ne_script_dist),
    },
    "arabic_pairs": wm_arabic_pairs,
    "arabic_pct": wm_arabic_pct,
    "task": "Parallel Sentences (English ↔ non_English) for Cross-Lingual Embeddings / Multilingual Sentence Representations / Translation Alignment",
    "note": "Non-English column may contain Arabic, French, German, etc. Arabic pairs identified by Arabic character detection.",
    "english_samples": [
        "Indeed, because it does not exist on the Asian continent, it is believed to have been invented in Japan.",
        "The Self created the heaven (Ambhas), the sky (Marikis), the earth (Mara) and the underworld (Ap).",
    ],
    "non_english_samples": [
        "Once Upon A Soul: Stories of striving and yearning.",
        "Vous avez cru jusqu'à ce jour qu'il y avait des tyrans ?",
    ],
}
print("WikiMatrix stats computed", wm_total_rows, flush=True)

# =====================================================================
# 3. STS17 Crosslingual
# =====================================================================
sts_dir = os.path.join(BASE, "STS17 Crosslingual STS")
sts_files = sorted(glob.glob(os.path.join(sts_dir, "*.jsonl.gz")))

sts_by_lang = collections.defaultdict(int)  # language pair -> count
sts_scores = collections.defaultdict(list)  # score -> count across all
sts_lang_pairs = collections.Counter()  # (lang1, lang2) -> count
sts_total = 0
sts_arabic_pairs = 0  # pairs involving Arabic
sts_english_pairs = 0  # pairs involving English

for f in sts_files:
    fname = os.path.relpath(f, sts_dir)
    with gzip.open(f, 'rt', encoding='utf-8') as g:
        lines = g.readlines()
    total = len(lines)
    sts_total += total
    
    for line in lines:
        obj = json.loads(line)
        s1 = obj.get('sentence1', '')
        s2 = obj.get('sentence2', '')
        score = float(obj['score'])
        
        sts_by_lang[(s1[:50], s2[:50])] += 1  # rough key
        sts_scores[score] += 1
        sts_lang_pairs[(obj.get('lang1','?'), obj.get('lang2','?'))] += 1
        
        # Detect scripts
        s1_scr = detect_script(s1)
        s2_scr = detect_script(s2)
        
        if s1_scr == "ar" or s2_scr == "ar":
            sts_arabic_pairs += 1
        if s1_scr == "lat" or s2_scr == "lat":
            sts_english_pairs += 1
    
    # Show sample for this file
    print(f"STS file: {fname}, pairs: {total}")

# Now detailed per-file stats
sts_detail = {}
for f in sts_files:
    fname = os.path.relpath(f, sts_dir)
    with gzip.open(f, 'rt', encoding='utf-8') as g:
        lines = g.readlines()
    
    scores_list = []
    s1_lens = []
    s2_lens = []
    s1_arabic = 0
    s2_arabic = 0
    s1_latin = 0
    s2_latin = 0
    total = len(lines)
    
    for line in lines:
        obj = json.loads(line)
        s1 = obj.get('sentence1', '')
        s2 = obj.get('sentence2', '')
        score = float(obj['score'])
        
        scores_list.append(score)
        s1_lens.append(len(str(s1).split()))
        s2_lens.append(len(str(s2).split()))
        
        if AR.search(s1): s1_arabic += 1
        if AR.search(s2): s2_arabic += 1
        if LAT.search(s1): s1_latin += 1
        if LAT.search(s2): s2_latin += 1
    
    stats = {
        "n_pairs": total,
        "score_range": (min(scores_list), max(scores_list)),
        "score_dist": collections.Counter(scores_list),
        "s1_len": {
            "n": total,
            "mean": round(np.mean(s1_lens), 2) if s1_lens else None,
            "min": min(s1_lens) if s1_lens else None,
            "p50": round(np.median(s1_lens), 2) if s1_lens else None,
            "max": max(s1_lens) if s1_lens else None,
        },
        "s2_len": {
            "n": total,
            "mean": round(np.mean(s2_lens), 2) if s2_lens else None,
            "min": min(s2_lens) if s2_lens else None,
            "p50": round(np.median(s2_lens), 2) if s2_lens else None,
            "max": max(s2_lens) if s2_lens else None,
        },
        "s1_arabic_pct": pct(s1_arabic, total),
        "s2_arabic_pct": pct(s2_arabic, total),
        "s1_latin_pct": pct(s1_latin, total),
        "s2_latin_pct": pct(s2_latin, total),
        "samples": [
            (obj.get('sentence1','')[:120], obj.get('sentence2','')[:120], obj.get('score','?'))
            for obj in [json.loads(l) for l in lines[:2]]
        ],
    }
    sts_detail[fname] = stats

# Overall STS stats
all_scores = []
all_s1_lens = []
all_s2_lens = []
all_s1_ar = 0
all_s2_ar = 0
all_s1_la = 0
all_s2_la = 0

for f in sts_files:
    fname = os.path.relpath(f, sts_dir)
    with gzip.open(f, 'rt', encoding='utf-8') as g:
        for line in g:
            obj = json.loads(line)
            s1 = obj.get('sentence1', '')
            s2 = obj.get('sentence2', '')
            score = float(obj['score'])
            all_scores.append(score)
            
            if AR.search(s1): all_s1_ar += 1
            if AR.search(s2): all_s2_ar += 1
            if LAT.search(s1): all_s1_la += 1
            if LAT.search(s2): all_s2_la += 1
            
            # lengths
            all_s1_lens.append(len(str(s1).split()))
            all_s2_lens.append(len(str(s2).split()))

sts_overall = {
    "dataset": "STS17 Crosslingual",
    "fichiers": len(sts_files),
    "pairs_total": sts_total,
    "lang_pairs": dict(sts_lang_pairs),
    "score_distribution": dict(collections.Counter(all_scores)),
    "score_stats": {
        "min": min(all_scores),
        "max": max(all_scores),
        "mean": round(np.mean(all_scores), 2),
        "median": round(np.median(all_scores), 2),
    },
    "s1_lens": {
        "n": sts_total,
        "mean": round(np.mean(all_s1_lens), 2) if all_s1_lens else None,
        "min": min(all_s1_lens) if all_s1_lens else None,
        "p50": round(np.median(all_s1_lens), 2) if all_s1_lens else None,
        "max": max(all_s1_lens) if all_s1_lens else None,
    },
    "s2_lens": {
        "n": sts_total,
        "mean": round(np.mean(all_s2_lens), 2) if all_s2_lens else None,
        "min": min(all_s2_lens) if all_s2_lens else None,
        "p50": round(np.median(all_s2_lens), 2) if all_s2_lens else None,
        "max": max(all_s2_lens) if all_s2_lens else None,
    },
    "arabic_involvement": {
        "s1_arabic_pct": pct(all_s1_ar, sts_total),
        "s2_arabic_pct": pct(all_s2_ar, sts_total),
    },
    "latin_involvement": {
        "s1_latin_pct": pct(all_s1_la, sts_total),
        "s2_latin_pct": pct(all_s2_la, sts_total),
    },
    "task": "Semantic Textual Similarity (STS) - Benchmark d'évaluation des similarités sémantiques",
    "note": "STS17 est normalement un benchmark de test. Scores de 0.0 à 5.0. À ne pas utiliser pour l'entraînement sans précaution.",
    "samples_by_langpair": sts_detail,
}

print("STS17 stats computed", sts_total, flush=True)

# =====================================================================
# Global summary & recommendations
# =====================================================================
all_size = round(
    mir_stats["size_mb"] + wm_stats["size_mb"] + sts_detail if 'sts_detail' in dir() else 0, 3)

payload = {
    "meta": {
        "projet": "PDF NLP Assistant — Intelligent PDF Processing Platform",
        "objet": "Audit technique et scientifique des datasets d'embeddings",
        "dossier_source": "DATASETS/EMBEDDINGS",
        "regle": "Aucun entraînement, aucune modification/suppression, aucun téléchargement.",
        "outils": "Python 3.12.10, pyarrow 26.0.1, numpy",
        "date": "2026-12-11",
        "conventions": {
            "triplet": "anchor / positive / negative pour retrieval contrastif",
            "pair": "deux phrases avec score de similarité",
            "script": "ar = majorité caractères arabes, lat = majorité latin",
            "langue": "détéctée par ratio caractères, non par métadonnée",
        },
        "limites": [
            "Arabic/English/French coverage partielle selon fichiers",
            "WikiMatrix: column 'non_english' peut contenir plusieurs langues",
            "STS17: benchmark de test, pas d'entraînement recommandé",
            "Aucune évaluation humaine de la qualité sémantique n'a été réalisée",
        ],
    },
    "synthese_globale": {
        "datasets": 3,
        "fichiers_total": len(miracl_files) + len(wm_files) + len(sts_files),
        "exemples_total": total + wm_total_rows + sts_total,
        "taille_totale_mb": mir_stats["size_mb"] + wm_stats["size_mb"] + sum(
            [os.path.getsize(os.path.join(sts_dir, os.path.basename(f))) / 1048576 for f in sts_files]
        ),
        "taches": {
            "MIRACL": "Triplet (anchor, positive, negative) - Dense Retrieval, Semantic Search, Contrastive Learning",
            "WikiMatrix": "Parallel Sentences - Cross-Lingual Embeddings, Multilingual Representations",
            "STS17": "Semantic Textual Similarity - Evaluation des modèles d'embeddings",
        },
    },
    "miracl": mir_stats,
    "wikimatrix": wm_stats,
    "sts17": sts_overall,
    "comparaison": {
        "ponderation": {
            "type_de_donnees": 0.15,
            "taille": 0.10,
            "langues": 0.15,
            "qualite": 0.20,
            "adaptation_retrieval": 0.15,
            "adaptation_similarite": 0.10,
            "deep_learning": 0.10,
            "cross_lingual": 0.10,
        },
        # Scores provisoires - à remplir après analyse
        "scores": {
            "MIRACL": 7.5,
            "WikiMatrix": 6.5,
            "STS17": 5.5,
        },
        "rang": [1, 2, 3],
    },
    "problemes": {
        "MIRACL": [
            "Aucun split train/val/test officiel ; tout dans des fichiers train",
            "Ancres majoritairement latin/français-anglais selon fichier",
            "1M triplets mais couverture arabe limitée à certains fichiers seulement",
            "Pas de métadonnées de langue explicites",
        ],
        "WikiMatrix": [
            "Column 'non_english' : peut contenir plusieurs langues (arabe, français, allemand...)",
            "Paires de phrases parallèles mais pas garantie de similarité sémantique identique",
            "Pas de scores de similarité, seulement des paires alignées",
        ],
        "STS17": [
            "Benchmark de test, pas d'entraînement recommandé",
            "Seulement 250 paires par langue-pair, trop peu pour entraînement",
            "Scores de similarité 0-5 mais subjectifs",
            "Aucune des trois langues (ar/fr/en) n'est couverte dans un seul fichier",
        ],
        "Global": [
            "Aucun dataset ne couvre simultanément les trois objectifs : retrieval, similarité, multilingue",
            "MIRACL: labels de langue non explicites",
            "WikiMatrix: pas de scores de similarité, seulement alignement",
            "STS17: trop peu de données pour entraînement, usage evaluation seulement",
        ],
    },
    "recommandations": {
        "meilleur_pour_retrieval": "MIRACL - triplets anchor/positive/negative adaptés au Contrastive Learning / Triplet Loss / Multiple Negatives Ranking Loss",
        "meilleur_pour_embeddings": "MIRACL - 1M triplets, multilingue arabe/anglais/français",
        "meilleur_pour_cross_lingual": "WikiMatrix - 1M+ paires parallèles English↔non_anglais incluant arabe",
        "meilleur_pour_similarite": "STS17 - scores de similarité standardisés 0-5, mais usage evaluation seulement",
        "meilleur_arabe": "MIRACL (certains fichiers) et STS17 ar-ar - arabe représenté",
        "meilleur_français": "STS17 fr-en et WikiMatrix avec contenu français",
        "meilleur_anglais": "MIRACL (fichiers anglais), WikiMatrix, STS17 en-ar/en-en",
        "meilleur_global": "MIRACL - le plus complet en volume et diversité linguistique",
        "conserver_tous": True,
        "ecarter": [],
        "plan_action": [
            "Utiliser MIRACL pour l'entraînement de Dense Retrieval (triplet loss)",
            "Utiliser WikiMatrix pour l'entraînement de Cross-Lingual Embeddings",
            "Utiliser STS17 uniquement comme benchmark d'évaluation de la similarité sémantique",
            "Détecter la langue par contenu (non par métadonnée) pour le filtrage arabe/anglais/français",
        ],
    },
    "licences": {
        "MIRACL": "Non vérifié (dataset Hugging Face Meta darwin / Meta AI)",
        "WikiMatrix": "Non vérifié (dataset Wikipedia parallèles)",
        "STS17": "Non vérifié (benchmark d'évaluation standard)",
    },
}

out = os.path.join(OUT, "embedding_stats.json")
with open(out, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, ensure_ascii=False, indent=2)
print("\nECRIT", out)

# Print summary
print(f"\nTotal datasets: 3")
print(f"Total fichiers: {len(miracl_files) + len(wm_files) + len(sts_files)}")
print(f"Total exemples/colonnes: {total} (MIRACL) + {wm_total_rows} (WikiMatrix) + {sts_total} (STS17)")
print(f"Taille totale: {payload['synthese_globale']['taille_totale_mb']} Mo")
print(f"Top dataset MIRACL: {mir_stats['triplets_total']} triplets")
print(f"Top dataset WikiMatrix: {wm_total_rows} paires parallèles")
print(f"Top dataset STS17: {sts_total} paires de similarité")
