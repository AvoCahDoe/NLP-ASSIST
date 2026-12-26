# -*- coding: utf-8 -*-
"""Analyse complète, en lecture seule, des datasets NER présents dans DATASETS/NER.

Couvre : ANERCorp (token-level), WikiANN (config arabe), OpenNER 1.0 (configs
arabe / anglais / roumain). Aucun entraînement, aucune écriture dans DATASETS/.
"""

import os
import sys
import json
import glob
import re
import hashlib
import collections

import numpy as np
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BASE = os.path.join(ROOT, "DATASETS", "NER")
OUTDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
os.makedirs(OUTDIR, exist_ok=True)

AR = re.compile(r"[\u0600-\u06FF]")
LAT = re.compile(r"[A-Za-z]")
AR_DIAC = re.compile(r"[\u064B-\u0652\u0670\u0640]")
RO_DIAC = re.compile(r"[\u0103\u00e2\u00ee\u0219\u021b\u015f\u0163]")
FR_DIAC = re.compile(r"[\u00e9\u00e8\u00ea\u00eb\u00e0\u00e7\u00f9\u00fb\u00f4\u00ee\u00ef\u0153]")
REPL = re.compile("\ufffd")
CTRL = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
HTML = re.compile(r"<[a-zA-Z/][^>]{0,80}>")
URL = re.compile(r"https?://|www\.")

EN_W = set("the and of to in is that for with was on as by at from this be are".split())
FR_W = set("le la les des du et est dans pour avec sur au aux ce cette un une pas plus".split())
RO_W = set("si in de la cu pe este sunt care din pentru un o se nu mai".split())

# Correspondance des types vers les catégories du projet
PROJECT_MAP = {
    "PERSON": {"PER", "PERS", "PERSON"},
    "ORG": {"ORG", "CORPORATION", "GROUP", "GPE-ORG", "ORG-DERIV", "ORG-PART"},
    "LOC": {"LOC", "FACILITY", "GPE", "GPE-LOC", "LOC-DERIV", "LOC-PART"},
    "DATE": {"DATE", "DATETIME", "PERIOD"},
    "TIME": {"TIME"},
    "MONEY": {"MONEY"},
    "PERCENT": {"PERCENT", "PERCENTAGE"},
    "QUANTITY": {"QUANTITY", "CARDINAL", "MEASURE", "NUM", "ORDINAL"},
}

# Fichiers réellement présents, avec configuration identifiée par la langue du contenu
FILES = [
    # ANERCorp
    dict(dataset="ANERCorp", config="ar", split="test",
         path=os.path.join(BASE, "ANERCorp", "test-00000-of-00001-245173671c05c71a (2).parquet")),
    # OpenNER 1.0 - arabe (fichiers sans suffixe)
    dict(dataset="OpenNER 1.0", config="ar", split="train",
         path=os.path.join(BASE, "OpenNER 1.0", "train-00000-of-00001.parquet")),
    dict(dataset="OpenNER 1.0", config="ar", split="dev",
         path=os.path.join(BASE, "OpenNER 1.0", "dev-00000-of-00001.parquet")),
    dict(dataset="OpenNER 1.0", config="ar", split="test",
         path=os.path.join(BASE, "OpenNER 1.0", "test-00000-of-00001.parquet")),
    # OpenNER 1.0 - anglais (suffixe (2) pour train/test, (1) pour dev)
    dict(dataset="OpenNER 1.0", config="en", split="train",
         path=os.path.join(BASE, "OpenNER 1.0", "train-00000-of-00001 (2).parquet")),
    dict(dataset="OpenNER 1.0", config="en", split="dev",
         path=os.path.join(BASE, "OpenNER 1.0", "dev-00000-of-00001 (1).parquet")),
    dict(dataset="OpenNER 1.0", config="en", split="test",
         path=os.path.join(BASE, "OpenNER 1.0", "test-00000-of-00001 (2).parquet")),
    # OpenNER 1.0 - roumain (suffixe (1) pour train/test, pas de dev)
    dict(dataset="OpenNER 1.0", config="ro", split="train",
         path=os.path.join(BASE, "OpenNER 1.0", "train-00000-of-00001 (1).parquet")),
    dict(dataset="OpenNER 1.0", config="ro", split="test",
         path=os.path.join(BASE, "OpenNER 1.0", "test-00000-of-00001 (1).parquet")),
    # WikiANN - config arabe
    dict(dataset="WikiANN", config="ar", split="train",
         path=os.path.join(BASE, "WikiANN", "train-00000-of-00001 (4).parquet")),
    dict(dataset="WikiANN", config="ar", split="validation",
         path=os.path.join(BASE, "WikiANN", "validation-00000-of-00001 (1).parquet")),
    dict(dataset="WikiANN", config="ar", split="test",
         path=os.path.join(BASE, "WikiANN", "test-00000-of-00001 (4).parquet")),
]

for f in FILES:
    if not os.path.exists(f["path"]):
        raise SystemExit("Fichier introuvable : " + f["path"])


def h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "ignore"), digest_size=8).digest(),
                          "little", signed=False)


def norm_text(tokens):
    return " ".join(" ".join(tokens).lower().split())


def norm_ar(tokens):
    s = " ".join(tokens)
    s = AR_DIAC.sub("", s)
    s = (s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
          .replace("ى", "ي").replace("ة", "ه"))
    return " ".join(s.lower().split())


def label_names(pf):
    md = pf.metadata.metadata or {}
    raw = md.get(b"huggingface") or md.get("huggingface")
    if not raw:
        return None
    info = json.loads(raw.decode("utf-8"))
    feats = info.get("info", {}).get("features", {})
    if "ner_tags" not in feats:
        return None
    feat = feats["ner_tags"]
    # ClassLabel direct (WikiANN) ou List(ClassLabel) (OpenNER)
    node = feat.get("feature", feat)
    return node.get("names")


def spanify(tags, names):
    """Retourne (spans, i_orphans, unknown) à partir d'une séquence de labels."""
    spans = []
    i_orphans = 0
    unknown = 0
    cur = None
    for i, tid in enumerate(tags):
        if tid is None or tid < 0 or tid >= len(names):
            unknown += 1
            if cur:
                spans.append(cur)
                cur = None
            continue
        name = names[tid]
        if name == "O":
            if cur:
                spans.append(cur)
                cur = None
            continue
        if "-" in name:
            prefix, base = name.split("-", 1)
        else:
            prefix, base = "B", name
        if prefix == "B":
            if cur:
                spans.append(cur)
            cur = {"type": base, "start": i, "end": i + 1}
        elif prefix == "I":
            if cur and cur["type"] == base and cur["end"] == i:
                cur["end"] = i + 1
            else:
                i_orphans += 1
                if cur:
                    spans.append(cur)
                cur = {"type": base, "start": i, "end": i + 1}
        else:
            unknown += 1
    if cur:
        spans.append(cur)
    return spans, i_orphans, unknown


def spanify_aner(pairs):
    """ANERCorp : liste de (word, tag) sur tout le fichier (frontières absentes)."""
    spans = []
    i_orphans = 0
    unknown = 0
    cur = None
    known = {"O", "B-PERS", "I-PERS", "B-LOC", "I-LOC", "B-ORG", "I-ORG", "B-MISC", "I-MISC"}
    for i, (_, tag) in enumerate(pairs):
        if tag not in known:
            unknown += 1
            if cur:
                spans.append(cur)
                cur = None
            continue
        if tag == "O":
            if cur:
                spans.append(cur)
                cur = None
            continue
        prefix, base = tag.split("-", 1)
        if prefix == "B":
            if cur:
                spans.append(cur)
            cur = {"type": base, "start": i, "end": i + 1}
        else:
            if cur and cur["type"] == base and cur["end"] == i:
                cur["end"] = i + 1
            else:
                i_orphans += 1
                if cur:
                    spans.append(cur)
                cur = {"type": base, "start": i, "end": i + 1}
    if cur:
        spans.append(cur)
    return spans, i_orphans, unknown


def lang_signature(tokens):
    s = " ".join(tokens)
    n = max(1, len(s))
    low = [w.lower() for w in tokens]
    return {
        "arabic_char_ratio": round(len(AR.findall(s)) / n, 4),
        "latin_char_ratio": round(len(LAT.findall(s)) / n, 4),
        "romanian_diacritics": len(RO_DIAC.findall(s)),
        "french_diacritics": len(FR_DIAC.findall(s)),
        "en_stopwords": sum(w in EN_W for w in low),
        "fr_stopwords": sum(w in FR_W for w in low),
        "ro_stopwords": sum(w in RO_W for w in low),
    }


def analyze_file(spec):
    path = spec["path"]
    pf = pq.ParquetFile(path)
    names = label_names(pf)
    table = pf.read()
    cols = {name: table.column(name).to_pylist() for name in table.column_names}
    size_mb = round(os.path.getsize(path) / 1048576, 3)

    is_aner = "word" in cols and "tag" in cols
    res = {
        "dataset": spec["dataset"],
        "config": spec["config"],
        "split": spec["split"],
        "file": os.path.basename(path),
        "size_mb": size_mb,
        "rows": pf.metadata.num_rows,
        "columns": table.column_names,
        "label_names": names,
        "label_count": len(names) if names else None,
    }

    if is_aner:
        words = cols["word"]
        tags = cols["tag"]
        res["tokens_total"] = len(words)
        res["sequences"] = None
        res["sequence_lengths"] = None
        res["empty_sequences"] = None
        res["length_mismatch"] = 0
        res["empty_tokens"] = sum(1 for w in words if w is None or not str(w).strip())
        res["ids"] = None
        res["langs_present"] = None
        pairs = [(w or "", t or "") for w, t in zip(words, tags)]
        spans, i_orphans, unknown = spanify_aner(pairs)
        tag_counts = collections.Counter(tags)
        res["tag_token_counts"] = {k: int(v) for k, v in tag_counts.items()}
        res["entity_span_counts"] = dict(collections.Counter(s["type"] for s in spans))
        res["i_orphans"] = i_orphans
        res["invalid_labels"] = unknown
        res["sentences_estimated_by_dot"] = sum(1 for w in words if (w or "").strip() == ".")
        res["spans_field"] = None
        res["spans_mismatch"] = None
        toks_for_sig = words
        all_tokens = words
        res["duplicates"] = {
            "exact_rows_duplicated": None,
            "normalized_rows_duplicated": None,
            "arabic_normalized_rows_duplicated": None,
            "unique_exact": None,
            "unique_normalized": None,
            "measure": "Non mesurable : fichier token-level sans frontières de phrases",
        }
        sents_norm = set()
        sents_ar = set()
    else:
        token_lists = cols["tokens"]
        tag_lists = cols["ner_tags"]
        n = len(token_lists)
        lengths = np.array([len(x or []) for x in token_lists], dtype=np.int64)
        res["tokens_total"] = int(lengths.sum())
        res["sequences"] = n
        res["sequence_lengths"] = {
            "mean": round(float(lengths.mean()), 2) if n else None,
            "median": float(np.median(lengths)) if n else None,
            "p05": float(np.percentile(lengths, 5)) if n else None,
            "p95": float(np.percentile(lengths, 95)) if n else None,
            "min": int(lengths.min()) if n else None,
            "max": int(lengths.max()) if n else None,
            "over_128": int((lengths > 128).sum()),
            "over_256": int((lengths > 256).sum()),
        }
        res["empty_sequences"] = int((lengths == 0).sum())
        mismatch = 0
        empty_tokens = 0
        invalid = 0
        i_orphans = 0
        spans_all = []
        tag_counts = collections.Counter()
        all_tokens = []
        for toks, tags in zip(token_lists, tag_lists):
            toks = toks or []
            tags = tags or []
            all_tokens.extend(toks)
            empty_tokens += sum(1 for w in toks if w is None or not str(w).strip())
            if len(toks) != len(tags):
                mismatch += 1
            spans, orph, unk = spanify([t if t is not None else -1 for t in tags], names)
            spans_all.extend(spans)
            i_orphans += orph
            invalid += unk
            for t in tags:
                if t is None or t < 0 or t >= len(names):
                    continue
                tag_counts[names[t]] += 1
        res["length_mismatch"] = mismatch
        res["empty_tokens"] = empty_tokens
        res["tag_token_counts"] = dict(tag_counts)
        res["entity_span_counts"] = dict(collections.Counter(s["type"] for s in spans_all))
        res["i_orphans"] = i_orphans
        res["invalid_labels"] = invalid
        res["sentences_estimated_by_dot"] = None

        # IDs
        if "id" in cols:
            ids = cols["id"]
            res["ids"] = {
                "count": len(ids),
                "unique": len(set(ids)),
                "duplicated": len(ids) - len(set(ids)),
                "min": min(ids) if ids else None,
                "max": max(ids) if ids else None,
            }
        else:
            res["ids"] = None

        # Langues déclarées (WikiANN)
        if "langs" in cols:
            lang_counter = collections.Counter(x for L in cols["langs"] for x in (L or []))
            res["langs_present"] = dict(lang_counter)
            res["rows_with_mixed_langs"] = sum(
                1 for L in cols["langs"] if len(set(L or [])) > 1
            )
        else:
            res["langs_present"] = None
            res["rows_with_mixed_langs"] = None

        # Spans textuels (WikiANN)
        if "spans" in cols:
            res["spans_field"] = {
                "rows_with_spans": sum(1 for L in cols["spans"] if L),
                "total_spans": sum(len(L or []) for L in cols["spans"]),
                "types": dict(collections.Counter(
                    str(x).split(":", 1)[0] for L in cols["spans"] for x in (L or []) if ":" in str(x)
                )),
            }
            b_counts = collections.Counter(s["type"] for s in spans_all)
            field_counts = collections.Counter(
                str(x).split(":", 1)[0] for L in cols["spans"] for x in (L or []) if ":" in str(x)
            )
            res["spans_mismatch"] = {
                "b_total": sum(b_counts.values()),
                "field_total": sum(field_counts.values()),
                "diff_by_type": {
                    t: b_counts.get(t, 0) - field_counts.get(t, 0)
                    for t in set(b_counts) | set(field_counts)
                    if b_counts.get(t, 0) != field_counts.get(t, 0)
                },
            }
        else:
            res["spans_field"] = None
            res["spans_mismatch"] = None

        # Doublons exacts et normalisés
        sents_norm = set()
        sents_ar = set()
        exact = 0
        norm_dup = 0
        norm_dup_ar = 0
        exact_set = set()
        for toks in token_lists:
            toks = toks or []
            key = h64("\x1f".join(toks))
            if key in exact_set:
                exact += 1
            else:
                exact_set.add(key)
            s = norm_text(toks)
            if s:
                if s in sents_norm:
                    norm_dup += 1
                sents_norm.add(s)
                sa = norm_ar(toks)
                if sa in sents_ar:
                    norm_dup_ar += 1
                sents_ar.add(sa)
        res["duplicates"] = {
            "exact_rows_duplicated": exact,
            "normalized_rows_duplicated": norm_dup,
            "arabic_normalized_rows_duplicated": norm_dup_ar if spec["config"] == "ar" else None,
            "unique_exact": len(exact_set),
            "unique_normalized": len(sents_norm),
        }
        toks_for_sig = all_tokens

    # Signature de langue et scripts (tous fichiers)
    res["language_signature"] = lang_signature(toks_for_sig)

    # Scripts par séquence (échantillon complet si raisonnable)
    rows_ar = rows_lat = rows_other = rows_mixed = 0
    replaced = controls = html = urls = 0
    for w in all_tokens:
        if w is None:
            continue
        if REPL.search(w):
            replaced += 1
        if CTRL.search(w):
            controls += 1
        if HTML.search(w):
            html += 1
        if URL.search(w):
            urls += 1
    if is_aner:
        tok_ar = tok_lat = tok_other = 0
        for w in all_tokens:
            text = w or ""
            nch = max(1, len(text))
            a = len(AR.findall(text)) / nch
            l = len(LAT.findall(text)) / nch
            if a > 0.30:
                tok_ar += 1
            elif l > 0.30:
                tok_lat += 1
            else:
                tok_other += 1
        res["script_rows"] = {
            "level": "token",
            "token_arabic_majority": tok_ar,
            "token_latin_majority": tok_lat,
            "token_other_or_digits": tok_other,
        }
    else:
        seqs = cols["tokens"]
        for toks in seqs:
            toks = toks or []
            text = " ".join(toks)
            nch = max(1, len(text))
            a = len(AR.findall(text)) / nch
            l = len(LAT.findall(text)) / nch
            if a > 0.30 and l > 0.30:
                rows_mixed += 1
            elif a > 0.30:
                rows_ar += 1
            elif l > 0.30:
                rows_lat += 1
            else:
                rows_other += 1
        res["script_rows"] = {
            "level": "sequence",
            "arabic_majority": rows_ar,
            "latin_majority": rows_lat,
            "mixed_arabic_latin": rows_mixed,
            "other_or_digits": rows_other,
        }
    res["char_flags"] = {
        "replacement_char": replaced,
        "control_char": controls,
        "html": html,
        "url": urls,
    }
    res["_sentences_norm"] = sents_norm
    res["_sentences_ar"] = sents_ar if not is_aner else set()
    return res


def toks_for_arabic(token_lists):
    return True


def toks_for_arabic(token_lists):
    return True


results = []
for spec in FILES:
    r = analyze_file(spec)
    print(f"{spec['dataset']:<12} {spec['config']:<2} {spec['split']:<10} "
          f"rows={r['rows']:>7} tokens={r['tokens_total']:>8}", flush=True)
    results.append(r)

# ---------------------------------------------------------------- agrégation
datasets = {}
for r in results:
    ds = datasets.setdefault(r["dataset"], {})
    cfg = ds.setdefault(r["config"], {"splits": {}, "label_names": r["label_names"]})
    cfg["splits"][r["split"]] = {k: v for k, v in r.items() if not k.startswith("_")}

# Totaux et classes par config
for dsname, cfgmap in datasets.items():
    for cfgname, cfg in cfgmap.items():
        splits = cfg["splits"]
        total_rows = sum(s.get("rows") or 0 for s in splits.values())
        total_tokens = sum(s.get("tokens_total") or 0 for s in splits.values())
        ent = collections.Counter()
        tok = collections.Counter()
        for s in splits.values():
            ent.update(s.get("entity_span_counts") or {})
            tok.update(s.get("tag_token_counts") or {})
        cfg["totals"] = {
            "rows": total_rows,
            "tokens": total_tokens,
            "entity_spans": dict(ent),
            "tag_token_counts": dict(tok),
        }
        # Couverture des catégories du projet
        coverage = {}
        for cat, types in PROJECT_MAP.items():
            n = sum(ent.get(t, 0) for t in types)
            coverage[cat] = n
        cfg["project_class_coverage"] = coverage

# Doublons entre splits d'une même config
for dsname, cfgmap in datasets.items():
    for cfgname, cfg in cfgmap.items():
        splits = [r for r in results if r["dataset"] == dsname and r["config"] == cfgname]
        cross = {}
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                a, b = splits[i], splits[j]
                cross[f"{a['split']}__{b['split']}"] = {
                    "normalized_sentences_shared": len(a["_sentences_norm"] & b["_sentences_norm"]),
                    "arabic_normalized_shared": len(a["_sentences_ar"] & b["_sentences_ar"]),
                }
        cfg["cross_split"] = cross

# Doublons entre datasets arabes
ar_sets = {}
for r in results:
    if r["config"] == "ar" and r["dataset"] in ("WikiANN", "OpenNER 1.0"):
        ar_sets.setdefault(r["dataset"], set()).update(r["_sentences_ar"])
cross_ds = {}
names = list(ar_sets)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = names[i], names[j]
        cross_ds[f"{a}__{b}"] = {
            "arabic_normalized_sentences_shared": len(ar_sets[a] & ar_sets[b]),
            "size_a": len(ar_sets[a]),
            "size_b": len(ar_sets[b]),
        }

# Supprimer les sets internes du JSON final
for r in results:
    del r["_sentences_norm"]
    del r["_sentences_ar"]

# ---------------------------------------------------------------- méta
all_rows = sum(r["rows"] for r in results)
all_tokens = sum(r["tokens_total"] for r in results)
all_size = round(sum(r["size_mb"] for r in results), 3)

payload = {
    "meta": {
        "projet": "PDF NLP Assistant — Intelligent PDF Processing Platform",
        "objet": "Analyse en lecture seule des datasets NER",
        "dossier_source": "DATASETS/NER",
        "regle": "Aucun entraînement, aucune modification/suppression, aucun téléchargement.",
        "outils": "Python 3.12.10, pyarrow 26.0.1, numpy",
        "fichiers_analyses": len(results),
        "lignes_total": all_rows,
        "tokens_total": all_tokens,
        "taille_totale_mb": all_size,
        "conventions": {
            "token": "unité telle que fournie par le dataset",
            "phrase_sequence": "une ligne de tokens/tags (sauf ANERCorp, token-level)",
            "entite": "un span B-... éventuellement suivi de I-... de même type",
            "bio_invalide": "I- sans entité de même type immédiatement précédente",
            "doublon": "hash 64 bits de la phrase normalisée (minuscules + espaces)",
            "normalisation_arabe": "suppression des diacritiques/tatweel, unifications alef/ya/ta marbuta",
        },
        "limites": [
            "ANERCorp est token-level : aucune frontière de phrase, doublons de phrases non mesurables.",
            "Les noms des configurations OpenNER 1.0 ne figurent pas dans les métadonnées : elles sont identifiées par la langue du contenu (arabe, anglais, roumain) et non par leur nom officiel.",
            "Aucune évaluation humaine de la qualité des annotations n'a été réalisée.",
            "Licences et provenance : Non vérifiées (aucun README/LICENSE).",
        ],
    },
    "datasets": datasets,
    "cross_dataset_arabic": cross_ds,
    "files": results,
}

out = os.path.join(OUTDIR, "ner_stats.json")
with open(out, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, ensure_ascii=False, indent=2)
print("\nECRIT", out)
print(f"Total lignes={all_rows:,} tokens={all_tokens:,} taille={all_size} Mo")
