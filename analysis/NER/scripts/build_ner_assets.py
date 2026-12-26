# -*- coding: utf-8 -*-
"""Consolide STATISTIQUES_NER.json et COMPARAISON_NER.csv à partir de
output/ner_stats.json (résultats mesurés). Aucune statistique inventée :
tous les comptages proviennent du scan complet. Seules les notes /10 sont
des jugements explicites, avec justification."""

import os
import json
import csv
import collections

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)          # ANALYSIS/NER
OUT = os.path.join(ANALYSIS, "output")
SRC = os.path.join(OUT, "ner_stats.json")
DELIV = ANALYSIS

with open(SRC, encoding="utf-8") as fh:
    raw = json.load(fh)

DS = raw["datasets"]
FILES = raw["files"]


def cfg_totals(ds, cfg):
    return DS[ds][cfg]["totals"]


def project_union(ds):
    cov = collections.Counter()
    for cfg, v in DS[ds].items():
        for k, n in v["project_class_coverage"].items():
            cov[k] += n
    return dict(cov)


# ---------------------------------------------------------------- synthèse
tot_rows = raw["meta"]["lignes_total"]
tot_tokens = raw["meta"]["tokens_total"]
tot_size = raw["meta"]["taille_totale_mb"]
n_files = len(FILES)

per_config = []
for ds in DS:
    for cfg in DS[ds]:
        t = DS[ds][cfg]["totals"]
        spans = t["entity_spans"]
        n_spans = sum(spans.values())
        non_o = t["tokens"] - t.get("tag_token_counts", {}).get("O", 0)
        per_config.append({
            "dataset": ds,
            "config": cfg,
            "fichiers": sum(1 for f in FILES if f["dataset"] == ds and f["config"] == cfg),
            "lignes": t["rows"],
            "tokens": t["tokens"],
            "types_entites_utilises": len(spans),
            "types": sorted(spans),
            "spans_total": n_spans,
            "densite_spans_pour_100_tokens": round(100.0 * n_spans / t["tokens"], 2),
            "tokens_non_O_pct": round(100.0 * non_o / t["tokens"], 2),
            "spans_par_type": dict(sorted(spans.items(), key=lambda kv: -kv[1])),
            "couverture_projet": DS[ds][cfg]["project_class_coverage"],
        })

# ---------------------------------------------------------------- notes /10
# Poids explicites (somme = 1.00)
WEIGHTS = {
    "langues": 0.10,
    "taille": 0.10,
    "exemples": 0.05,
    "classes": 0.15,
    "qualite": 0.20,
    "splits": 0.10,
    "compat_dl": 0.10,
    "adaptation_pdf": 0.15,
    "facilite": 0.05,
}

SCORES = {
    "ANERCorp": {
        "langues": (3, "Arabe uniquement ; aucune couverture français/anglais."),
        "taille": (3, "25 008 tokens, 0,167 Mo : le plus petit corpus."),
        "exemples": (4, "25 008 tokens au niveau token, sans séquences/phrases identifiables."),
        "classes": (3, "4 types (PERS/LOC/ORG/MISC) ; aucune DATE/TIME/MONEY/PERCENT/QUANTITY."),
        "qualite": (7, "0 null, 0 label invalide, 0 token vide ; mais 74 I- orphelins (0,3 %) et pas de frontières de phrases."),
        "splits": (2, "Un seul fichier 'test' ; ni train ni validation."),
        "compat_dl": (6, "CRF/Bi-LSTM possibles après reconstruction des phrases ; format token-level moins direct pour BERT."),
        "adaptation_pdf": (6, "Prose journalistique arabe réelle, proche d'un document ; mais couverture de classes insuffisante pour le PDF."),
        "facilite": (6, "Fichier unique très simple, mais nécessite un prétraitement de segmentation."),
    },
    "WikiANN": {
        "langues": (3, "Configuration arabe uniquement dans le dossier ; aucun français/anglais."),
        "taille": (6, "257 822 tokens, 1,231 Mo : volume correct."),
        "exemples": (8, "40 000 séquences courtes (20k/10k/10k) : beaucoup d'exemples."),
        "classes": (2, "3 types seulement (PER/ORG/LOC) ; aucun MISC/DATE/MONEY/QUANTITY."),
        "qualite": (4, "0 BIO invalide et spans cohérents, MAIS 2 295 doublons train, 1 387 fuites train∩val, 1 454 train∩test, 911 val∩test."),
        "splits": (8, "Train/validation/test présents et équilibrés."),
        "compat_dl": (9, "Format Hugging Face natif, labels standard, conversion immédiate."),
        "adaptation_pdf": (3, "Phrases-titres Wikipédia très courtes (~6,4 tokens) ; peu représentatif de documents PDF."),
        "facilite": (9, "Prêt à l'emploi, aucune ambiguïté de configuration."),
    },
    "OpenNER 1.0": {
        "langues": (7, "Arabe + anglais (+ roumain hors langues cibles) ; pas de français."),
        "taille": (7, "823 796 tokens au total, dont 328 678 en arabe+anglais ; le plus gros volume utile."),
        "exemples": (7, "19 264 séquences arabe+anglais (ar 2 643, en 16 621) ; roumain 11 000 en sus."),
        "classes": (5, "Schéma riche (115 labels) mais ar n'utilise que 4 types (PER/LOC/ORG/MISC) et en 3 (PER/ORG/LOC) ; DATE/MONEY/QUANTITY seulement en roumain."),
        "qualite": (8, "0 BIO invalide, 0 null, 0 token vide ; doublons faibles (ar 9, en 1 036) ; texte journalistique réaliste."),
        "splits": (8, "ar et en ont train/dev/test ; roumain sans dev."),
        "compat_dl": (9, "Format HF listes tokens/ner_tags, labels ClassLabel, conversion directe."),
        "adaptation_pdf": (8, "Prose journalistique au niveau phrase, proche de documents réels ; MISC utile en arabe."),
        "facilite": (6, "3 configurations dans un même dossier avec suffixes de fichiers ambigus ; identification par langue nécessaire."),
    },
}

comparison = []
for ds in ("OpenNER 1.0", "WikiANN", "ANERCorp"):
    row = {"dataset": ds}
    total = 0.0
    for crit, w in WEIGHTS.items():
        sc, just = SCORES[ds][crit]
        row["note_" + crit] = sc
        row["just_" + crit] = just
        total += w * sc
    row["note_finale"] = round(total, 2)
    comparison.append(row)

comparison.sort(key=lambda r: -r["note_finale"])
for i, r in enumerate(comparison, 1):
    r["rang"] = i

# ---------------------------------------------------------------- agrégats dataset
def ds_summary(ds):
    cfgs = {}
    files = 0
    rows = tokens = 0
    spans = collections.Counter()
    for cfg, v in DS[ds].items():
        cfgs[cfg] = {
            "fichiers": sum(1 for f in FILES if f["dataset"] == ds and f["config"] == cfg),
            "lignes": v["totals"]["rows"],
            "tokens": v["totals"]["tokens"],
            "types_entites_utilises": len(v["totals"]["entity_spans"]),
            "spans_total": sum(v["totals"]["entity_spans"].values()),
            "couverture_projet": v["project_class_coverage"],
            "cross_split": v["cross_split"],
        }
        files += cfgs[cfg]["fichiers"]
        rows += cfgs[cfg]["lignes"]
        tokens += cfgs[cfg]["tokens"]
        spans.update(v["totals"]["entity_spans"])
    return {
        "fichiers": files,
        "lignes": rows,
        "tokens": tokens,
        "configurations": cfgs,
        "spans_par_type_toutes_configs": dict(sorted(spans.items(), key=lambda kv: -kv[1])),
        "couverture_projet_union": project_union(ds),
    }

datasets_summary = {ds: ds_summary(ds) for ds in DS}

# ---------------------------------------------------------------- problèmes
problems = {
    "ANERCorp": [
        "74 labels I- orphelins (0,3 % des tokens) : I- sans B- de même type précédent.",
        "Aucune frontière de phrase : doublons et nombre de phrases non mesurables (961 tokens '.' comme estimation).",
        "Un seul split ('test') : impossible d'entraîner proprement sans découpage manuel.",
        "Pas de DATE/TIME/MONEY/PERCENT/QUANTITY ; les montants/dates du PDF ne sont pas couverts.",
    ],
    "OpenNER 1.0": [
        "Configurations non nommées dans les métadonnées : identifiées par la langue (ar/en/ro), nom officiel Non vérifié.",
        "arabe : MISC dominant (2 511 spans) ; DATE/MONEY/QUANTITY = 0 dans cette configuration.",
        "anglais : seulement 3 types (PER/ORG/LOC), pas de MISC ni de classes numériques.",
        "roumain : pas de split dev ; hors langues cibles du projet.",
        "Doublons et chevauchements inter-splits modérés (en : 39/53/29 ; ar : 1 phrase train∩dev).",
    ],
    "WikiANN": [
        "Fuite inter-splits majeure : 1 387 train∩val, 1 454 train∩test, 911 val∩test (phrases normalisées).",
        "Doublons internes importants : 2 295 train, 681 validation, 706 test.",
        "Phrases-titres très courtes (~6,4 tokens) : faible ressemblance avec des documents PDF.",
        "3 classes seulement (PER/ORG/LOC) ; pas de MISC/DATE/MONEY.",
        "Caractères persans résiduels (8/4/1) et quelques chiffres arabes.",
    ],
    "Global": [
        "Aucun dataset français NER présent dans DATASETS/NER.",
        "Aucun dataset ne couvre simultanément DATE, TIME, MONEY, PERCENT, QUANTITY en arabe ou en anglais.",
        "Licences et provenance Non vérifiées (aucun README/LICENSE dans les dossiers).",
        "Aucune évaluation humaine de la qualité des annotations n'a été réalisée.",
    ],
}

top3 = [
    {
        "rang": 1,
        "dataset": "OpenNER 1.0",
        "note": next(r["note_finale"] for r in comparison if r["dataset"] == "OpenNER 1.0"),
        "role": "Dataset principal (arabe + anglais)",
        "raisons": [
            "Seul dataset couvrant deux langues cibles avec train/dev/test.",
            "Texte journalistique proche de documents réels, adaptation PDF correcte.",
            "Format Hugging Face natif, 0 BIO invalide.",
            "Volume utile élevé (328 678 tokens ar+en).",
        ],
    },
    {
        "rang": 2,
        "dataset": "WikiANN",
        "note": next(r["note_finale"] for r in comparison if r["dataset"] == "WikiANN"),
        "role": "Candidat de réserve (test externe arabe)",
        "raisons": [
            "Volume et format excellents, mais fuite inter-splits et phrases trop courtes.",
            "Utilisable uniquement après déduplication stricte, comme jeu de test externe.",
        ],
    },
    {
        "rang": 3,
        "dataset": "ANERCorp",
        "note": next(r["note_finale"] for r in comparison if r["dataset"] == "ANERCorp"),
        "role": "Benchmark arabe complémentaire",
        "raisons": [
            "Annotations arabes propres et prose réelle, mais un seul split et 4 classes.",
            "Utile comme test/validation arabe, pas comme corpus d'entraînement principal.",
        ],
    },
]

payload = {
    "meta": {
        "projet": "PDF NLP Assistant — Intelligent PDF Processing Platform",
        "objet": "Statistiques consolidées de l'analyse NER (lecture seule)",
        "dossier_source": "DATASETS/NER",
        "fichier_source_detail": "ANALYSIS/NER/output/ner_stats.json",
        "regle": "Aucun entraînement, aucune modification/suppression, aucun téléchargement.",
        "outils": "Python 3.12.10, pyarrow 26.0.1, numpy",
        "date_analyse": "2026-12-11",
        "conventions": raw["meta"]["conventions"],
        "limites": raw["meta"]["limites"],
    },
    "synthese_globale": {
        "datasets": len(DS),
        "configurations": sum(len(v) for v in DS.values()),
        "fichiers_parquet": n_files,
        "lignes_sequences_total": tot_rows,
        "tokens_total": tot_tokens,
        "taille_totale_mo": tot_size,
        "langues_presentes": ["arabe", "anglais", "roumain"],
        "langues_cibles_couvertes": ["arabe", "anglais"],
        "langue_cible_absente": "français",
    },
    "par_configuration": per_config,
    "datasets": datasets_summary,
    "comparaison": {
        "ponderation": WEIGHTS,
        "scores": comparison,
        "top3": top3,
    },
    "problemes": problems,
    "recommandation": {
        "meilleur_arabe": "OpenNER 1.0 (configuration arabe)",
        "meilleur_francais": "Aucun dataset présent — Non vérifié",
        "meilleur_anglais": "OpenNER 1.0 (configuration anglaise)",
        "meilleur_global": "OpenNER 1.0",
        "plus_adapte_pdf": "OpenNER 1.0 (arabe + anglais)",
        "dataset_principal": "OpenNER 1.0",
        "candidats_retenus": ["OpenNER 1.0", "WikiANN", "ANERCorp"],
        "a_ecarter_pour_entrainement": [
            {"dataset": "WikiANN", "raison": "Fuite inter-splits majeure et phrases-titres trop courtes ; à réserver à un test externe après déduplication."},
            {"dataset": "OpenNER 1.0 (config roumaine)", "raison": "Hors langues cibles et sans split dev."},
        ],
        "a_conserver_comme_complement": [
            {"dataset": "ANERCorp", "raison": "Benchmark/test arabe de haute précision, mais sans train."},
        ],
    },
}

json_path = os.path.join(DELIV, "STATISTIQUES_NER.json")
with open(json_path, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, ensure_ascii=False, indent=2)

# ---------------------------------------------------------------- CSV
csv_path = os.path.join(DELIV, "COMPARAISON_NER.csv")
cols = [
    "rang", "dataset", "langues", "taille_mo", "fichiers", "exemples", "tokens",
    "nb_classes_entites", "nb_classes_projet_couvertes",
    "qualite_annotations", "train_val_test", "compatibilite_dl",
    "adaptation_pdf", "facilite_utilisation",
    "note_langues", "note_taille", "note_exemples", "note_classes",
    "note_qualite", "note_splits", "note_compat_dl", "note_adaptation_pdf",
    "note_facilite", "note_finale", "statut",
]

meta_rows = {
    "ANERCorp": dict(
        langues="arabe",
        taille_mo=round(sum(f["size_mb"] for f in FILES if f["dataset"] == "ANERCorp"), 3),
        fichiers=1,
        exemples="25 008 tokens (token-level, pas de sequences)",
        tokens=25008,
        nb_classes_entites=4,
        nb_classes_projet_couvertes="PERSON;ORG;LOC",
        qualite_annotations="0 null; 0 invalide; 74 I- orphelins (0,3%); pas de frontieres de phrases",
        train_val_test="test uniquement",
        compatibilite_dl="CRF/Bi-LSTM: oui (apres segmentation); BERT: possible avec pretraitement",
        adaptation_pdf="moyenne (prose arabe reelle, classes insuffisantes)",
        facilite_utilisation="moyenne (token-level, 1 fichier)",
        statut="candidat retenu (benchmark arabe)",
    ),
    "WikiANN": dict(
        langues="arabe",
        taille_mo=round(sum(f["size_mb"] for f in FILES if f["dataset"] == "WikiANN"), 3),
        fichiers=3,
        exemples=40000,
        tokens=257822,
        nb_classes_entites=3,
        nb_classes_projet_couvertes="PERSON;ORG;LOC",
        qualite_annotations="0 BIO invalide; spans coherents; MAIS 2295 doublons train et fuite 1387/1454/911",
        train_val_test="train / validation / test",
        compatibilite_dl="optimale (format HF natif)",
        adaptation_pdf="faible (phrases-titres Wikipedia ~6,4 tokens)",
        facilite_utilisation="elevee",
        statut="candidat retenu (test externe apres dedup)",
    ),
    "OpenNER 1.0": dict(
        langues="arabe; anglais; roumain",
        taille_mo=round(sum(f["size_mb"] for f in FILES if f["dataset"] == "OpenNER 1.0"), 3),
        fichiers=8,
        exemples=19264,
        tokens=328678,
        nb_classes_entites="ar:4; en:3; ro:15",
        nb_classes_projet_couvertes="PERSON;ORG;LOC (ar,en); +DATE;MONEY;QUANTITY (ro seulement)",
        qualite_annotations="0 BIO invalide; 0 null; doublons faibles (ar 9; en 1036)",
        train_val_test="ar: train/dev/test; en: train/dev/test; ro: train/test (sans dev)",
        compatibilite_dl="optimale (format HF listes)",
        adaptation_pdf="elevee (prose journalistique, niveau phrase)",
        facilite_utilisation="moyenne (3 configurations ambiguës a identifier par langue)",
        statut="dataset principal",
    ),
}

with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, delimiter=",", quoting=csv.QUOTE_ALL)
    w.writeheader()
    for r in comparison:
        m = meta_rows[r["dataset"]]
        rec = {
            "rang": r["rang"],
            "dataset": r["dataset"],
            "langues": m["langues"],
            "taille_mo": m["taille_mo"],
            "fichiers": m["fichiers"],
            "exemples": m["exemples"],
            "tokens": m["tokens"],
            "nb_classes_entites": m["nb_classes_entites"],
            "nb_classes_projet_couvertes": m["nb_classes_projet_couvertes"],
            "qualite_annotations": m["qualite_annotations"],
            "train_val_test": m["train_val_test"],
            "compatibilite_dl": m["compatibilite_dl"],
            "adaptation_pdf": m["adaptation_pdf"],
            "facilite_utilisation": m["facilite_utilisation"],
            "note_finale": r["note_finale"],
            "statut": m["statut"],
        }
        for crit in WEIGHTS:
            rec["note_" + crit] = r["note_" + crit]
        w.writerow(rec)

print("ECRIT", json_path)
print("ECRIT", csv_path)
print("Notes finales:", [(r["dataset"], r["note_finale"]) for r in comparison])
