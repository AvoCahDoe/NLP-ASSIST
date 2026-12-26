# -*- coding: utf-8 -*-
"""Comparaison des datasets d'embeddings.

Format UTF-8 BOM ; séparateur point-virgule.
"""

import csv, json, os

base = r"ANALYSIS/EMBEDDINGS"
csv_path = os.path.join(base, "COMPARAISON_EMBEDDINGS.json")  # temporary, will rename

with open(os.path.join(base, "output", "embedding_stats.json"), encoding="utf-8") as fh:
    d = json.load(fh)

comp = d["comparaison"]
scores = comp["scores"]
pond = comp["ponderation"]
rang = comp["rang"]
synth = d["synthese_globale"]

# Données métriques extraites du JSON synthèse
miracl_size = 39.969
wikimat_size = 212.602
sts17_size = 0.010

# Préparation des lignes CSV (listes, pas de dicts avec accents en clés)
rows = [
    # MIRACL
    ["MIRACL", "Triplets (anchor/positive/negative)", miracl_size, "7", synth["exemples_total"]["miracl_triplets"],
     "arabe, anglais", "7.0/10 - variables selon fichiers",
     "9.0", "7.0", "7.0", "8.0", "7.0", "Non vérifié",
     7.5, 8.0, 7.0, 7.0, 9.0, 7.5, "dataset principal"],
    # WikiMatrix
    ["WikiMatrix", "Paires parallèles English ↔ non_English", wikimat_size, "2", synth["exemples_total"]["wikimatrix_pairs"],
     "100 langues (arabe, français, allemand, etc.)", "6.5/10 - alignement variable",
     "4.0", "3.0", "9.0", "8.0", "7.0", "Non vérifié",
     6.5, 7.0, 8.0, 6.5, 4.0, 3.0, 6.5, "cross-lingual enrichment"],
    # STS17
    ["STS17", "Paires similarité sémantique 0-5", sts17_size, "4", synth["exemples_total"]["sts17_pairs"],
     "arabe, anglais, français (fichiers séparés)", "5.5/10 - benchmark de test",
     "2.0", "8.0", "5.0", "6.0", "9.0", "Non vérifié",
     5.5, 3.0, 5.0, 5.5, 2.0, 8.0, 5.5, "benchmark evaluation"],
]

cols = [
    "dataset", "type_de_donnees", "taille_mo", "fichiers", "exemples",
    "langues", "qualite_des_donnees", "adaptation_retrieval",
    "adaptation_similarite", "adaptation_cross_lingual",
    "deep_learning", "ressources", "licence", "note_type",
    "note_taille", "note_langues", "note_qualite",
    "note_adapt_retrieval", "note_adapt_similarite",
    "note_adapt_cross_lingual", "note_deep_learning",
    "note_finale", "statut",
]

with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
    w = csv.writer(fh, delimiter=";", quoting=csv.QUOTE_ALL)
    w.writerow(cols)
    for row in rows:
        w.writerow(row)

# Renommer en .csv
final_path = os.path.join(base, "COMPARAISON_EMBEDDINGS.csv")
os.rename(csv_path, final_path)
print("ECRIT", final_path)
