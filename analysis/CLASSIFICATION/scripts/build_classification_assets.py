# -*- coding: utf-8 -*-
"""Consolide STATISTIQUES_CLASSIFICATION.json et COMPARAISON_CLASSIFICATION.csv
à partir de output/classification_stats.json (mesures réelles).
Seules les notes /10 sont des jugements explicites, justifiés."""

import os
import json
import csv
import collections

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
OUT = os.path.join(ANALYSIS, "output")
SRC = os.path.join(OUT, "classification_stats.json")

with open(SRC, encoding="utf-8") as fh:
    raw = json.load(fh)

AN = raw["datasets_stats"]["Arabic News Classification"]
ML = raw["datasets_stats"]["Multilingual Document Classification"]
SW = raw["datasets_stats"]["Silent Witness"]

# ---------------------------------------------------------------- dérivés
# Silent Witness : agrégation train+test des labels (multi-label)
sw_labels = collections.Counter()
for s in ("train", "test"):
    for k, v in SW["splits"][s]["label_counts"].items():
        sw_labels[k] += v
sw_label_prev = {
    k: {"count": v, "prevalence_pct": round(100 * v / SW["rows_total"], 2)}
    for k, v in sw_labels.most_common()
}
sw_total_label_instances = sum(sw_labels.values())

# ratios de déséquilibre
def ratio(counter):
    vals = [v for v in counter.values() if v > 0]
    return round(max(vals) / min(vals), 2) if vals else None

ml_domain = {k: v["count"] for k, v in ML["label_distributions"]["nvidia_domain"].items() if k != "__null__"}
ml_dt1 = {k: v["count"] for k, v in ML["label_distributions"]["doc_type_v1_primary"].items() if k != "__null__"}
ml_dt2 = {k: v["count"] for k, v in ML["label_distributions"]["doc_type_v2_primary"].items() if k != "__null__"}
ml_bloom = {k: v["count"] for k, v in ML["label_distributions"]["bloom_cognitive_primary"].items() if k != "__null__"}

imbalance = {
    "Arabic News Classification": {
        "ratio_max_min": ratio({k: v["count"] for k, v in AN["classes"].items()}),
        "interpretation": "Parfaitement équilibré (7 000 par classe).",
    },
    "Multilingual Document Classification": {
        "nvidia_domain_ratio": ratio(ml_domain),
        "doc_type_v1_ratio": ratio(ml_dt1),
        "doc_type_v2_ratio": ratio(ml_dt2),
        "bloom_cognitive_ratio": ratio(ml_bloom),
        "interpretation": "Déséquilibre fort sur les labels (domaine 40x, type de document jusqu'à 49 134:1) ; langues parfaitement équilibrées (1 000 chacune).",
    },
    "Silent Witness": {
        "multi_label": True,
        "max_label": sw_labels.most_common(1)[0],
        "min_label": sw_labels.most_common()[-1],
        "prevalence_ratio": round(sw_labels.most_common(1)[0][1] / sw_labels.most_common()[-1][1], 2),
        "mean_labels_per_passage": round(sw_total_label_instances / SW["rows_total"], 3),
        "interpretation": "Multi-label déséquilibré : DISCRIMINATION 83,4 % des passages vs ENVIRONMENTAL_RIGHTS 4,1 %.",
    },
}

# ---------------------------------------------------------------- scores /10
WEIGHTS = {
    "langues": 0.12,
    "adaptation_pdf": 0.15,
    "qualite_labels": 0.14,
    "qualite_textes": 0.10,
    "classes": 0.10,
    "taille": 0.07,
    "equilibre": 0.06,
    "longueur": 0.06,
    "splits": 0.07,
    "leakage": 0.08,
    "compat_ml": 0.03,
    "compat_dl": 0.02,
}

SCORES = {
    "Multilingual Document Classification": {
        "langues": (8, "100 langues, dont 4 000 textes arabes (arb/ary/arz/ars) et 1 000 français ; AUCUN anglais natif (seulement traduction automatique)."),
        "adaptation_pdf": (7, "Documents longs (moyenne 195 mots, max 24 527) et labels de type de document (Legal, Government, Academic/Research, News, Reference) ; mais pas de facture/contrat/formulaire et labels peu fiables."),
        "qualite_labels": (4, "Labels issus d'un pipeline automatique (nvidia_domain, bloom_*, fdc_*, reasoning_depth, technical_correctness) ; aucune preuve d'annotation humaine ; Non vérifié."),
        "qualite_textes": (7, "Texte web réel ; 2,1 % de lignes à caractères répétés, 81 U+FFFD, 323 balises HTML, 7 308 URL ; globalement exploitable."),
        "classes": (7, "26 domaines + 17 types de document v1 + 25 types v2 + taxonomies Bloom/éducation ; riche mais pas de facture/contrat/formulaire."),
        "taille": (9, "100 000 exemples, 212,6 Mo : le plus volumineux."),
        "equilibre": (4, "Domaine de 12,9 % à 0,52 % (ratio 40x) ; type de document 49,1 % vs 1 exemple ; langues équilibrées (1 000/langue)."),
        "longueur": (9, "Moyenne 195 mots, p95 483, max 24 527 : échelle documentaire."),
        "splits": (1, "Aucun split fourni (un seul fichier)."),
        "leakage": (6, "0 doublon (id, original, translated) ; mais aucun split officiel et paires original/traduit parallèles à ne pas séparer entre train et test."),
        "compat_ml": (9, "TF-IDF + Naive Bayes/LogReg/SVM/RF direct."),
        "compat_dl": (9, "BERT/XLM-R/mBERT ; multi-tâche (têtes séparées) ; troncature nécessaire au-delà de 512 mots."),
    },
    "Arabic News Classification": {
        "langues": (3, "Arabe uniquement ; aucun français ni anglais."),
        "adaptation_pdf": (5, "Articles de presse arabes (moyenne 279 mots) ; utile pour la thématique, inadapté au type de document administratif."),
        "qualite_labels": (7, "4 catégories propres et équilibrées, 0 doublon inter-catégories ; méthode d'annotation Non vérifiée (probablement rubriques éditoriales)."),
        "qualite_textes": (8, "0 null, 0 vide, 80,1 % de caractères arabes, 0 ligne non-arabe, 0,89 % de lignes à caractères répétés, 7 balises HTML."),
        "classes": (4, "4 thèmes seulement (politique, économie, santé, sport) ; aucun type de document ni domaine."),
        "taille": (7, "28 000 exemples, 40,0 Mo."),
        "equilibre": (10, "Exactement 7 000 par classe (25 % chacune)."),
        "longueur": (8, "Moyenne 279 mots, médiane 236, max 3 700 : échelle article."),
        "splits": (1, "Aucun split fourni (un seul fichier)."),
        "leakage": (6, "0 doublon partagé entre catégories ; mais 41 doublons exacts / 89 normalisés imposent une déduplication avant split."),
        "compat_ml": (9, "TF-IDF + modèles linéaires très efficaces sur ce volume."),
        "compat_dl": (9, "AraBERT/mBERT/XLM-R ; texte déjà propre."),
    },
    "Silent Witness": {
        "langues": (7, "Arabe (435), français (497) et anglais (469) natifs dans un même corpus."),
        "adaptation_pdf": (6, "Passages issus de PDF de rapports (OHCHR/Amnesty/FIDH/HRW), longueur 35–1 219 mots ; mais tâche = violations des droits humains, pas type/domaine de document."),
        "qualite_labels": (6, "Multi-label cohérent (11 classes), confidence=high, synthetic=False ; méthode d'annotation Non vérifiée."),
        "qualite_textes": (4, "52,6 % des passages contiennent 5+ caractères répétés (bruit OCR), 391 caractères de contrôle, texte arabe visiblement dégradé."),
        "classes": (2, "11 catégories de violations, sans lien avec la taxonomie documentaire/thématique du projet."),
        "taille": (2, "1 401 passages, 3,8 Mo : le plus petit."),
        "equilibre": (5, "Multi-label déséquilibré (83,4 % vs 4,1 %) ; 4,09 labels par passage en moyenne."),
        "longueur": (7, "Moyenne 297 mots, p50 277, max 1 219 : échelle passage/page."),
        "splits": (6, "Train/test fournis, pas de validation."),
        "leakage": (1, "Fuite documentaire majeure : 22/22 documents du test sont aussi dans le train (100 %)."),
        "compat_ml": (8, "TF-IDF + One-vs-Rest / multi-label."),
        "compat_dl": (8, "BERT/XLM-R + sigmoïde/BCE ; petit corpus, risque de sur-apprentissage."),
    },
}

comparison = []
for ds in ["Multilingual Document Classification", "Arabic News Classification", "Silent Witness"]:
    row = {"dataset": ds, "notes": {}, "justifications": {}}
    total = 0.0
    for crit, w in WEIGHTS.items():
        sc, just = SCORES[ds][crit]
        row["notes"][crit] = sc
        row["justifications"][crit] = just
        total += w * sc
    row["note_finale"] = round(total, 2)
    comparison.append(row)
comparison.sort(key=lambda r: -r["note_finale"])
for i, r in enumerate(comparison, 1):
    r["rang"] = i

# ---------------------------------------------------------------- problèmes
problems = {
    "Arabic News Classification": [
        "Aucun split Train/Validation/Test fourni.",
        "41 doublons exacts de contenu et 89 doublons normalisés (à retirer avant split).",
        "7 balises HTML et 373 URL résiduelles ; 18 431 contenus avec sauts de ligne.",
        "Classification thématique uniquement : aucun type de document (facture, contrat, formulaire, rapport).",
        "Langue arabe uniquement ; méthode d'annotation Non vérifiée.",
    ],
    "Multilingual Document Classification": [
        "Aucun anglais natif : la colonne 'translated' est une traduction automatique ; aucune source eng_*.",
        "Labels très probablement générés automatiquement (pipeline), non validés humainement : Non vérifié.",
        "Aucun split fourni ; déséquilibre fort des labels (domaine 40x, type 49 134:1).",
        "Pas de classes facture / contrat / formulaire ; type de document limité (Legal, Government, Academic/Research, News, Reference...).",
        "Bruit résiduel : 81 U+FFFD, 323 balises HTML, 7 308 URL, 2,1 % de lignes à caractères répétés.",
        "4 163 textes > 512 mots et 389 > 1 024 mots : troncature/chunking nécessaire.",
    ],
    "Silent Witness": [
        "Fuite documentaire majeure : 22/22 documents de test présents dans le train (100 %).",
        "52,6 % des passages ont 5+ caractères répétés (bruit OCR), surtout en arabe.",
        "Pas de split validation.",
        "1 401 passages seulement, 11 labels de violations sans lien avec le projet.",
        "Méthode d'annotation Non vérifiée malgré confidence=high et synthetic=False.",
    ],
    "Global": [
        "Aucun dataset dédié à la classification de documents administratifs (facture, contrat, formulaire, décision).",
        "Aucun dataset anglais natif de classification documentaire/thématique.",
        "Aucun README/LICENSE : licences et provenance Non vérifiées pour les 3 datasets.",
        "Aucune validation humaine des labels n'a été réalisée.",
        "Deux datasets sur trois n'ont aucun split officiel.",
    ],
}

# ---------------------------------------------------------------- recommandations
top3 = [
    {
        "rang": r["rang"], "dataset": r["dataset"], "note": r["note_finale"],
        "role": {
            "Multilingual Document Classification": "Dataset principal (type de document + domaine, multilingue)",
            "Arabic News Classification": "Référence thématique arabe (4 classes, équilibré)",
            "Silent Witness": "Complément multi-label ar/fr/en (violations), après correction de la fuite",
        }[r["dataset"]],
    }
    for r in comparison
]

recommandations = {
    "classification_documents_pdf": "Multilingual Document Classification (doc_type_v1/v2) — seul dataset avec des labels de type de document, mais sans facture/contrat/formulaire et avec labels auto.",
    "classification_thematique": "Multilingual Document Classification (26 domaines, multilingue) ; pour l'arabe seul, Arabic News Classification (4 thèmes, équilibré, propre).",
    "meilleur_arabe": "Arabic News Classification pour la thématique (28 000 exemples, équilibré, propre) ; Multilingual (arb_Arab, 1 000) pour le type de document.",
    "meilleur_francais": "Multilingual Document Classification (fra_Latn, 1 000 exemples, seul dataset français avec labels de type/domaine) ; Silent Witness fr (497) mais labels de violations.",
    "meilleur_anglais": "Aucun dataset anglais natif dédié. Options : Silent Witness en (469, natif mais violations) ou Multilingual via 'translated' (traduction automatique).",
    "meilleur_multilingue": "Multilingual Document Classification (100 langues, 1 000 chacune) ; pour ar/fr/en natifs : Silent Witness (mais tâche étroite).",
    "projet_etudiant_ressources_limitees": "Arabic News Classification (28 000 exemples, 40 Mo, 4 classes, TF-IDF/SVM sans GPU) ; Silent Witness (1 401, trilingue, très léger) pour un test multilingue rapide après correction de la fuite.",
    "dataset_principal": "Multilingual Document Classification (couverture type de document + domaine + multilingue), avec Arabic News en référence thématique arabe.",
    "classement": [r["dataset"] for r in comparison],
    "a_ecarter": [
        {"dataset": "Silent Witness (comme dataset principal)", "raison": "Fuite documentaire 100 %, tâche violations hors périmètre, bruit OCR, 1 401 exemples."},
    ],
    "a_conserver": [
        {"dataset": "Arabic News Classification", "raison": "Référence thématique arabe propre et équilibrée."},
        {"dataset": "Silent Witness", "raison": "Complément multi-label ar/fr/en après re-split par document."},
    ],
}

licences = {
    "Arabic News Classification": {
        "licence": "Non vérifié",
        "source_originale": "Non vérifié (export Hugging Face détecté dans les métadonnées Parquet)",
        "methode_collecte": "Non vérifié (probablement scraping de sites d'actualité arabes)",
        "methode_annotation": "Non vérifié (probablement rubriques éditoriales)",
        "usage_academique": "Non vérifié",
    },
    "Multilingual Document Classification": {
        "licence": "Non vérifié",
        "source_originale": "Non vérifié (métadonnées 'nvidia_domain' suggèrent une taxonomie NVIDIA)",
        "methode_collecte": "Non vérifié",
        "methode_annotation": "Très probablement automatique (pipeline de métadonnées) ; Non vérifié",
        "usage_academique": "Non vérifié",
    },
    "Silent Witness": {
        "licence": "Non vérifié",
        "source_originale": "Documents OHCHR, Amnesty International, FIDH, Human Rights Watch (champ source_org)",
        "methode_collecte": "Extraction de passages depuis des PDF (page_image) ; Non vérifié",
        "methode_annotation": "Non vérifié (confidence=high, synthetic=False fournis)",
        "usage_academique": "Non vérifié",
    },
}

payload = {
    "meta": raw["meta"],
    "synthese_globale": {
        **raw["synthese_globale"],
        "classes": {
            "Arabic News Classification": "4 (mono-étiquette multiclasses)",
            "Multilingual Document Classification": "26 domaines ; 17 types doc v1 ; 25 types doc v2 ; 6 Bloom ; 4 connaissances ; 5 niveaux éducatifs",
            "Silent Witness": "11 (multi-label)",
        },
        "langues_reelles": {
            "arabe": {"Arabic News": 28000, "Multilingual (arb+ary+arz+ars)": 4000, "Silent Witness ar": 435},
            "français": {"Multilingual fra_Latn": 1000, "Silent Witness fr": 497},
            "anglais": {"Silent Witness en": 469, "Multilingual translated (MT)": 100000, "Multilingual eng source": 0},
        },
    },
    "datasets": {
        "Arabic News Classification": {**AN, "deséquilibre": imbalance["Arabic News Classification"]},
        "Multilingual Document Classification": {**ML, "deséquilibre": imbalance["Multilingual Document Classification"]},
        "Silent Witness": {**SW, "labels_agreges": sw_label_prev, "deséquilibre": imbalance["Silent Witness"]},
    },
    "comparaison": {
        "ponderation": WEIGHTS,
        "scores": comparison,
        "top3": top3,
    },
    "problemes": problems,
    "recommandations": recommandations,
    "licences": licences,
}

json_path = os.path.join(ANALYSIS, "STATISTIQUES_CLASSIFICATION.json")
with open(json_path, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, ensure_ascii=False, indent=2)

# ---------------------------------------------------------------- CSV (; + BOM)
csv_path = os.path.join(ANALYSIS, "COMPARAISON_CLASSIFICATION.csv")
cols = [
    "rang", "dataset", "taille_mo", "fichiers", "exemples", "langues",
    "type_classification", "nb_classes", "qualite_textes", "qualite_labels",
    "equilibre", "longueur", "splits", "risque_leakage",
    "compat_ml", "compat_dl", "adaptation_pdf",
    "note_langues", "note_adaptation_pdf", "note_qualite_labels", "note_qualite_textes",
    "note_classes", "note_taille", "note_equilibre", "note_longueur",
    "note_splits", "note_leakage", "note_compat_ml", "note_compat_dl",
    "note_finale", "statut",
]

meta_rows = {
    "Arabic News Classification": dict(
        taille_mo=AN["size_mb"], fichiers=1, exemples=AN["rows"], langues="arabe",
        type_classification="multiclasses mono-etiquette",
        nb_classes="4 (politique; economie; sante; sport)",
        qualite_textes="bonne (0 null, 80% arabe, 0,89% bruit)",
        qualite_labels="bonne mais methode Non verifiee (4 classes equilibrees)",
        equilibre="parfait (25% par classe)",
        longueur="279 mots moyens (max 3700)",
        splits="aucun",
        risque_leakage="moyen (0 inter-categories; 41/89 doublons internes)",
        compat_ml="excellente (TF-IDF + lineaires)",
        compat_dl="excellente (AraBERT/mBERT/XLM-R)",
        adaptation_pdf="moyenne (thematique arabe, pas de type de document)",
        statut="reference thematique arabe",
    ),
    "Multilingual Document Classification": dict(
        taille_mo=ML["size_mb"], fichiers=1, exemples=ML["rows"], langues="100 langues (dont ar, fr; pas d'anglais natif)",
        type_classification="multi-tache (domaine + type de document + taxonomies)",
        nb_classes="26 domaines; 17 types doc v1; 25 types doc v2; 6 Bloom; 4 connaissances; 5 niveaux",
        qualite_textes="moyenne (2,1% bruit, 81 U+FFFD, 323 HTML, 7308 URL)",
        qualite_labels="faible/incertaine (pipeline automatique, Non verifie)",
        equilibre="faible (domaine 40x; type 49134:1); langues equilibrees",
        longueur="195 mots moyens (max 24527)",
        splits="aucun",
        risque_leakage="faible en doublons (0) mais splits a creer + paires MT paralleles",
        compat_ml="excellente",
        compat_dl="excellente (multi-tache, troncature necessaire)",
        adaptation_pdf="bonne (documents longs, types de document; sans facture/contrat/formulaire)",
        statut="dataset principal",
    ),
    "Silent Witness": dict(
        taille_mo=SW["size_mb"], fichiers=2, exemples=SW["rows_total"], langues="arabe; francais; anglais",
        type_classification="multi-label",
        nb_classes="11 (violations des droits humains)",
        qualite_textes="faible (52,6% bruit OCR, 391 caracteres de controle)",
        qualite_labels="moyenne mais methode Non verifiee",
        equilibre="multi-label desequilibre (83,4% vs 4,1%)",
        longueur="297 mots moyens (max 1219)",
        splits="train/test (sans validation)",
        risque_leakage="tres eleve (22/22 docs de test dans le train)",
        compat_ml="bonne (One-vs-Rest)",
        compat_dl="bonne (sigmoide/BCE, petit corpus)",
        adaptation_pdf="moyenne (passages PDF reels mais tache violations)",
        statut="complement multi-label apres correction fuite",
    ),
}

with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, delimiter=";", quoting=csv.QUOTE_ALL)
    w.writeheader()
    for r in comparison:
        m = meta_rows[r["dataset"]]
        rec = {"rang": r["rang"], "dataset": r["dataset"],
               "note_finale": r["note_finale"], "statut": m["statut"]}
        for k in ["taille_mo", "fichiers", "exemples", "langues", "type_classification",
                  "nb_classes", "qualite_textes", "qualite_labels", "equilibre",
                  "longueur", "splits", "risque_leakage", "compat_ml", "compat_dl",
                  "adaptation_pdf"]:
            rec[k] = m[k]
        for crit in WEIGHTS:
            rec["note_" + crit] = r["notes"][crit]
        w.writerow(rec)

print("ECRIT", json_path)
print("ECRIT", csv_path)
print("Scores:", [(r["dataset"], r["note_finale"]) for r in comparison])
print("Poids somme:", round(sum(WEIGHTS.values()), 4))
