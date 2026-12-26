# -*- coding: utf-8 -*-
"""Fusionne les résultats des trois datasets et génère :
- STATISTIQUES_TRANSLATION.json
- COMPARAISON_TRANSLATION.csv
Aucune donnée source n'est lue ici : uniquement les JSON produits par les scripts d'analyse."""

import os
import json
import csv
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.dirname(HERE)
OUTPUT = os.path.join(OUTDIR, "output")

with open(os.path.join(OUTPUT, "flores.json"), encoding="utf-8") as fh:
    flores = json.load(fh)
with open(os.path.join(OUTPUT, "multiun.json"), encoding="utf-8") as fh:
    multiun = json.load(fh)
with open(os.path.join(OUTPUT, "tatoeba.json"), encoding="utf-8") as fh:
    tatoeba = json.load(fh)

# ---------------------------------------------------------------- agrégats
total_rows = flores["rows_total"] + multiun["rows_total"] + tatoeba["rows_total"]
total_size = sum(f["size_mb"] for f in flores["files"] + multiun["files"] + tatoeba["files"])
total_files = len(flores["files"]) + len(multiun["files"]) + len(tatoeba["files"])

mu_en = multiun["files"][0]
mu_fr = multiun["files"][1]

# ---------------------------------------------------------------- notes /10
# Pondération explicite (somme = 1.00)
WEIGHTS = {
    "volume": 0.15,
    "couverture_ar_fr": 0.20,
    "couverture_ar_en": 0.15,
    "qualite": 0.20,
    "diversite": 0.10,
    "splits": 0.05,
    "facilite": 0.05,
    "adaptation_projet": 0.10,
}

SCORES = {
    "MultiUN": {
        "volume": 9.5, "couverture_ar_fr": 9.0, "couverture_ar_en": 9.0,
        "qualite": 7.0, "diversite": 3.5, "splits": 4.0, "facilite": 5.0,
        "adaptation_projet": 9.0,
    },
    "FLORES-200": {
        "volume": 4.0, "couverture_ar_fr": 6.0, "couverture_ar_en": 6.0,
        "qualite": 9.5, "diversite": 9.5, "splits": 7.0, "facilite": 7.5,
        "adaptation_projet": 6.0,
    },
    "Tatoeba Parallel Sentences": {
        "volume": 3.0, "couverture_ar_fr": 0.0, "couverture_ar_en": 5.0,
        "qualite": 5.5, "diversite": 5.5, "splits": 6.0, "facilite": 8.0,
        "adaptation_projet": 3.0,
    },
}

RATIONALE = {
    "volume": {
        "MultiUN": "2 077 305 paires vérifiées, de loin le plus gros volume.",
        "FLORES-200": "2 009 paires seulement (jeu d'évaluation).",
        "Tatoeba Parallel Sentences": "28 508 paires, volume utile mais limité.",
    },
    "couverture_ar_fr": {
        "MultiUN": "992 957 paires ar-fr, registre formel ; couverture réelle du projet.",
        "FLORES-200": "2 009 paires ar-fr, utilisables pour l'évaluation, pas pour l'entraînement.",
        "Tatoeba Parallel Sentences": "Aucune paire ar-fr (0).",
    },
    "couverture_ar_en": {
        "MultiUN": "1 084 348 paires ar-en.",
        "FLORES-200": "2 009 paires ar-en (évaluation).",
        "Tatoeba Parallel Sentences": "28 508 paires en-ar conversationnelles.",
    },
    "qualite": {
        "MultiUN": "0 null/vide, 0 caractère de remplacement ; mais ~1,8 % de lignes à source latine (dont vrais décalages de listes), 0,18 % de lignes sans lettres, 46 lignes >1 000 mots, 11-12 % de paires dupliquées (surtout formules).",
        "FLORES-200": "0 null/vide/doublon, alignment triplet parfait, longueurs homogènes ; 4 alertes « mojibake » vérifiées comme faux positifs.",
        "Tatoeba Parallel Sentences": "0 null/vide, mais 4 lignes mal alignées/non traduites, 2 974 doublons bruts de phrases anglaises (2 975 après normalisation), 75 phrases arabes communes entre dev et train.",
    },
    "diversite": {
        "MultiUN": "Un seul genre : documents officiels ONU (administratif/diplomatique/juridique).",
        "FLORES-200": "204 colonnes / 196 codes de langue, textes multi-domaines.",
        "Tatoeba Parallel Sentences": "Conversationnel, thèmes variés mais uniquement en-ar.",
    },
    "splits": {
        "MultiUN": "Train uniquement (2 shards) ; validation/test absents, à créer.",
        "FLORES-200": "dev + devtest (aucun train) ; prêt pour l'évaluation.",
        "Tatoeba Parallel Sentences": "train + dev (aucun test).",
    },
    "facilite": {
        "MultiUN": "406 Mo, colonne struct à aplatir, 2 shards seulement, pas de splits ; nettoyage nécessaire.",
        "FLORES-200": "42 Mo, format large 204 colonnes à projeter, très propre.",
        "Tatoeba Parallel Sentences": "1,4 Mo, deux colonnes, trivial à charger ; très court.",
    },
    "adaptation_projet": {
        "MultiUN": "Phrases formelles proches de documents PDF (administratif/juridique), nombreuses phrases longues.",
        "FLORES-200": "Benchmark de phrases générales : excellent pour mesurer, moins représentatif de documents.",
        "Tatoeba Parallel Sentences": "Phrases conversationnelles très courtes, éloignées du contenu PDF.",
    },
}

comparison = {}
for ds, sc in SCORES.items():
    weighted = round(sum(sc[k] * WEIGHTS[k] for k in WEIGHTS), 3)
    comparison[ds] = {
        "scores": sc,
        "weighted_score": weighted,
    }

# ---------------------------------------------------------------- JSON final
stats = {
    "meta": {
        "projet": "PDF NLP Assistant — Intelligent PDF Processing Platform",
        "objet": "Analyse en lecture seule des datasets de traduction",
        "date_analyse": str(date.today()),
        "dossier_source": "DATASETS/TRANSLATION",
        "regle": "Aucun entraînement, aucune modification des fichiers source, aucun téléchargement.",
        "outils": "Python 3.12.10, pyarrow 26.0.1, pandas 3.1.2, numpy",
        "methode_generale": (
            "Scan complet des 6 fichiers Parquet (2 107 822 lignes) pour nulls, vides, doublons, "
            "longueurs, ratios, scripts et caractères suspects. Vocabulaire : calcul exhaustif sur "
            "FLORES-200 (2 009 textes/langue) et Tatoeba (28 508) ; échantillon systématique de "
            "100 000 lignes par fichier pour MultiUN (1 ligne sur 10 et 1 sur 9)."
        ),
        "seuils": {
            "texte_court": "< 3 mots",
            "texte_long": "> 100 mots",
            "texte_tres_long": "> 200 mots",
            "ratio_longueur_extreme": "hors [1/3 ; 3]",
            "script_majoritaire": "> 30 % des caractères dans le script considéré",
        },
        "limites": [
            "MultiUN : un seul shard de chaque série est présent (0 sur 9 en ar-en, 0 sur 10 en ar-fr) — complétude du dataset d'origine Non vérifiée.",
            "Aucun fichier README/LICENSE local : licences et provenance exactes Non vérifiées.",
            "Les erreurs de traduction fines n'ont pas été auditées ligne à ligne (impossible à cette échelle) ; seules des heuristiques et des inspections ciblées ont été réalisées.",
        ],
    },
    "resume_global": {
        "datasets_analyses": 3,
        "fichiers_parquet": total_files,
        "lignes_verifiees": total_rows,
        "taille_totale_mb": round(total_size, 3),
        "formats": ["Parquet"],
        "langues_impliquees": ["arabe", "français", "anglais"],
        "directions_couvertes": ["ar-fr", "fr-ar", "ar-en", "en-ar"],
        "paires_par_direction": {
            "ar-fr": flores["rows_total"] + mu_fr["rows"],
            "ar-en": flores["rows_total"] + mu_en["rows"],
            "en-ar": tatoeba["rows_total"],
        },
    },
    "datasets": {
        "MultiUN": multiun,
        "FLORES-200": flores,
        "Tatoeba Parallel Sentences": tatoeba,
    },
    "comparaison": {
        "ponderation": WEIGHTS,
        "notes": comparison,
        "justifications": RATIONALE,
    },
    "verification_statut": {
        "licences": "Non vérifié (aucun fichier LICENSE/README dans les dossiers)",
        "provenance": "Partielle : métadonnées Parquet de type Hugging Face (champ `huggingface` avec features/languages), pas de nom de dépôt ni de licence",
        "completude_MultiUN": "Non vérifié (shards 1/9 et 1/10 seulement présents localement)",
        "completude_FLORES": "Oui pour les fichiers présents (dev, devtest) ; le split train n'existe pas dans FLORES",
        "completude_Tatoeba": "Oui pour les fichiers présents (train, dev) ; aucun test",
        "audit_humain_des_traductions": "Non réalisé (analyse heuristique + échantillons)",
    },
    "problemes_detectes": [
        "MultiUN : dataset vraisemblablement incomplet (1 shard sur 9 et 1 sur 10).",
        "MultiUN : ~1,8 % de lignes à source majoritairement latine, avec des décalages réels dans les listes d'organisations (ex. « صندوق Tearfund » → « Earthcorps »).",
        "MultiUN : 1 910 et 1 707 lignes sans aucune lettre (ponctuation/chiffres seuls), 55 et 68 lignes dont la source vaut littéralement « Arabic ».",
        "MultiUN : 46 lignes > 1 000 mots (maximum 65 559 mots) : blocs documentaires à exclure du Seq2Seq.",
        "MultiUN : 11-12 % de paires dupliquées, majoritairement des formules répétées légitimes (« الدورة الستون », « ] », « contents »).",
        "MultiUN : 117 / 1 340 lignes avec HTML, ~3 500 avec URL, 45 739 / 228 094 avec espaces insécables (typographie française).",
        "FLORES-200 : jeu d'évaluation (dev/devtest) sans train ; format large 204 colonnes ; 56 % des phrases arabes contiennent des diacritiques.",
        "FLORES-200 : 4 alertes « mojibake » dans devtest, vérifiées comme faux positifs (« Âmes », « Moyen Âge »).",
        "Tatoeba : 4 lignes non arabes (0,015 %) dont « eng I stayed there for three days. », une phrase non traduite et un contresens.",
        "Tatoeba : 2 974 doublons bruts de phrases anglaises (2 975 après normalisation, traductions multiples légitimes), 75 phrases arabes communes entre dev et train (0 paire identique).",
        "Tatoeba : aucune paire ar-fr, phrases très courtes (4,6-6,3 mots).",
        "Tous : aucun contexte documentaire/PDF, pas de layout, pas d'OCR ; uniquement des paires de phrases.",
        "Tous : licences et provenance exactes Non vérifiées.",
    ],
}

stats_path = os.path.join(OUTDIR, "STATISTIQUES_TRANSLATION.json")
with open(stats_path, "w", encoding="utf-8") as fh:
    json.dump(stats, fh, ensure_ascii=False, indent=2)
print("ECRIT", stats_path)

# ---------------------------------------------------------------- CSV
def n(x):
    return f"{x:,}".replace(",", " ")


rows = [
    ["Critère", "MultiUN", "FLORES-200", "Tatoeba Parallel Sentences"],
    ["Format", "Parquet (2 fichiers)", "Parquet (2 fichiers)", "Parquet (2 fichiers)"],
    ["Taille sur disque", f"{round(sum(f['size_mb'] for f in multiun['files']) + 1e-9, 2)} Mo",
     f"{round(sum(f['size_mb'] for f in flores['files']) + 1e-9, 2)} Mo",
     f"{round(sum(f['size_mb'] for f in tatoeba['files']) + 1e-9, 2)} Mo"],
    ["Nombre de fichiers", "2", "2", "2"],
    ["Exemples vérifiés", n(multiun["rows_total"]), n(flores["rows_total"]), n(tatoeba["rows_total"])],
    ["Détail des splits", n(mu_en["rows"]) + " ar-en + " + n(mu_fr["rows"]) + " ar-fr",
     n(flores["splits"]["dev"]["rows"]) + " dev + " + n(flores["splits"]["devtest"]["rows"]) + " devtest",
     n(tatoeba["splits"]["train"]["rows"]) + " train + " + n(tatoeba["splits"]["dev"]["rows"]) + " dev"],
    ["Langues", "arabe, anglais, français", "204 colonnes / 196 codes (dont arb_Arab, fra_Latn, eng_Latn)", "anglais, arabe"],
    ["Directions", "ar→en, ar→fr (réversibles)", "ar↔fr, ar↔en (et 204 langues)", "en↔ar"],
    ["Couverture ar-fr", "992 957 paires", "2 009 paires (évaluation)", "0"],
    ["Couverture ar-en", "1 084 348 paires", "2 009 paires (évaluation)", "28 508 paires"],
    ["Structure", "1 colonne struct<ar, cible>", "204 colonnes texte (une par langue)", "2 colonnes : english, non_english"],
    ["Valeurs manquantes", "0 null, 0 chaîne vide", "0 null, 0 chaîne vide (204 colonnes)", "0 null, 0 chaîne vide"],
    ["Doublons", "126 726 paires (11,7 %) ar-en ; 110 728 (11,2 %) ar-fr ; surtout formules répétées",
     "0 (intra-fichier et inter-splits)", "0 paire ; 2 975 phrases anglaises dupliquées (traductions multiples) ; 75 phrases arabes communes dev/train"],
    ["Longueur moyenne (source / cible)",
     "ar 22,6 mots ; en 25,9 ; fr 29,2",
     "ar 18,8-19,4 ; fr 24,0-25,0 ; en 21,0-21,6",
     "en 6,1-6,3 ; ar 4,6-5,1"],
    ["Textes courts (< 3 mots)", "49 092 / 46 095 (ar)", "0", "902 (en) / 3 225 (ar)"],
    ["Textes longs (> 100 mots)", "4 210 / 3 849 (ar) ; 8 109 en ; 11 525 fr", "0", "1 (205 mots, en) ; 1 (142 mots, ar)"],
    ["Encodage / caractères suspects",
     "0 U+FFFD, 0 contrôle ; 117/1 340 lignes HTML ; ~3 500 URL ; NBSP 45 739/228 094",
     "0 U+FFFD, 0 contrôle ; 4 faux positifs « mojibake » (Â)",
     "0 U+FFFD, 0 contrôle ; 15 contrôles RTL ; 1 forme de présentation"],
    ["Alignement / mélange de langues",
     "~1,8 % de lignes à source latine (décalages réels dans les listes) ; 55/68 lignes « Arabic »",
     "0 phrase identique source/cible ; 0 ratio extrême",
     "4 lignes non arabes mal alignées ; 5/63 ratios de longueur extrêmes"],
    ["Accents français", "fr : 896 367 lignes (90,3 %) ; ar : 1 347 (0,12 %)", "961/997 (96,4 %) ; 985/1 012 (97,3 %)", "Non applicable"],
    ["Diacritiques arabes", "206 845 (19,1 %) / 187 842 (18,9 %)", "564 (56,6 %) / 560 (55,3 %)", "392 (30,3 %) / 9 142 (33,6 %)"],
    ["Diversité lexicale (TTR)", "ar 0,043 ; en 0,014 ; fr 0,015 (échantillon 100k)", "ar 0,342 ; fr 0,186 ; en 0,192 (complet)", "en 0,048 ; ar 0,151 (complet)"],
    ["Type de textes", "Documents officiels ONU (administratif, diplomatique, juridique)",
     "Multi-domaines (actualités, Wikipédia…), phrases générales", "Conversationnel, phrases courtes"],
    ["Train / Validation / Test", "Train seulement (0 validation, 0 test)", "dev + devtest (pas de train)", "train + dev (pas de test)"],
    ["Compatibilité Seq2Seq", "Oui, après filtrage", "Oui (évaluation)", "Oui"],
    ["Compatibilité MarianMT", "Oui (paires de phrases) ; modèles ar-fr pré-entraînés : Non vérifié", "Oui (évaluation)", "Oui (en-ar)"],
    ["Compatibilité T5 / mT5", "Oui (préfixe de tâche / tags de langue)", "Oui", "Oui"],
    ["Compatibilité NLLB", "Oui (arb_Arab, fra_Latn, eng_Latn)", "Oui (codes NLLB natifs)", "Oui (arb_Arab, eng_Latn)"],
    ["Ressources matérielles", "Élevées (406 Mo, 2,08 M paires)", "Faibles (42 Mo)", "Très faibles (1,4 Mo)"],
    ["Licence / provenance", "Non vérifié (aucun LICENSE local)", "Non vérifié (aucun LICENSE local)", "Non vérifié (aucun LICENSE local)"],
]

for key, label in [
    ("volume", "Note volume /10"),
    ("couverture_ar_fr", "Note couverture ar-fr /10"),
    ("couverture_ar_en", "Note couverture ar-en /10"),
    ("qualite", "Note qualité /10"),
    ("diversite", "Note diversité /10"),
    ("splits", "Note splits /10"),
    ("facilite", "Note facilité d'utilisation /10"),
    ("adaptation_projet", "Note adaptation au projet PDF /10"),
]:
    rows.append([label] + [str(SCORES[ds][key]).replace(".", ",") for ds in
                           ["MultiUN", "FLORES-200", "Tatoeba Parallel Sentences"]])

rows.append(["Note finale pondérée /10"] + [str(comparison[ds]["weighted_score"]).replace(".", ",") for ds in
                                            ["MultiUN", "FLORES-200", "Tatoeba Parallel Sentences"]])

csv_path = os.path.join(OUTDIR, "COMPARAISON_TRANSLATION.csv")
with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
    w = csv.writer(fh, delimiter=";", quoting=csv.QUOTE_MINIMAL)
    w.writerows(rows)
print("ECRIT", csv_path)

print("\nNotes pondérées :")
for ds, v in comparison.items():
    print(f"  {ds}: {v['weighted_score']}/10")
print(f"\nTotal lignes vérifiées : {total_rows:,}")
print(f"Taille totale : {total_size:.3f} Mo")
