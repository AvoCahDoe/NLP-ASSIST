# -*- coding: utf-8 -*-
"""Génère le rapport Markdown et le rapport CSV à partir des analyses mesurées."""
import os, json, csv
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
ROOT = os.path.dirname(HERE)

with open(os.path.join(OUT, "analysis.json"), encoding="utf-8") as f:
    A = json.load(f)
with open(os.path.join(OUT, "deep_checks.json"), encoding="utf-8") as f:
    D = json.load(f)

def snippet(s, n=420):
    s = " ".join((s or "").split())
    return s[:n] + ("…" if len(s) > n else "")

def esc(x):
    return str(x).replace("|", "\\|").replace("\n", " ").strip()

def num(n):
    return f"{n:,}".replace(",", " ")

def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(esc(c) for c in r) + " |")
    return "\n".join(out)

DS = [
    {
        "key": "02_ARABIC_SUMMARIZATION",
        "title": "02_ARABIC_SUMMARIZATION",
        "path": "DATASETS/Summarization/02_ARABIC_SUMMARIZATION",
        "format": "Parquet (3 fichiers)",
        "size": "4,15 Mo",
        "rows": 2594,
        "rows_naive": 2594,
        "splits": "2 075 / 259 / 260",
        "columns": "title, article, summary, topic",
        "language": "Arabe (100 % de script arabe sur 400 documents échantillonnés)",
        "doc_stats": "moy. 210,8 mots ; médiane 215 ; p95 249 ; max 336",
        "sum_stats": "moy. 67,2 mots ; médiane 70 ; p95 81 ; max 293",
        "ratio": "31,9 %",
        "coverage": "60,1 %",
        "missing": "0 NULL sur toutes les colonnes ; 0 article/résumé vide.",
        "dups": "0 document dupliqué ; 12 résumés dupliqués (0,46 %) ; 5 résumés présents dans plusieurs splits.",
        "anomalies": "14 résumés plus longs que l'article ; environ 32 % des résumés (32,2 % dans le train) commencent par une formule méta (« يشرح المقال… », « يعرّف المقال… ») ; longueurs très uniformes ; provenance non documentée.",
        "task": "Résumé abstractif en arabe ; utile pour évaluation/démo, pas pour un entraînement massif.",
        "strengths": "Très propre, 8 thèmes équilibrés, aucune valeur manquante, texte arabe natif.",
        "limits": "Petit volume (2 594) ; style des résumés évoquant une génération automatique ; arabe uniquement ; aucun PDF natif.",
        "verdict": "À VÉRIFIER",
        "score": "2,5/5",
        "priority": "P3",
        "splits_table": [
            ("train", "2 075", "211,0", "67,2", "0", "0"),
            ("validation", "259", "209,5", "68,2", "0", "0"),
            ("test", "260", "210,6", "66,9", "0", "0"),
        ],
    },
    {
        "key": "03_XSUM_EN",
        "title": "03_XSUM_EN",
        "path": "DATASETS/Summarization/03_XSUM_EN",
        "format": "Parquet (3 fichiers)",
        "size": "317,37 Mo",
        "rows": 226711,
        "rows_naive": 226711,
        "splits": "204 045 / 11 332 / 11 334",
        "columns": "document, summary, id",
        "language": "Anglais (100 % de script latin sur 400 documents échantillonnés)",
        "doc_stats": "moy. 373,7 mots ; médiane 295 ; p95 926 ; max 29 189",
        "sum_stats": "moy. 21,1 mots ; médiane 21 ; p95 29 ; max 86",
        "ratio": "5,6 %",
        "coverage": "60,3 %",
        "missing": "0 NULL ; 34 documents vides (28 train, 5 validation, 1 test) ; 0 résumé vide.",
        "dups": "223 documents dupliqués ; 115 paires dupliquées ; 1 066 résumés dupliqués ; 14 documents présents dans plusieurs splits.",
        "anomalies": "116 documents < 10 mots ; 54 résumés < 3 mots ; 287 résumés ≥ document ; 4 documents avec balises HTML ; 166 URLs ; 31 754 documents avec espaces multiples ; queue longue jusqu’à 29 189 mots.",
        "task": "Résumé abstractif d’actualités en anglais ; très adapté à un module de résumé court.",
        "strengths": "Grand corpus de référence, IDs uniques, résumés réellement abstractifs, qualité globale bonne.",
        "limits": "Anglais et actualités uniquement ; résumés très courts (21 mots) ; quelques documents vides et doublons/leakage mineurs ; aucun PDF.",
        "verdict": "ACCEPTÉ",
        "score": "4,5/5",
        "priority": "P1",
        "splits_table": [
            ("train", "204 045", "373,9", "21,1", "28", "199"),
            ("validation", "11 332", "369,1", "21,1", "5", "4"),
            ("test", "11 334", "376,1", "21,1", "1", "4"),
        ],
    },
    {
        "key": "04_CNN_DAILYMAIL_EN",
        "title": "04_CNN_DAILYMAIL_EN",
        "path": "DATASETS/Summarization/04_CNN_DAILYMAIL_EN",
        "format": "Parquet (6 fichiers, dont 1 copie exacte)",
        "size": "1 045,60 Mo (798,31 Mo sans le shard dupliqué)",
        "rows": 311971,
        "rows_naive": 407675,
        "splits": "287 113 / 13 368 / 11 490",
        "columns": "article, highlights, id",
        "language": "Anglais (100 % de script latin sur 400 documents échantillonnés)",
        "doc_stats": "train : moy. 691,6 mots ; médiane 632 ; p95 1 363 ; max 2 347",
        "sum_stats": "train : moy. 51,5 mots ; médiane 48 ; p95 90 ; max 1 296 (max validation 1 440)",
        "ratio": "7,5 %",
        "coverage": "79,1 %",
        "missing": "0 NULL ; 0 article/résumé vide.",
        "dups": "Après exclusion du shard dupliqué : 3 111 documents dupliqués, 3 101 paires, 5 042 résumés ; 1 document inter-splits. Si tous les fichiers sont chargés : 98 815 documents dupliqués et 95 704 IDs dupliqués.",
        "anomalies": "Un shard entier est dupliqué à l’identique (SHA-256 identique) ; 33 résumés ≥ document ; 21 caractères de remplacement ; 4 079 URLs ; 14 documents avec HTML ; style « highlights » en puces, souvent extractif ; résumés aberrants jusqu’à 1 440 mots.",
        "task": "Résumé d’articles de presse longs en anglais ; bon pour l’entraînement, avec cibles de style puces.",
        "strengths": "Grand volume, articles longs, corpus de référence, IDs uniques après déduplication.",
        "limits": "Shard dupliqué à exclure impérativement ; cibles en puces/extractives ; anglais et actualités ; bruit mineur (URLs, caractères de remplacement).",
        "verdict": "ACCEPTÉ",
        "score": "4,5/5",
        "priority": "P1",
        "splits_table": [
            ("train", "287 113", "691,6", "51,5", "0", "3 108"),
            ("validation", "13 368", "675,0", "57,5", "0", "0"),
            ("test", "11 490", "682,3", "54,7", "0", "2"),
        ],
    },
    {
        "key": "05_ARXIV_EN",
        "title": "05_ARXIV_EN",
        "path": "DATASETS/Summarization/05_ARXIV_EN",
        "format": "Parquet (2 fichiers seulement)",
        "size": "316,39 Mo",
        "rows": 19976,
        "rows_naive": 19976,
        "splits": "13 536 / absent / 6 440",
        "columns": "article, abstract",
        "language": "Anglais (100 % de script latin sur 400 documents échantillonnés)",
        "doc_stats": "global : moy. 5 980,8 mots ; médiane 4 953 ; p95 13 638 ; max 94 655",
        "sum_stats": "global : moy. 232,2 mots ; médiane 162 ; p95 357 ; max 12 139",
        "ratio": "3,9 % (test : 2,8 %)",
        "coverage": "55,8 %",
        "missing": "0 NULL ; 8 articles vides (train) ; 0 résumé vide.",
        "dups": "7 documents dupliqués ; 0 paire dupliquée ; 2 résumés dupliqués ; aucun chevauchement train/test détecté.",
        "anomalies": "Un seul shard d’entraînement sur 15 (`train-00001-of-00015`) ; aucun split validation ; 793 résumés > 400 mots dans le train, dont 472 > 800 et 298 > 2 000 (max 12 139) ; 338 résumés ≥ document ; 99 % des documents contiennent des jetons LaTeX (`@xmath`, `@xcite`) ; 200 documents train > 20 000 mots ; test beaucoup plus propre (max résumé 290 mots).",
        "task": "Résumé d’articles scientifiques en anglais ; le plus proche d’un usage PDF académique, mais nécessite un nettoyage.",
        "strengths": "Domaine scientifique, documents longs, test propre, pertinence forte pour des PDF académiques.",
        "limits": "Corpus incomplet (1/15 du train, pas de validation) ; enregistrements corrompus dans le train ; artefacts LaTeX ; contexte très long ; anglais uniquement.",
        "verdict": "À VÉRIFIER",
        "score": "3/5",
        "priority": "P2",
        "splits_table": [
            ("train", "13 536", "6 016,4", "265,0", "8", "7"),
            ("validation", "absent", "—", "—", "—", "—"),
            ("test", "6 440", "5 905,9", "163,1", "0", "0"),
        ],
    },
    {
        "key": "XL_SUM_ARABIC",
        "title": "XL_SUM_ARABIC",
        "path": "DATASETS/Summarization/XL_SUM_ARABIC",
        "format": "Parquet (3 fichiers)",
        "size": "110,93 Mo",
        "rows": 46897,
        "rows_naive": 46897,
        "splits": "37 519 / 4 689 / 4 689",
        "columns": "id, url, title, summary, text",
        "language": "Arabe (100 % de script arabe sur 400 documents échantillonnés)",
        "doc_stats": "moy. 418,8 mots ; médiane 314 ; p95 1 101 ; max 8 149",
        "sum_stats": "moy. 25,2 mots ; médiane 24 ; p95 41 ; max 236",
        "ratio": "6,0 %",
        "coverage": "48,4 %",
        "missing": "0 NULL ; 0 texte/résumé vide.",
        "dups": "94 documents dupliqués (train) ; 0 paire dupliquée ; 113 résumés dupliqués ; aucun document inter-splits.",
        "anomalies": "26 résumés < 3 mots ; 22 résumés > 100 mots ; 11 titres identiques au résumé ; 182 URLs dans le texte ; pas de HTML ni de caractère de remplacement.",
        "task": "Résumé abstractif d’actualités en arabe ; bon corpus de référence pour l’arabe.",
        "strengths": "Taille correcte, corpus standard, très propre, IDs uniques, résumés abstractifs (couverture lexicale la plus faible des cinq).",
        "limits": "Arabe et actualités uniquement ; 94 doublons ; 26 résumés ultra-courts ; URLs ; aucun PDF.",
        "verdict": "ACCEPTÉ",
        "score": "4/5",
        "priority": "P2",
        "splits_table": [
            ("train", "37 519", "428,7", "25,6", "0", "94"),
            ("validation", "4 689", "379,7", "23,8", "0", "0"),
            ("test", "4 689", "378,8", "23,8", "0", "0"),
        ],
    },
]

# ---------------- CSV ----------------
CSV_META = {
    "02_ARABIC_SUMMARIZATION": (3, 4.15),
    "03_XSUM_EN": (3, 317.37),
    "04_CNN_DAILYMAIL_EN": (6, 1045.60),
    "05_ARXIV_EN": (2, 316.39),
    "XL_SUM_ARABIC": (3, 110.93),
}
csv_path = os.path.join(ROOT, "RAPPORT_ANALYSE_DATASETS.csv")
with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter=";", quoting=csv.QUOTE_ALL)
    w.writerow(["dataset", "chemin", "format", "nb_fichiers", "taille_MB", "lignes_effectives",
                "lignes_si_tous_fichiers", "splits_train_validation_test", "colonnes", "langue",
                "valeurs_manquantes", "doublons", "anomalies_majeures", "adequation_tache",
                "points_forts", "limites", "conclusion", "score_interet", "priorite"])
    for d in DS:
        nf, size_mb = CSV_META[d["key"]]
        w.writerow([d["title"], d["path"], d["format"], nf,
                    size_mb, d["rows"], d["rows_naive"], d["splits"],
                    d["columns"], d["language"], d["missing"], d["dups"], d["anomalies"],
                    d["task"], d["strengths"], d["limits"], d["verdict"], d["score"], d["priority"]])

# ---------------- Markdown ----------------
L = []
add = L.append

add("# Rapport d’analyse des datasets — PDF NLP Assistant")
add("")
add(f"**Date :** {date.today().strftime('%d/%m/%Y')}  ")
add("**Périmètre :** `DATASETS/Summarization` — 5 datasets, analyse en lecture seule.  ")
add("**Environnement :** Python 3.12.10, pandas 3.1.2, pyarrow 26.0.1.  ")
add("**Aucun entraînement de modèle n’a été lancé. Aucun fichier original n’a été modifié ou supprimé.**")
add("")
add("---")
add("")
add("## 0. Synthèse exécutive")
add("")
add("- **5 datasets**, tous au format **Parquet**, tous consacrés à la **summarization**.")
add("- **608 149 exemples effectifs** au total (703 853 si l’on charge naïvement le shard CNN dupliqué).")
add("- **1,55 Go** de données utiles (1,79 Go sur disque, dont 247 Mo de copie inutile).")
add("- **3 datasets anglais** (XSum, CNN/DailyMail, arXiv) et **2 datasets arabes** (Arabic Summarization, XL-Sum Arabic).")
add("- **Aucun dataset ne contient de PDF natif, de mise en page, d’OCR, de paires de traduction ou d’annotations QA/entités.**")
add("")
add("### Constats majeurs")
add("")
add("1. **CNN/DailyMail contient un shard strictement dupliqué.** `train-00002-of-00003.parquet` et `train-00002-of-00003 (1).parquet` ont le même SHA-256. Charger tout le dossier ajoute **95 704 lignes en double** et fausse les splits. Le corpus effectif est de **311 971 lignes**, pas 407 675.")
add("2. **arXiv est très incomplet.** Un seul shard d’entraînement sur 15 est présent (`train-00001-of-00015.parquet`), et il n’y a **aucun split validation**. Le train contient en plus **793 résumés > 400 mots** (dont 298 > 2 000, max 12 139), signe d’enregistrements corrompus ou mal alignés.")
add("3. **Le dataset arabe `02_ARABIC_SUMMARIZATION` est petit et suspect.** 2 594 exemples, des longueurs très uniformes, et **environ 32 % des résumés** (32,2 % dans le train) commencent par une formule méta (« يشرح المقال… »). Cela évoque fortement des résumés générés automatiquement, sans que la provenance puisse être vérifiée ici.")
add("4. **XSum et XL-Sum Arabic sont les deux corpus les plus sains.** Ils sont volumineux, propres et directement exploitables, avec un nettoyage mineur.")
add("5. **La couverture fonctionnelle est partielle.** Les 5 datasets couvrent le résumé, mais pas la traduction, l’extraction d’informations ni le traitement PDF natif promis par le projet.")
add("")
add("---")
add("")
add("## 1. Méthode et limites de l’analyse")
add("")
add("- **Comptage des lignes** : métadonnées Parquet (`num_rows`), puis lecture complète par lots (`iter_batches`) pour les contrôles.")
add("- **Valeurs manquantes** : `NULL` et chaînes vides/espaces sur **toutes les colonnes**, tous splits confondus.")
add("- **Doublons** : hachage exact des documents, des résumés et des paires ; ajout d’un hachage normalisé (minuscules + espaces compactés) pour les documents.")
add("- **Fuite entre splits** : comptage des documents/paires/résumés présents dans plusieurs splits.")
add("- **Langues** : détection par **script Unicode** (arabe vs latin) sur 400 documents par dataset. Ce n’est pas un détecteur statistique de langue : il ne distingue pas les dialectes arabes ni les variétés d’anglais.")
add("- **Abstractivité** : couverture lexicale moyenne du résumé par le document sur 250 paires (indicatif, pas une ROUGE).")
add("- **Fuite résumé→document** : recherche de sous-chaîne exacte sur 300 lignes par fichier ; le taux de phrases retrouvées est indicatif.")
add("- **Non fait** : détection sémantique de quasi-doublons, vérification en ligne de la provenance/licence, revue manuelle de chaque ligne, entraînement.")
add("")
add("> Les noms et structures correspondent aux corpus standards XSum, CNN/DailyMail et arXiv, mais **la provenance exacte et les licences n’ont pas été vérifiées** dans le cadre de cette analyse.")
add("")
add("---")
add("")

# Detailed sections
for i, d in enumerate(DS, 1):
    e = A[d["key"]]
    exs = e.get("examples", [])[:2]
    add(f"## {i+1}. `{d['title']}`")
    add("")
    add("### Identification")
    add("")
    add(f"- **Chemin :** `{d['path']}`")
    add(f"- **Format :** {d['format']} ; colonnes de type `string`.")
    add(f"- **Taille disque :** {d['size']}.")
    add(f"- **Nombre d’exemples :** **{num(d['rows'])}**" + (f" (mais **{num(d['rows_naive'])}** si tous les fichiers sont chargés)." if d['rows_naive'] != d['rows'] else "."))
    add(f"- **Splits (train / validation / test) :** {d['splits']}.")
    add(f"- **Colonnes ({len(e['columns'])}) :** `{d['columns']}`.")
    add("")
    add("### Statistiques principales")
    add("")
    add(table(["Split", "Lignes", "Mots/doc (moy.)", "Mots/résumé (moy.)", "Docs vides", "Doublons docs"],
              d["splits_table"]))
    add("")
    add(f"- **Longueur des documents :** {d['doc_stats']}.")
    add(f"- **Longueur des résumés :** {d['sum_stats']}.")
    add(f"- **Taux de compression global (mots résumé / mots document) :** {d['ratio']}.")
    add(f"- **Couverture lexicale du résumé par le document (échantillon 250) :** {d['coverage']}.")
    if "topics" in e:
        tops = ", ".join(f"{k} ({v})" for k, v in e["topics"].items())
        add(f"- **Thèmes :** {tops}.")
    if e.get("id_stats"):
        if d["key"] == "04_CNN_DAILYMAIL_EN":
            add(f"- **IDs :** {num(e['id_stats']['unique'])} uniques pour {num(d['rows'])} lignes effectives ; **95 704 doublons d’ID** si tous les fichiers sont chargés.")
        else:
            add(f"- **IDs :** {num(e['id_stats']['unique'])} uniques pour {num(e['id_stats']['total'])} lignes.")
    add("")
    add("### Exemples réels")
    add("")
    if exs:
        for j, ex in enumerate(exs, 1):
            add(f"**Exemple {j}** — {num(ex['doc_words'])} mots de document → {num(ex['summary_words'])} mots de résumé.")
            add("")
            add(f"> **Document (extrait) :** {snippet(ex['document'], 480)}")
            add(">")
            add(f"> **Résumé :** {snippet(ex['summary'], 360)}")
            add("")
    else:
        add("_Exemples non disponibles._")
        add("")
    add("### Langues")
    add("")
    add(f"{d['language']}. La détection est basée sur les caractères, pas sur un modèle de langue.")
    add("")
    add("### Valeurs manquantes")
    add("")
    add(f"{d['missing']}")
    add("")
    add("### Doublons")
    add("")
    add(f"{d['dups']}")
    add("")
    add("### Données incorrectes ou inutilisables")
    add("")
    add(f"{d['anomalies']}")
    add("")
    add("### Adéquation réelle à la tâche NLP")
    add("")
    add(f"{d['task']}")
    add("")
    add("### Points forts et limites")
    add("")
    add(f"**Points forts :** {d['strengths']}")
    add("")
    add(f"**Limites :** {d['limits']}")
    add("")
    add(f"### Conclusion : **{d['verdict']}**")
    add("")
    if d["key"] == "02_ARABIC_SUMMARIZATION":
        add("**Justification :** dataset très propre techniquement, mais trop petit et trop uniforme pour servir de base d’entraînement principale. Le style méta-descriptif massif doit être confirmé auprès de la source. À utiliser en évaluation, démonstration ou test de robustesse, après vérification de la provenance et de la licence.")
    elif d["key"] == "03_XSUM_EN":
        add("**Justification :** corpus de référence, volumineux et globalement propre. Les 34 documents vides, les doublons et le léger chevauchement train/test sont faciles à filtrer. Excellent pour un résumé abstractif court en anglais.")
    elif d["key"] == "04_CNN_DAILYMAIL_EN":
        add("**Justification :** excellent corpus pour le résumé long en anglais, **à condition d’exclure le shard dupliqué** et de dédupliquer avant tout split. Sans cette action, le train contient 95 704 lignes fantômes et les métriques sont faussées. Les cibles `highlights` sont en style puces, souvent extractives.")
    elif d["key"] == "05_ARXIV_EN":
        add("**Justification :** le domaine scientifique est le plus proche du cas d’usage PDF académique, et le test est propre. Mais le dossier est incomplet (1/15 du train, pas de validation) et le train contient des résumés aberrants. À compléter et nettoyer avant usage ; en l’état, utilisable pour l’évaluation sur le test et pour un prototype, pas pour un entraînement fiable.")
    elif d["key"] == "XL_SUM_ARABIC":
        add("**Justification :** meilleur choix pour l’arabe : volume correct, corpus standard, texte propre, résumés abstractifs. Le nettoyage est limité (94 doublons, 26 résumés très courts, URLs).")
    add("")
    add("---")
    add("")

# Comparative table
add("## 7. Tableau comparatif des 5 datasets")
add("")
rows = []
for d in DS:
    rows.append([
        d["title"], "Parquet", num(d["rows"]), d["splits"], d["columns"], 
        "AR" if d["key"] in ("02_ARABIC_SUMMARIZATION", "XL_SUM_ARABIC") else "EN",
        d["missing"].split(";")[0], d["dups"].split(";")[0],
        d["anomalies"].split(";")[0], d["verdict"], d["score"]
    ])
add(table(["Dataset", "Format", "Lignes", "Splits (T/V/Te)", "Colonnes", "Langue", "Manquants", "Doublons", "Anomalie majeure", "Verdict", "Intérêt"], rows))
add("")
add("### Lecture du tableau")
add("")
add("- **Volume :** CNN (311 971) > XSum (226 711) > XL-Sum (46 897) > arXiv (19 976) > Arabic Summarization (2 594).")
add("- **Propreté :** Arabic Summarization et XL-Sum n’ont **aucune valeur NULL ni texte vide** ; XSum et arXiv ont quelques documents vides ; CNN n’a pas de vide mais un shard dupliqué.")
add("- **Adéquation PDF :** arXiv est le plus proche du domaine, mais le plus fragile en l’état ; CNN et XSum sont des actualités, pas des PDF.")
add("- **Langue :** deux corpus arabes, trois anglais ; aucun corpus bilingue aligné.")
add("")
add("---")
add("")
add("## 8. Couverture fonctionnelle du projet")
add("")
add(table(["Besoin du projet", "Couverture", "Datasets", "Commentaire"], [
    ["Résumé anglais", "Oui", "XSum, CNN/DailyMail, arXiv", "Trois styles : abstractif court, puces/extractif long, scientifique."],
    ["Résumé arabe", "Oui", "XL-Sum Arabic, 02_ARABIC_SUMMARIZATION", "XL-Sum est la base fiable ; 02 est à vérifier."],
    ["Traduction", "Non", "—", "Aucune paire parallèle anglais↔arabe ou français↔autre."],
    ["Analyse / classification", "Partielle", "02 (topic), autres", "Pas de labels d’analyse ; seuls les thèmes du dataset 02."],
    ["Extraction d’informations", "Non", "—", "Pas d’annotations entités/relations/QA."],
    ["PDF natif (layout, OCR, tableaux)", "Non", "—", "Texte déjà extrait ; aucun PDF, aucune annotation de mise en page."],
]))
add("")
add("**Conséquence :** ces 5 datasets permettent de construire et d’évaluer un module de **résumé** (anglais et arabe), mais **pas** les modules de traduction, d’extraction ou de compréhension PDF native. Il faudra ajouter des corpus dédiés pour ces briques.")
add("")
add("---")
add("")
add("## 9. Recommandations opérationnelles")
add("")
add("1. **Exclure immédiatement le shard CNN dupliqué.** Garder un seul des deux fichiers `train-00002-of-00003*.parquet` ; vérifier par SHA-256 avant tout chargement. Construire un manifeste de fichiers autorisés plutôt qu’un `glob('*.parquet')`.")
add("2. **Filtrer avant entraînement / évaluation :** documents vides, résumés < 3 mots, résumés ≥ document, documents < 10 mots, doublons exacts et normalisés, chevauchements train/test.")
add("3. **Compléter arXiv** : télécharger les 14 shards d’entraînement manquants et créer un split validation. En attendant, utiliser le test (6 440 lignes, propre) pour l’évaluation et un sous-ensemble nettoyé du train pour le prototypage.")
add("4. **Nettoyer les 793 résumés aberrants d’arXiv** (seuil > 400 mots) et vérifier les 338 lignes où le résumé dépasse le document. Les artefacts LaTeX (`@xmath`, `@xcite`) doivent être conservés ou normalisés de façon explicite.")
add("5. **Vérifier la provenance de `02_ARABIC_SUMMARIZATION`** avant de l’utiliser en entraînement. Le style des résumés suggère une génération automatique ; l’utiliser plutôt comme jeu d’évaluation/démo.")
add("6. **Prioriser XL-Sum Arabic** pour l’arabe et **XSum + CNN** pour l’anglais. arXiv est un bon candidat pour le domaine académique après complétion.")
add("7. **Ajouter des corpus manquants** : traduction parallèle, QA/extraction, et si possible un corpus PDF avec layout/OCR, pour couvrir les autres promesses du projet.")
add("")
add("### Ordre d’intégration suggéré")
add("")
add(table(["Priorité", "Dataset", "Usage recommandé"], [
    ["P1", "CNN/DailyMail", "Entraînement au résumé long anglais, après exclusion du shard dupliqué et déduplication."],
    ["P1", "XSum", "Entraînement/évaluation au résumé abstractif court anglais."],
    ["P2", "XL-Sum Arabic", "Entraînement/évaluation au résumé arabe."],
    ["P2", "arXiv", "Prototype de résumé scientifique après complétion et nettoyage ; test propre pour l’évaluation."],
    ["P3", "02_ARABIC_SUMMARIZATION", "Évaluation/démonstration arabe après vérification de la provenance."],
]))
add("")
add("---")
add("")
add("## 10. Erreurs rencontrées et corrections")
add("")
add("1. **Python absent du `PATH`** : `python` ouvrait l’alias Microsoft Store. Solution : utiliser `py -3.12` (Python 3.12.10 installé localement).")
add("2. **`pyarrow` absent** : installation via pip. Le premier essai a dépassé le timeout ; réinstallation avec `--only-binary=:all:` réussie (pyarrow 26.0.1).")
add("3. **Agrégation CNN erronée dans un premier script** : les statistiques des 3 shards d’entraînement s’écrasaient dans un dictionnaire, donnant 120 562 lignes au lieu de 311 971. Le script a été corrigé et relancé ; les chiffres du rapport sont ceux du recalcul.")
add("4. **Détection de langue statistique impossible** : `langdetect` n’était pas installable dans l’environnement. Solution : détection par script Unicode, suffisante pour distinguer arabe et latin, mais moins fine que spacy/langid/fastText.")
add("5. **Shard CNN dupliqué** : détecté par comparaison SHA-256 ; il gonflait les totaux et les doublons. Tous les chiffres CNN sont donnés après exclusion.")
add("")
add("---")
add("")
add("## 11. Limites de ce rapport")
add("")
add("- Les compteurs de doublons sont **exacts** (hachage), pas sémantiques : des quasi-doublons reformulés peuvent subsister.")
add("- La détection de langue est **fondée sur le script**, pas sur un modèle statistique ; elle ne mesure pas la qualité de l’arabe (MSA vs dialecte).")
add("- La couverture lexicale et la recherche de fuite résumé→document sont **indicatives**, calculées sur des échantillons.")
add("- La provenance, les licences et l’historique de création des datasets **n’ont pas été vérifiés en ligne**.")
add("- Aucun modèle n’a été entraîné ; aucune performance de résumé n’est donc mesurée.")
add("")
add("---")
add("")
add("## 12. Fichiers produits")
add("")
add("- `RAPPORT_ANALYSE_DATASETS.md` : ce rapport détaillé.")
add("- `RAPPORT_ANALYSE_DATASETS.csv` : rapport comparatif structuré (séparateur `;`, UTF-8 BOM, ouvrable dans Excel).")
add("- `analysis/analyze_datasets.py` : profilage principal (schémas, manquants, doublons, longueurs, langues).")
add("- `analysis/deep_checks.py` : vérifications ciblées (shard CNN, outliers arXiv, style arabe, XL-Sum).")
add("- `analysis/cnn_corrected.py` : recalcul CNN hors shard dupliqué.")
add("- `analysis/check_all_columns.py` : contrôle NULL/vides sur toutes les colonnes.")
add("- `analysis/leakage_check.py` : recherche de fuite résumé→document.")
add("- `analysis/generate_report.py` : génération de ce rapport et du CSV.")
add("- `analysis/output/*.json` : résultats bruts reproductibles.")
add("- `analysis/output/LISEZ_MOI.txt` : note sur les fichiers bruts (dont la correction CNN).")
add("")
add("**Les fichiers de `DATASETS/` n’ont été ouverts qu’en lecture ; aucun contenu original n’a été modifié.**")

md_path = os.path.join(ROOT, "RAPPORT_ANALYSE_DATASETS.md")
with open(md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(L))

print("Markdown:", md_path)
print("CSV:", csv_path)
print("Lignes Markdown:", len(L))
