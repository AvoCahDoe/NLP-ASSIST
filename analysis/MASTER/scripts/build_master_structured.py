# -*- coding: utf-8 -*-
"""Build MASTER structured deliverables from the measured per-domain outputs.

Outputs (all in ANALYSIS/MASTER):
- MASTER_DATASET_STATISTICS.json
- MASTER_DATASET_INVENTORY.csv      (UTF-8 BOM, ';')
- MASTER_TASK_DATASET_MATRIX.csv    (UTF-8 BOM, ';')
- MASTER_LANGUAGE_COVERAGE.csv      (UTF-8 BOM, ';')
"""
import os, json, csv, math

ROOT = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT"
MASTER = os.path.join(ROOT, "ANALYSIS", "MASTER")
OUT = os.path.join(MASTER, "output")

def load(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return json.load(f)

ud = load("ud_stats.json")
ner = load("ner_stats_v2.json")
cls = load("classification_stats.json")
emb = load("embeddings_stats_v2.json")
summ = load("summarization_stats.json")
tr = load("translation_stats.json")
fleurs = load("fleurs_stats.json")
libri = load("librispeech_stats.json")
dvoice = load("dvoice_stats.json")
pdf = load("pdf_stats.json")

def clean(o):
    """Replace NaN/Inf with None recursively."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o

# ---------- totals ----------
pos = {"Arabic-PADT": {"sentences": 0, "tokens": 0, "mwt": 0, "empty": 0},
       "English-EWT": {"sentences": 0, "tokens": 0, "mwt": 0, "empty": 0},
       "French-GSD": {"sentences": 0, "tokens": 0, "mwt": 0, "empty": 0}}
for name, ds in ud["datasets"].items():
    for sp, s in ds["splits"].items():
        pos[name]["sentences"] += s["sentences"]
        pos[name]["tokens"] += s["tokens"]
        pos[name]["mwt"] += s["multiword_tokens"]
        pos[name]["empty"] += s["empty_nodes"]

emb_tot = {"MIRACL_rows": sum(v["rows"] for v in emb["MIRACL"].values()),
           "MIRACL_unique_triplets": sum(v["unique_triplets"] for v in emb["MIRACL"].values()),
           "MIRACL_unique_anchors": sum(v["unique_anchors"] for v in emb["MIRACL"].values()),
           "WikiMatrix_pairs": sum(v["rows"] for v in emb["WikiMatrix"].values()),
           "STS17_pairs": sum(v["rows"] for v in emb["STS17"].values())}

ner_tot = {
    "files": 1 + len(ner["AdminSet-NER"]) + len(ner["FrenchNER 4 Entities"]) + len(ner["OpenNER 1.0"]),
    "tokens": ner["TOTAL_TOKENS_ALL_NER"],
    "ANERCorp_tokens": ner["ANERCorp"]["rows_tokens"],
    "AdminSet_tokens": sum(v["tokens"] for v in ner["AdminSet-NER"].values()),
    "FrenchNER_tokens": sum(v["tokens"] for v in ner["FrenchNER 4 Entities"].values()),
    "OpenNER_tokens": ner["TOTAL_OPENNER_TOKENS"],
    "WikiANN_present": False,
}

summ_tot = {
    "XSum_rows": sum(summ[k]["rows"] for k in summ if k.startswith("XSum/")),
    "CNN_rows_loaded": sum(v["rows"] for v in summ["CNN_DailyMail"].values()),
    "CNN_rows_unique": sum(v["rows"] for v in summ["CNN_DailyMail"].values()) - 95704,
    "XLSum_rows": sum(summ[k]["rows"] for k in summ if k.startswith("XLSum_AR/")),
}
summ_tot["total_loaded"] = summ_tot["XSum_rows"] + summ_tot["CNN_rows_loaded"] + summ_tot["XLSum_rows"]
summ_tot["total_unique"] = summ_tot["XSum_rows"] + summ_tot["CNN_rows_unique"] + summ_tot["XLSum_rows"]

speech_tot = {
    "FLEURS_files": len(fleurs),
    "FLEURS_hours": round(sum(v["duration_hours_at_16k"] for v in fleurs.values()), 3),
    "FLEURS_rows": sum(v["rows"] for v in fleurs.values()),
    "LibriSpeech_hours": round(sum(v["hours"] for v in libri.values()), 3),
    "LibriSpeech_flac": sum(v["flac_files"] for v in libri.values()),
    "DVOICE_hours_total": dvoice["wav_total_hours"],
    "DVOICE_hours_original": dvoice["prefix_hours_all_wav"].get("original"),
    "DVOICE_wav": dvoice["n_wav"],
    "DVOICE_csv_rows": dvoice["csv_total_rows"],
}
speech_tot["total_audio_hours"] = round(speech_tot["FLEURS_hours"] + speech_tot["LibriSpeech_hours"] + speech_tot["DVOICE_hours_total"], 3)

cls_tot = {"rows_total": cls["Arabic News Classification"]["rows"] + cls["Multilingual Document Classification"]["rows"],
           "Arabic News_rows": cls["Arabic News Classification"]["rows"],
           "Multilingual_rows": cls["Multilingual Document Classification"]["rows"],
           "Multilingual_languages": cls["Multilingual Document Classification"]["n_languages"]}

pdf_tot = {"DocLayNet_pdfs": pdf["DocLayNet_extra"]["pdf_files"],
           "DocLayNet_json": pdf["DocLayNet_extra"]["json_files"],
           "GovDocs1_pdfs": pdf["GovDocs1_sample"]["pdf_files"],
           "PubLayNet_present": False}

facts = clean({
    "meta": {
        "projet": "PDF NLP Assistant",
        "date": "2026-12-12",
        "methode": "Lecture directe des fichiers réels (parquet/zip/tar.gz) sans extraction permanente, sans entraînement",
        "note": "Chiffres mesurés; toute valeur non mesurable est marquée Non vérifié",
    },
    "volumes": {
        "DATASETS_octets": 29656256883,
        "DATASETS_Go": round(29656256883 / 1024**3, 3),
        "fichiers": 10069,
    },
    "totaux": {"POS_UD": pos, "Embeddings": emb_tot, "NER": ner_tot,
               "Summarization": summ_tot, "Speech": speech_tot,
               "Classification": cls_tot, "PDF": pdf_tot,
               "Translation": {"FLORES_dev_rows": tr["FLORES-200"]["dev"]["rows"],
                                "FLORES_devtest_rows": tr["FLORES-200"]["devtest"]["rows"],
                                "MultiUN_ar_en_rows": tr["MultiUN"]["train-00000-of-00009.parquet"]["rows"],
                                "MultiUN_ar_fr_rows": tr["MultiUN"]["train-00000-of-00010.parquet"]["rows"],
                                "MultiUN_total_pairs": tr["MultiUN"]["train-00000-of-00009.parquet"]["rows"] + tr["MultiUN"]["train-00000-of-00010.parquet"]["rows"],
                                "MultiUN_cross_config_ar_overlap": tr["MultiUN"]["cross_config_ar_overlap"]}},
    "par_domaine": {
        "Summarization": summ,
        "Translation": tr,
        "NER": ner,
        "Classification": cls,
        "Embeddings": emb,
        "POS_Tagging": {k: {"totals": pos[k], "splits": ud["datasets"][k]["splits"],
                            "cross_split_duplicates": ud["datasets"][k]["cross_split_duplicates"],
                            "within_split_duplicate_sentences": ud["datasets"][k]["within_split_duplicate_sentences"]}
                        for k in ud["datasets"]},
        "Dependency_Parsing": {k: {"splits": {sp: {"sentences": s["sentences"], "tokens": s["tokens"], "dep": s["dep"]} for sp, s in ud["datasets"][k]["splits"].items()},
                                  "same_physical_file_as_pos": ud["pos_parsing_identity"][k]["same_file"]} for k in ud["datasets"]},
        "Speech": {"FLEURS": fleurs, "LibriSpeech": libri, "DVOICE": dvoice},
        "PDF_Documents": pdf,
    },
    "licences": {
        "Arabic-PADT": "Héritée de PADT 1.0 (texte de licence présent dans le ZIP, non lu intégralement: Non vérifié)",
        "English-EWT": "CC BY-SA 4.0 (texte présent dans le ZIP)",
        "French-GSD": "CC BY-SA 4.0 (texte présent dans le ZIP)",
        "autres": "Non vérifié (aucun fichier de licence sur disque pour les parquet extraits)",
    },
    "prises_de_position_non_verifiees": [
        "Provenance exacte des exports Hugging Face (noms de dépôts) absente des métadonnées: Non vérifié",
        "Licences des datasets non UD: Non vérifié",
    ],
})
with open(os.path.join(MASTER, "MASTER_DATASET_STATISTICS.json"), "w", encoding="utf-8") as f:
    json.dump(facts, f, ensure_ascii=False, indent=2)
print("WROTE MASTER_DATASET_STATISTICS.json")

# ---------- inventory rows ----------
def human(n):
    for u in ["B", "Ko", "Mo", "Go", "To"]:
        if n < 1024:
            return (f"{n:.2f} {u}" if u != "B" else f"{n} B").replace(".", ",")
        n /= 1024
    return f"{n:.2f} Po".replace(".", ",")

inv = []
def add(task, dataset, fichier, fmt, size, elements, unit, langs, role, statut, notes=""):
    inv.append([task, dataset, fichier, fmt, size, human(size), elements, unit, langs, role, statut, notes])

S = os.path.join(ROOT, "DATASETS")
def sz(rel):
    return os.path.getsize(os.path.join(S, rel))

# Summarization
for sp, fn in [("train", "train.parquet"), ("validation", "validation.parquet"), ("test", "test.parquet")]:
    add("Summarization", "XSum", fn, "Parquet", sz(rf"Summarization\03_XSUM_EN\{fn}"), summ[f"XSum/{sp}"]["rows"], "lignes", "English", sp, "Vérifié")
for fn in sorted(summ["CNN_DailyMail"]):
    st = "Vérifié (doublon exact)" if "(1)" in fn else "Vérifié"
    add("Summarization", "CNN/DailyMail", fn, "Parquet", sz(rf"Summarization\04_CNN_DAILYMAIL_EN\{fn}"), summ["CNN_DailyMail"][fn]["rows"], "lignes", "English", "train/val/test", st,
        "Shard identique à train-00002-of-00003.parquet (SHA-256)" if "(1)" in fn else "")
for sp, fn in [("train", "train.parquet"), ("validation", "validation.parquet"), ("test", "test.parquet")]:
    add("Summarization", "XL-Sum Arabic", fn, "Parquet", sz(rf"Summarization\XL_SUM_ARABIC\{fn}"), summ[f"XLSum_AR/{sp}"]["rows"], "lignes", "Arabic", sp, "Vérifié")

# Translation
for fn in ["dev.parquet", "devtest.parquet"]:
    add("Translation", "FLORES-200", fn, "Parquet", sz(rf"TRANSLATION\FLORES-200\{fn}"), tr["FLORES-200"][fn[:-8] if fn.startswith("dev.") else "devtest"]["rows"], "phrases x 204 langues", "204 langues (dont arb, fra, eng)", "benchmark", "Vérifié")
add("Translation", "MultiUN", "train-00000-of-00009.parquet", "Parquet", sz(r"TRANSLATION\MultiUN\train-00000-of-00009.parquet"), tr["MultiUN"]["train-00000-of-00009.parquet"]["rows"], "paires ar-en", "Arabic-English", "train (shard 1/9)", "Vérifié (incomplet)", "1 shard sur 9")
add("Translation", "MultiUN", "train-00000-of-00010.parquet", "Parquet", sz(r"TRANSLATION\MultiUN\train-00000-of-00010.parquet"), tr["MultiUN"]["train-00000-of-00010.parquet"]["rows"], "paires ar-fr", "Arabic-French", "train (shard 1/10)", "Vérifié (incomplet)", "1 shard sur 10")

# NER
add("NER", "ANERCorp", "test-00000-of-00001-245173671c05c71a (2).parquet", "Parquet", sz(r"NER\ANERCorp\test-00000-of-00001-245173671c05c71a (2).parquet"), ner["ANERCorp"]["rows_tokens"], "tokens", "Arabic", "test", "Vérifié", "token-level, pas de frontières de phrases")
opmap = {
    "train-00000-of-00001.parquet": "arabe", "dev-00000-of-00001.parquet": "arabe", "test-00000-of-00001.parquet": "arabe",
    "train-00000-of-00001 (2).parquet": "anglais", "dev-00000-of-00001 (1).parquet": "anglais", "test-00000-of-00001 (2).parquet": "anglais",
    "train-00000-of-00001 (1).parquet": "roumain", "test-00000-of-00001 (1).parquet": "roumain",
}
for fn, lang in opmap.items():
    v = ner["OpenNER 1.0"][fn]
    add("NER", "OpenNER 1.0", fn, "Parquet", sz(rf"NER\OpenNER 1.0\{fn}"), v["tokens"], "tokens", lang.capitalize(), fn.split("-")[0], "Vérifié",
        f"{v['sentences']} phrases; {v['labels_present']} labels utilisés")
for fn in ner["AdminSet-NER"]:
    v = ner["AdminSet-NER"][fn]
    add("NER", "AdminSet-NER", fn, "Parquet", sz(rf"NER\AdminSet-NER\{fn}"), v["tokens"], "tokens", "French", "non spécifié", "Vérifié", f"{v['segments']} segments")
for fn in ner["FrenchNER 4 Entities"]:
    v = ner["FrenchNER 4 Entities"][fn]
    add("NER", "FrenchNER 4 Entities", fn, "Parquet", sz(rf"NER\FrenchNER 4 Entities\{fn}"), v["tokens"], "tokens", "French", "non spécifié", "Vérifié", f"{v['segments']} segments; sources multinerd/wikiner/multiconer")

# Classification
cn = cls["Arabic News Classification"]; ml = cls["Multilingual Document Classification"]
add("Classification", "Arabic News Classification", "0000.parquet", "Parquet", sz(r"CLASSIFICATION\Arabic News Classification\0000.parquet"), cn["rows"], "documents", "Arabic", "aucun split", "Vérifié", f"{cn['n_categories']} classes équilibrées")
add("Classification", "Multilingual Document Classification", "0000.parquet", "Parquet", sz(r"CLASSIFICATION\Multilingual Document Classification\0000.parquet"), ml["rows"], "documents", f"{ml['n_languages']} langues (dont ary, arz, ars, arb, fra; pas eng)", "aucun split", "Vérifié", "25 colonnes de métadonnées; labels primaires/secondaires")

# Embeddings
for fn in sorted(os.listdir(os.path.join(S, "EMBEDDINGS", "MIRACL"))):
    cfg = next(c for c in emb["MIRACL"] if fn in emb["MIRACL"][c]["files"])
    add("Embeddings", f"MIRACL ({cfg})", fn, "Parquet", sz(rf"EMBEDDINGS\MIRACL\{fn}"), emb["MIRACL"][cfg]["per_file"][fn]["rows"], "triplets (anchor, positive, negative)", cfg, "train", "Vérifié")
for fn in emb["WikiMatrix"]:
    add("Embeddings", "WikiMatrix", fn, "Parquet", sz(rf"EMBEDDINGS\WikiMatrix\{fn}"), emb["WikiMatrix"][fn]["rows"], "paires parallèles", "English ↔ multilingue (majoritairement fra)", "train/dev", "Vérifié")
for fn in emb["STS17"]:
    add("Embeddings", "STS17", fn, "JSONL.GZ", sz(rf"EMBEDDINGS\STS17 Crosslingual STS\{fn}"), emb["STS17"][fn]["rows"], "paires de similarité", emb["STS17"][fn]["lang_field"], "benchmark", "Vérifié")

# UD (three physical ZIPs, present twice)
for name, ds in ud["datasets"].items():
    folder = {"Arabic-PADT": "Arabic — UD Arabic-PADT", "English-EWT": "English — UD English-EWT", "French-GSD": "Français — UD French-GSD"}[name]
    z = os.path.join(S, "POS Tagging", folder, [f for f in os.listdir(os.path.join(S, "POS Tagging", folder)) if f.endswith(".zip")][0])
    tot_s = sum(v["sentences"] for v in ds["splits"].values())
    tot_t = sum(v["tokens"] for v in ds["splits"].values())
    add("POS Tagging + Dependency Parsing", f"UD {name}", os.path.basename(z), "ZIP (CoNLL-U)", os.path.getsize(z), tot_t, "tokens (3 splits)", ds["language"], "train/dev/test", "Vérifié",
        f"{tot_s} phrases; copie identique dans DATASETS/parsing (même SHA-256; comptée une fois)")

# Speech
for fn, v in fleurs.items():
    lang = list(v["languages"])[0]
    add("Speech ASR", "FLEURS", fn, "Parquet (Audio)", sz(rf"Speech\FLEURS\{fn}"), v["rows"], "utterances", lang, fn.split("-")[0], "Vérifié",
        f"{v['duration_hours_at_16k']} h; 16 kHz")
for fn, v in libri.items():
    add("Speech ASR", "LibriSpeech", fn, "TAR.GZ (FLAC)", sz(rf"Speech\LibriSpeech\{fn}"), v["flac_files"], "fichiers FLAC", "English", fn.split("-")[0] + "-" + fn.split("-")[1], "Vérifié",
        f"{v['hours']} h; 16 kHz mono 16 bits; transcriptions 100%")
add("Speech ASR", "DVOICE v2.0 Darija", "v2.0.darija.tar.gz", "TAR.GZ (WAV+TSV)", sz(r"Speech\DVOICE v2.0 Darija\v2.0.darija.tar.gz"), dvoice["n_wav"], "fichiers WAV", "Darija marocaine", "train/dev/test (CSV)", "Vérifié",
    f"{dvoice['wav_total_hours']} h audio; {dvoice['csv_total_rows']} lignes CSV; 6 variantes d'augmentation; fuite par clip de base entre splits")

# PDF
add("PDF Documents", "DocLayNet", "DocLayNet_extra.zip", "ZIP (PDF+JSON)", sz(r"PDF DOCUMENTS\DocLayNet\DocLayNet_extra.zip"), pdf["DocLayNet_extra"]["pdf_files"], "PDF", "Non vérifié", "aucun split", "Vérifié",
    f"{pdf['DocLayNet_extra']['json_files']} JSON de cellules texte; {pdf['DocLayNet_extra']['json_pdf_matched']} pages PDF appariées; pas de catégories de layout dans l'échantillon")
add("PDF Documents", "GovDocs1", "03_GOVDOCS1_SAMPLE/sample/*.pdf", "PDF", pdf["GovDocs1_sample"]["total_bytes"], pdf["GovDocs1_sample"]["pdf_files"], "PDF", "Non vérifié", "aucun split", "Vérifié",
    f"échantillon: médiane {pdf['GovDocs1_sample']['pages_stats']['median']} pages, {pdf['GovDocs1_sample']['with_extractable_text_first3_pages']}/200 avec texte extractible")

with open(os.path.join(MASTER, "MASTER_DATASET_INVENTORY.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["Tache", "Dataset", "Fichier", "Format", "Octets", "Taille", "Elements", "Unite", "Langues", "Role", "Statut", "Remarques"])
    w.writerows(inv)
print("WROTE MASTER_DATASET_INVENTORY.csv rows=", len(inv))

# ---------- task/dataset matrix ----------
tasks = [
    ["Summarization", "XSum (principal EN)", "CNN/DailyMail, XL-Sum Arabic", "XSum train, CNN/DM train (sans doublon)", "XSum validation", "XSum test", "Aucun benchmark externe", "CNN train-00002-of-00003 (1) (copie exacte)", "English", "READY WITH LIMITATIONS"],
    ["Translation", "MultiUN (ar-en, ar-fr)", "FLORES-200 (benchmark)", "MultiUN shards présents", "FLORES dev", "FLORES devtest", "FLORES-200", "Tatoeba (absent)", "Arabic, French, English", "READY WITH LIMITATIONS"],
    ["NER", "OpenNER 1.0 (arabe: main)", "ANERCorp (ar), OpenNER (2) (en), AdminSet-NER (fr), FrenchNER 4 Entities (fr)", "OpenNER main train, OpenNER (2) train, AdminSet, FrenchNER", "OpenNER dev", "OpenNER test", "ANERCorp test (externe arabe)", "WikiANN (absent), Europeana (absent), OpenNER (1) (roumain/mixte)", "Arabic, French, English", "READY WITH LIMITATIONS"],
    ["Classification", "Multilingual Document Classification", "Arabic News Classification", "Multilingual (document type/domain)", "À construire (aucun split officiel)", "À construire (aucun split officiel)", "Aucun", "Silent Witness (absent du disque)", "Arabic, French (pas d'anglais natif)", "READY WITH LIMITATIONS"],
    ["Embeddings", "MIRACL", "WikiMatrix, STS17 (benchmark)", "MIRACL train (ar/en/fr)", "Aucun split officiel", "STS17 (benchmark de similarité)", "STS17", "Aucun", "Arabic, French, English", "READY WITH LIMITATIONS"],
    ["POS Tagging", "UD Arabic-PADT / UD English-EWT / UD French-GSD (un par langue)", "Aucun", "UD train", "UD dev", "UD test", "Aucun", "Aucun", "Arabic, French, English", "READY"],
    ["Dependency Parsing", "UD Arabic-PADT / UD English-EWT / UD French-GSD (mêmes fichiers que POS)", "Aucun", "UD train", "UD dev", "UD test", "Aucun", "Aucun", "Arabic, French, English", "READY"],
    ["Constituency Parsing", "Aucun", "Aucun", "Aucun", "Aucun", "Aucun", "Aucun", "Aucun", "Aucun", "NOT READY"],
    ["Speech ASR", "FLEURS (ar_eg, fr_fr, en_us)", "LibriSpeech (en, propre), DVOICE (darija)", "FLEURS train, LibriSpeech train-clean-100, DVOICE train", "FLEURS validation, LibriSpeech dev-clean", "FLEURS test, LibriSpeech test-clean, DVOICE test", "LibriSpeech test-clean", "Aucun", "Arabic (égyptien), Darija, French, English", "READY WITH LIMITATIONS"],
    ["Speech TTS", "Aucun dataset TTS dédié", "Corpus ASR (audio+transcription) réutilisables pour expérience TTS", "Non défini", "Non défini", "Non défini", "Aucun", "Aucun", "Arabic, Darija, French, English", "NOT READY"],
    ["PDF Documents", "DocLayNet_extra (PDF+cellules texte)", "GovDocs1 sample (PDF sans annotations)", "Non défini", "Non défini", "Non défini", "Aucun", "PubLayNet (dossier vide)", "Non vérifié", "READY WITH LIMITATIONS"],
]
with open(os.path.join(MASTER, "MASTER_TASK_DATASET_MATRIX.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["Task", "Dataset_principal", "Secondaire", "Training", "Validation", "Testing", "Benchmark", "A_exclure", "Langues", "Statut"])
    w.writerows(tasks)
print("WROTE MASTER_TASK_DATASET_MATRIX.csv rows=", len(tasks))

# ---------- language coverage ----------
LC = "FULLY COVERED"; PC = "PARTIALLY COVERED"; EO = "EVALUATION ONLY"; NA = "NOT AVAILABLE"; NV = "NOT VERIFIED"
lang = [
    ["Summarization", PC, NA, NA, LC, "Arabe: XL-Sum uniquement (news). Français: aucun dataset. Anglais: XSum + CNN/DailyMail. Darija: aucun."],
    ["Translation", LC, NA, PC, PC, "Arabic: MultiUN ar-en/ar-fr + FLORES. French: FLORES fra + MultiUN ar-fr (1 shard). English: FLORES eng + MultiUN ar-en (1 shard). Darija: absent."],
    ["NER", LC, NA, PC, PC, "Arabic: OpenNER main + ANERCorp. French: AdminSet 52 981 tok + FrenchNER 1 427 194 tok (sources hétérogènes). English: OpenNER (2) 254 820 tok; dev (1) anglais. Darija: absent."],
    ["Classification", LC, NA, PC, NA, "Arabic: Arabic News 28 000 + 4 variantes arabes x1 000 dans Multilingual. French: 1 000 lignes fra_Latn. English: aucune colonne eng (translated seulement). Darija: absent."],
    ["Embeddings", PC, NA, PC, LC, "Arabic: MIRACL ar 621 700 + STS17 ar-ar/en-ar (eval). French: MIRACL fr 232 100 + STS17 fr-en (eval) + WikiMatrix. English: MIRACL en 789 900 + STS17 en-en + WikiMatrix. Darija: absent."],
    ["POS Tagging", LC, NA, LC, LC, "UD PADT (ar), GSD (fr), EWT (en). Darija: absent."],
    ["Dependency Parsing", LC, NA, LC, LC, "Mêmes fichiers UD que POS; pas de constituency parsing."],
    ["Speech ASR", PC, LC, LC, LC, "Arabic: FLEURS ar_eg = arabe égyptien (pas MSA, pas darija). Darija: DVOICE. French: FLEURS fr_fr. English: LibriSpeech + FLEURS en_us."],
    ["Speech TTS", NV, NV, NV, NV, "Aucun dataset TTS dédié; ASR corpus non automatiquement suffisant pour TTS; qualité/suitabilité Non vérifié."],
    ["PDF Documents", NV, NA, NV, PC, "DocLayNet/GovDocs1: langue des PDF non vérifiée. Anglais partiellement (GovDocs1 majoritairement anglophone, non mesuré). Aucune annotation layout supervisée dans DocLayNet_extra."],
]
with open(os.path.join(MASTER, "MASTER_LANGUAGE_COVERAGE.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["Task", "Arabic", "Darija", "French", "English", "Justification"])
    w.writerows(lang)
print("WROTE MASTER_LANGUAGE_COVERAGE.csv rows=", len(lang))
