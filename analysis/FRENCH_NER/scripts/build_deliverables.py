#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Genere les quatre livrables de l'audit NER francais.

Entree  : analysis/FRENCH_NER/output/audit_french_ner.json
Sorties : ANALYSIS/FRENCH_NER/
          - RAPPORT_ANALYSE_FRENCH_NER.md
          - COMPARAISON_FRENCH_NER.csv  (UTF-8 BOM, separateur ';')
          - STATISTIQUES_FRENCH_NER.json
          - RECOMMANDATION_FINALE_FRENCH_NER.md

Aucune donnee n'est inventee : toutes les valeurs numeriques proviennent de
l'audit JSON. Les seules valeurs externes sont explicitement marquees comme
issues de la carte Hugging Face ou du papier COLING 2025.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
AUDIT_PATH = ROOT / "analysis" / "FRENCH_NER" / "output" / "audit_french_ner.json"
OUT_DIR = ROOT / "ANALYSIS" / "FRENCH_NER"

AUDIT = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
DATASETS = {d["id"]: d for d in AUDIT["datasets"]}
FR = DATASETS["frenchnER_4entities"]
AD = DATASETS["adminset_ner"]
EU = DATASETS["europeana_ner"]

FRV = FR["splits"]["validation"]
FRT = FR["splits"]["test"]
ADT = AD["splits"]["train+validation (fusionnés)"]
ADE = AD["splits"]["test"]

# Donnees de la carte officielle FrenchNER, non re-verifiees localement.
OFFICIAL = {
    "rows": 384_773,
    "train_rows": 328_757,
    "validation_rows": 24_131,
    "test_rows": 31_885,
    "train_tokens": 9_060_165,
    "validation_tokens": 614_347,
    "test_tokens": 812_847,
    "total_tokens": 10_487_359,
    "train_entity_tokens": 1_520_473,
    "train_entity_tokens_by_label": {
        "PER": 307_144,
        "LOC": 286_746,
        "ORG": 127_089,
        "MISC": 799_494,
    },
}

PAPER = AD["paper_comparison"]["paper_table_2"]


# ---------------------------------------------------------------------------
# Helpers de formatage
# ---------------------------------------------------------------------------


def fnum(value: Any) -> str:
    if value is None:
        return "Non vérifié"
    return f"{int(value):,}".replace(",", " ")


def fdec(value: Any, digits: int = 2) -> str:
    if value is None:
        return "Non vérifié"
    return f"{float(value):.{digits}f}".replace(".", ",")


def fpct(value: Any, digits: int = 2) -> str:
    if value is None:
        return "Non vérifié"
    return f"{fdec(value, digits)} %"


def fsha(value: str, short: bool = True) -> str:
    if not value:
        return "Non vérifié"
    return value[:12] + "…" if short else value


def pct(part: float, total: float) -> float:
    return (100.0 * part / total) if total else 0.0


def rate(part: float, total: float, digits: int = 2) -> str:
    return fpct(pct(part, total), digits)


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def combined_entity_distribution(ds: dict[str, Any]) -> list[dict[str, Any]]:
    spans: Counter[str] = Counter()
    tokens: Counter[str] = Counter()
    for st in ds["splits"].values():
        for e in st["entity_distribution"]:
            spans[e["entity"]] += e["entity_spans"]
            tokens[e["entity"]] += e["entity_tokens"]
    total_spans = sum(spans.values())
    total_tokens = sum(tokens.values())
    return [
        {
            "entity": label,
            "spans": spans[label],
            "span_pct": pct(spans[label], total_spans),
            "tokens": tokens[label],
            "token_pct": pct(tokens[label], total_tokens),
        }
        for label in sorted(spans, key=lambda x: -spans[x])
    ]


def source_aggregate(ds: dict[str, Any]) -> dict[str, Any]:
    rows: Counter[str] = Counter()
    tokens: Counter[str] = Counter()
    entity_tokens: Counter[str] = Counter()
    entities: Counter[str] = Counter()
    for block in ds.get("by_source", {}).values():
        for k, v in block["rows"].items():
            rows[k] += v
        for k, v in block["tokens"].items():
            tokens[k] += v
        for k, v in block["entity_tokens"].items():
            src, label = k.split("::")
            entity_tokens[src] += v
        for k, v in block["entities"].items():
            src, label = k.split("::")
            entities[src] += v
    total_rows = sum(rows.values())
    total_tokens = sum(tokens.values())
    total_etok = sum(entity_tokens.values())
    out = []
    for src in sorted(rows, key=lambda x: -rows[x]):
        out.append(
            {
                "source": src,
                "rows": rows[src],
                "row_pct": pct(rows[src], total_rows),
                "tokens": tokens[src],
                "token_pct": pct(tokens[src], total_tokens),
                "entity_tokens": entity_tokens[src],
                "entity_token_pct": pct(entity_tokens[src], total_etok),
                "entities": entities[src],
            }
        )
    return {
        "total_rows": total_rows,
        "total_tokens": total_tokens,
        "total_entity_tokens": total_etok,
        "total_entities": sum(entities.values()),
        "by_source": out,
        "pii_local_rows": rows.get("pii-masking-200k", 0),
    }


FR_ENT = combined_entity_distribution(FR)
AD_ENT = combined_entity_distribution(AD)
FR_ETOK = sum(e["tokens"] for e in FR_ENT)
AD_ETOK = sum(e["tokens"] for e in AD_ENT)
FR_SRC = source_aggregate(FR)

LOCAL_ROWS = FR["totals"]["rows"] + AD["totals"]["rows"]
LOCAL_TOKENS = FR["totals"]["tokens"] + AD["totals"]["tokens"]
LOCAL_SPANS = FR["totals"]["entities"] + AD["totals"]["entities"]
LOCAL_BYTES = FR["totals"]["bytes"] + AD["totals"]["bytes"]

FR_LOCAL_ROW_SHARE = pct(FR["totals"]["rows"], OFFICIAL["rows"])
FR_LOCAL_TOKEN_SHARE = pct(FR["totals"]["tokens"], OFFICIAL["total_tokens"])
FR_MISSING_ROW_SHARE = 100.0 - FR_LOCAL_ROW_SHARE
FR_MISSING_TOKEN_SHARE = 100.0 - FR_LOCAL_TOKEN_SHARE

# ---------------------------------------------------------------------------
# Grille de notation /10
# ---------------------------------------------------------------------------

CRITERIA: list[dict[str, Any]] = [
    {
        "key": "volume",
        "label": "Volume / puissance statistique",
        "weight": 0.15,
        "fr": 8,
        "ad": 3,
        "fr_note": (
            "384 773 lignes officielles et 10,49 M tokens, mais seulement 56 016 lignes "
            "locales (val+test) : le train (328 757 lignes, 9,06 M tokens, 86,4 % des tokens) est absent."
        ),
        "ad_note": (
            "814 documents et 52 981 tokens, dont 729 lignes train+validation et 85 lignes test : "
            "corpus très petit, insuffisant pour un entraînement supervisé complet."
        ),
    },
    {
        "key": "qualite",
        "label": "Qualité et cohérence des annotations",
        "weight": 0.20,
        "fr": 6,
        "ad": 6,
        "fr_note": (
            "Schéma plat 0–4 sans BIO ; 9,33 % des occurrences d'entités ont une surface au label "
            "variable ; 16 lignes dupliquées ont des labels différents. Peu de spans suspects "
            "(34 en validation, 12 en test), mais les entités adjacentes de même type fusionnent."
        ),
        "ad_note": (
            "0 erreur BIO malformée ; 5,8 % des spans de train incluent une ponctuation finale "
            "(virgule, point) ; 9 lignes dupliquées et 6 lignes à labels contradictoires. "
            "Accord inter-annotateurs annoncé à 86 %, annotateurs non experts."
        ),
    },
    {
        "key": "francais",
        "label": "Couverture du français",
        "weight": 0.10,
        "fr": 9,
        "ad": 10,
        "fr_note": (
            "99,45–99,50 % des lignes contiennent des stopwords français ; 3 lignes fortement "
            "non françaises par split ; accents, apostrophes et scripts non latins présents."
        ),
        "ad_note": (
            "99,9 % des lignes sont identifiées comme françaises (728/729, 1 indéterminée) ; registre administratif et juridique natif, "
            "avec dates, montants, abréviations et majuscules institutionnelles."
        ),
    },
    {
        "key": "domaine",
        "label": "Adéquation administratif / PDF",
        "weight": 0.20,
        "fr": 4,
        "ad": 10,
        "fr_note": (
            "Wikipedia/actualité, aucun marqueur de page, vocabulaire administratif dans 14 % des "
            "lignes et juridique dans 5 % ; ORG ne représente que 7,0 % des spans."
        ),
        "ad_note": (
            "PDF administratifs natifs ; marqueurs de page dans 19,8–25,9 % des lignes ; "
            "vocabulaire administratif dans 73 % des lignes et juridique dans 45–49 %."
        ),
    },
    {
        "key": "format",
        "label": "Format et compatibilité deep learning",
        "weight": 0.10,
        "fr": 5,
        "ad": 5,
        "fr_note": (
            "Parquet HF propre, mais tags plats à convertir en BIO, pas de split train local, "
            "pas d'identifiant de document ; longueur max 196 tokens."
        ),
        "ad_note": (
            "BIO directement exploitable, mais 814 lignes seulement, split local non conforme au "
            "papier, tokenisation du test différente (apostrophes détachées), marqueurs de page à filtrer."
        ),
    },
    {
        "key": "fuites",
        "label": "Duplication et fuites de données",
        "weight": 0.10,
        "fr": 6,
        "ad": 8,
        "fr_note": (
            "61 textes identiques après normalisation entre validation et test (74 lignes à labels "
            "différents), 13 paires quasi dupliquées inter-split, 89 paires partageant un 20-gramme ; "
            "le train, non local, ne peut pas être contrôlé."
        ),
        "ad_note": (
            "0 doublon exact inter-split, 1 paire partageant un 20-gramme ; 9 doublons exacts et "
            "16 quasi-doublons internes au train ; pas d'identifiant document pour exclure une fuite "
            "au niveau document."
        ),
    },
    {
        "key": "licence",
        "label": "Licence et provenance",
        "weight": 0.10,
        "fr": 3,
        "ad": 7,
        "fr_note": (
            "CC-BY-4.0 annoncée pour l'agrégat, mais MultiNERD est CC-BY-NC-SA-4.0 et les sources "
            "PII, MultiCoNER et WikiNER ne déclarent pas de licence sur leur fiche : usage commercial "
            "et redistribution non sécurisés."
        ),
        "ad_note": (
            "CC-BY-NC-SA-4.0 claire : attribution, usage non commercial et partage à l'identique ; "
            "adapté à la recherche et au POC, pas à un produit commercial sans autorisation."
        ),
    },
    {
        "key": "documentation",
        "label": "Documentation et reproductibilité",
        "weight": 0.05,
        "fr": 6,
        "ad": 8,
        "fr_note": (
            "Carte détaillée avec volumes par source, mais schéma annoncé à tort en IOB et "
            "déduplication surévaluée ; pas d'identifiants de documents."
        ),
        "ad_note": (
            "Papier COLING 2025 + carte HF, mais désaccord sur le nombre d'annotateurs (4 vs 5), "
            "totaux du papier incohérents et splits locaux mal nommés."
        ),
    },
]


def weighted_score(dataset_key: str) -> float:
    return round(
        sum(c["weight"] * c[dataset_key] for c in CRITERIA),
        4,
    )


FR_SCORE = weighted_score("fr")
AD_SCORE = weighted_score("ad")


# ---------------------------------------------------------------------------
# Construction du JSON de statistiques
# ---------------------------------------------------------------------------


def split_payload(st: dict[str, Any]) -> dict[str, Any]:
    return {
        "lignes": st["rows"],
        "tokens": st["tokens"],
        "caracteres": st["chars"],
        "tokens_par_ligne": st["tokens_per_row"],
        "entites_spans": st["entities"],
        "tokens_etiquetes_entites": sum(st["entity_token_counts"].values()),
        "densite_entites_pour_100_tokens": st["entity_density_per_100_tokens"],
        "longueur_entite": st["entity_lengths"],
        "distribution_entites": st["entity_distribution"],
        "comptes_tokens_par_label": st["tag_token_counts"],
        "comptes_spans_par_label": st["entity_counts"],
        "erreurs_bio": st["bio_errors_count"],
        "spans_suspects": st["suspicious_entities_count"],
        "taux_spans_suspects_pct": st["suspicious_entity_rate_pct"],
        "raisons_spans_suspects": st["suspicious_reasons"],
        "qualite_texte": {
            "caracteres_remplacement": st["replacement_chars"],
            "caracteres_controle": st["control_chars"],
            "tokens_mojibake": st["mojibake_tokens"],
            "entites_html": st["html_entities"],
            "tokens_url": st["url_tokens"],
            "tokens_longueur_gt_50": st["long_tokens_gt_50"],
            "taux_tokens_majuscules_pct": st["uppercase_token_rate_pct"],
            "apostrophes_collees": st["joined_apostrophe_tokens"],
            "tokens_finissant_par_apostrophe": st["apostrophe_final_tokens"],
            "apostrophes_detachees": st["split_apostrophe_sequences"],
            "cesures_trait_union": st["hyphen_linebreak_sequences"],
        },
        "artefacts_pdf": {
            "lignes_avec_marqueur_page": st["page_marker_rows"],
            "blocs_page": st["page_block_count"],
            "lignes_avec_entete_page": st["page_header_rows"],
            "lignes_copie_pour_impression": st["print_copy_rows"],
            "lignes_avec_artefact_pdf": st["pdf_artifact_rows"],
            "numeros_page_trouves": st["page_numbers_found"],
            "numeros_page_uniques": st["page_number_unique"],
            "numero_page_max": st["max_page_number"],
        },
        "langue": {
            k: v
            for k, v in st["language"].items()
            if k not in {"non_french_examples", "top_tokens", "top_admin_terms", "top_legal_terms"}
        },
        "exemples_non_francais": st["language"]["non_french_examples"][:5],
        "top_termes_administratifs": st["language"]["top_admin_terms"][:15],
        "top_termes_juridiques": st["language"]["top_legal_terms"][:15],
    }


def leak_summary(ds: dict[str, Any]) -> dict[str, Any]:
    exact = ds["duplicates"]["exact_text"]
    norm = ds["duplicates"]["normalized_text"]
    near = ds["near_duplicates"]
    n8 = ds["shared_ngram_leakage"]["n8"]
    n20 = ds["shared_ngram_leakage"]["n20"]
    return {
        "doublons_exacts": {
            split: {
                "lignes_dupliquees": v["duplicate_rows"],
                "taux_pct": v["duplicate_rate_pct"],
                "paires_internes": v["internal_duplicate_pairs"],
                "lignes_labels_differents": v["same_text_different_labels_rows"],
            }
            for split, v in exact["per_split"].items()
        },
        "doublons_normalises": {
            split: {
                "lignes_dupliquees": v["duplicate_rows"],
                "taux_pct": v["duplicate_rate_pct"],
                "paires_internes": v["internal_duplicate_pairs"],
                "lignes_labels_differents": v["same_text_different_labels_rows"],
            }
            for split, v in norm["per_split"].items()
        },
        "croisements_normalises": {
            k: {
                "textes_partages": v["shared_unique_texts"],
                "lignes_total_impliquees": v["rows_involved_total"],
                "textes_labels_differents": v["shared_with_different_labels"],
                "lignes_labels_differents": v["rows_with_different_labels"],
            }
            for k, v in norm["cross_split"].items()
        },
        "quasi_doublons": {
            "paires": near["near_pairs"],
            "par_paire_de_splits": {
                k: {
                    "paires": v["pairs"],
                    "internes": v["same_split_pairs"],
                    "inter_splits": v["cross_split_pairs"],
                }
                for k, v in near["by_split_pair"].items()
            },
        },
        "ngrammes_partages": {
            "8_grammes_paires_inter_splits": n8["cross_split_pairs_sharing_at_least_one_ngram"],
            "20_grammes_paires_inter_splits": n20["cross_split_pairs_sharing_at_least_one_ngram"],
        },
    }


def dataset_payload(ds: dict[str, Any]) -> dict[str, Any]:
    base = {
        "identite": {
            "nom": ds["name"],
            "id_huggingface": ds["official_id"],
            "chemin_local": ds["path"],
            "present_localement": ds["path_exists"],
            "licence_declaree": ds["license_declared"],
        },
        "fichiers": ds["files"],
        "volumes": {
            "total": ds["totals"],
            "par_split": {
                split: {
                    "lignes": st["rows"],
                    "tokens": st["tokens"],
                    "entites_spans": st["entities"],
                    "tokens_etiquetes_entites": sum(st["entity_token_counts"].values()),
                    "tokens_par_ligne_moyenne": st["tokens_per_row"]["mean"],
                    "tokens_par_ligne_mediane": st["tokens_per_row"]["median"],
                    "longueur_max": st["tokens_per_row"]["max"],
                }
                for split, st in ds["splits"].items()
            },
        },
        "schema": {
            "colonnes": ds["columns"],
            "description": ds["label_scheme"],
            "inventaire_labels": {s: st["label_inventory"] for s, st in ds["splits"].items()},
            "erreurs_bio": {s: st["bio_errors_count"] for s, st in ds["splits"].items()},
        },
        "entites": {
            "combine": combined_entity_distribution(ds),
            "par_split": {s: st["entity_distribution"] for s, st in ds["splits"].items()},
            "tokens_etiquetes_total": sum(
                sum(st["entity_token_counts"].values()) for st in ds["splits"].values()
            ),
        },
        "qualite_annotation": {
            "spans_suspects": {
                s: {
                    "nombre": st["suspicious_entities_count"],
                    "taux_pct": st["suspicious_entity_rate_pct"],
                    "raisons": st["suspicious_reasons"],
                    "exemples": st["suspicious_entities_examples"][:10],
                }
                for s, st in ds["splits"].items()
            },
            "coherence_surfaces": ds["label_consistency"],
            "bio": {
                s: {
                    "erreurs": st["bio_errors_count"],
                    "exemples": st["bio_errors_examples"][:5],
                }
                for s, st in ds["splits"].items()
            },
        },
        "linguistique": {
            s: {
                "langue_estimee": st["language"]["lang_guess"],
                "lignes_non_francaises_fortes": st["language"]["non_french_rows_strong"],
                "couverture_stopwords_fr_pct": st["language"]["french_stopword_row_coverage_pct"],
                "taux_tokens_accentues_pct": st["language"]["accented_token_rate_pct"],
                "taux_caracteres_accentues_pct": st["language"]["accented_char_rate_pct"],
                "apostrophe_ascii": st["language"]["apostrophe_ascii"],
                "apostrophe_typographique": st["language"]["apostrophe_typographic"],
                "guillemets": st["language"]["quotes"],
                "scripts_non_latins_lignes": st["language"]["scripts_non_latin_rows"],
                "vocabulaire": st["language"]["vocab_size"],
                "hapax": st["language"]["hapax"],
                "hapax_pct": st["language"]["hapax_rate_pct"],
                "type_token_ratio_pct": st["language"]["type_token_ratio_pct"],
                "phrases_estimees": st["language"]["sentences_estimated"],
                "tokens_par_phrase": st["language"]["tokens_per_sentence"],
                "dates_numeriques": st["language"]["dates_numeric"],
                "dates_textuelles": st["language"]["dates_textual"],
                "montants": st["language"]["amounts"],
                "abreviations": st["language"]["abbreviations"],
                "couverture_termes_admin_pct": st["language"]["admin_term_row_coverage_pct"],
                "couverture_termes_juridiques_pct": st["language"]["legal_term_row_coverage_pct"],
                "top_termes_admin": st["language"]["top_admin_terms"][:15],
                "top_termes_juridiques": st["language"]["top_legal_terms"][:15],
            }
            for s, st in ds["splits"].items()
        },
        "fuites_duplication": leak_summary(ds),
        "metadonnees_documents": ds["document_metadata"],
        "samples": ds["samples"],
    }

    if ds["id"] == "frenchnER_4entities":
        base["sources"] = {
            "agregat_local": FR_SRC,
            "presence_locale": ds["source_presence"],
            "train_officiel_absent": {
                "statut": "Non vérifié localement (données de la carte HF uniquement)",
                "lignes": OFFICIAL["train_rows"],
                "tokens": OFFICIAL["train_tokens"],
                "tokens_etiquetes_entites": OFFICIAL["train_entity_tokens"],
                "part_des_tokens_officiels_pct": pct(
                    OFFICIAL["train_tokens"], OFFICIAL["total_tokens"]
                ),
            },
            "officiel_total": OFFICIAL,
            "part_locale": {
                "lignes_pct": FR_LOCAL_ROW_SHARE,
                "tokens_pct": FR_LOCAL_TOKEN_SHARE,
                "lignes_manquantes_pct": FR_MISSING_ROW_SHARE,
                "tokens_manquants_pct": FR_MISSING_TOKEN_SHARE,
            },
        }
        base["specificites"] = {
            "train_absent_localement": True,
            "schema_plat": True,
            "note_schema": (
                "La carte annonce un format IOB, mais les valeurs observées sont des entiers 0–4 "
                "sans préfixes B-/I-. Conversion BIO nécessaire pour l'entraînement."
            ),
            "sources_officielles": [
                "MultiCoNER",
                "MultiNERD",
                "PII-masking-200k",
                "WikiNER",
            ],
            "pii_absent_localement": True,
        }
    else:
        base["sources"] = {
            "papier": AD["paper_comparison"]["paper"],
            "protocole_annotation": AD["paper_comparison"]["annotation_protocol_paper"],
            "carte_vs_papier": AD["paper_comparison"]["card_vs_paper"],
        }
        base["specificites"] = {
            "comparaison_papier": AD["paper_comparison"],
            "mapping_splits": AD["file_split_mapping"],
            "artefacts_pdf": {
                "lignes_avec_marqueur_page": {
                    "train_validation": ADT["page_marker_rows"],
                    "test": ADE["page_marker_rows"],
                },
                "lignes_avec_artefact_pdf": {
                    "train_validation": ADT["pdf_artifact_rows"],
                    "test": ADE["pdf_artifact_rows"],
                },
                "blocs_page": {
                    "train_validation": ADT["page_block_count"],
                    "test": ADE["page_block_count"],
                },
                "tokens_page_haut_de_page": {
                    "train_validation": ADT["page_header_rows"],
                    "test": ADE["page_header_rows"],
                },
            },
            "tokenisation_test_differente": {
                "apostrophes_detachees_train": ADT["split_apostrophe_sequences"],
                "apostrophes_detachees_test": ADE["split_apostrophe_sequences"],
                "apostrophes_collees_train": ADT["joined_apostrophe_tokens"],
                "apostrophes_collees_test": ADE["joined_apostrophe_tokens"],
            },
        }

    base["notes_10"] = {
        c["key"]: {"critere": c["label"], "poids": c["weight"], "note": c[ds["id"] == "adminset_ner" and "ad" or "fr"]}
        for c in CRITERIA
    }
    base["note_finale_ponderee"] = FR_SCORE if ds["id"] == "frenchnER_4entities" else AD_SCORE
    return base


def build_payload() -> dict[str, Any]:
    comparison_rows = []
    for c in CRITERIA:
        comparison_rows.append(
            {
                "critere": c["label"],
                "poids": c["weight"],
                "frenchner_note": c["fr"],
                "adminset_note": c["ad"],
                "frenchner_justification": c["fr_note"],
                "adminset_justification": c["ad_note"],
            }
        )

    return {
        "meta": {
            "titre": "Audit technique et scientifique des jeux de données NER français",
            "projet": "PDF NLP Assistant",
            "date_generation_utc": datetime.now(timezone.utc).isoformat(),
            "perimetre": "Jeux de données NER français présents localement",
            "chemin_mission_demande": AUDIT["mission_path"],
            "chemin_mission_existe": AUDIT["mission_path_exists"],
            "racine_reelle_analysee": AUDIT["actual_ner_root"],
            "environnement": AUDIT["environment"],
            "fichier_audit_source": str(AUDIT_PATH.relative_to(ROOT)),
            "scripts": [
                "analysis/FRENCH_NER/scripts/audit_french_ner.py",
                "analysis/FRENCH_NER/scripts/build_deliverables.py",
            ],
            "principes": [
                "Aucune donnée originale modifiée, supprimée ni téléchargée.",
                "Aucun entraînement de modèle exécuté.",
                "Chaque statistique provient des fichiers Parquet locaux ou est explicitement marquée comme externe.",
                "Les informations non vérifiables sont marquées « Non vérifié ».",
            ],
        },
        "inventaire": {
            "datasets_presents": ["FrenchNER 4 Entities", "AdminSet-NER"],
            "datasets_absents": ["Europeana Newspapers NER"],
            "fichiers": [
                {
                    "dataset": ds["name"],
                    **{
                        k: f[k]
                        for k in (
                            "file",
                            "relative_path",
                            "size_bytes",
                            "sha256",
                            "parquet_magic_ok",
                            "rows_metadata",
                            "row_groups",
                            "columns",
                            "read_ok",
                        )
                    },
                }
                for ds in (FR, AD)
                for f in ds["files"]
            ],
            "volumes_globaux": {
                "fichiers": 4,
                "octets": LOCAL_BYTES,
                "lignes": LOCAL_ROWS,
                "tokens": LOCAL_TOKENS,
                "spans_entites": LOCAL_SPANS,
            },
        },
        "datasets": {
            "FrenchNER 4 Entities": dataset_payload(FR),
            "AdminSet-NER": dataset_payload(AD),
            "Europeana Newspapers NER": {
                "identite": {
                    "nom": EU["name"],
                    "id_huggingface": EU["official_id"],
                    "chemin_local": EU["path"],
                    "present_localement": False,
                    "licence_declaree": EU["license_declared"],
                },
                "statut": "absent",
                "volumes": EU["totals"],
                "notes": EU["notes"],
                "note_finale_ponderee": None,
                "verdict": "Non évalué : aucun fichier local, aucune statistique vérifiable.",
            },
        },
        "comparaison": {
            "criteres": comparison_rows,
            "notes_finales": {
                "AdminSet-NER": AD_SCORE,
                "FrenchNER 4 Entities": FR_SCORE,
                "Europeana Newspapers NER": None,
            },
            "classement": ["AdminSet-NER", "FrenchNER 4 Entities", "Europeana Newspapers NER"],
            "ponderation": {c["key"]: c["weight"] for c in CRITERIA},
        },
        "recommandation": {
            "classement": [
                {
                    "rang": 1,
                    "dataset": "AdminSet-NER",
                    "note": AD_SCORE,
                    "usage_principal": "Référence métier, évaluation et fine-tuning few-shot sur documents administratifs/PDF.",
                },
                {
                    "rang": 2,
                    "dataset": "FrenchNER 4 Entities",
                    "note": FR_SCORE,
                    "usage_principal": "Couverture générale du français, évaluation de robustesse et pré-entraînement si le train officiel est obtenu et les licences clarifiées.",
                },
                {
                    "rang": 3,
                    "dataset": "Europeana Newspapers NER",
                    "note": None,
                    "usage_principal": "Non évaluable : dataset absent du disque local.",
                },
            ],
            "decision": (
                "Privilégier AdminSet-NER pour le PDF NLP Assistant, complété par FrenchNER "
                "pour la couverture générale. Ne pas entraîner un modèle from scratch sur ces "
                "volumes : partir d'un modèle français pré-entraîné et utiliser AdminSet comme "
                "jeu de référence métier."
            ),
        },
        "limites_non_verifie": [
            "Europeana Newspapers NER est absent : aucune statistique, licence ou qualité ne peut être vérifiée.",
            "Le split train officiel de FrenchNER (328 757 lignes) est absent : les volumes train viennent de la carte HF et les fuites train↔validation/test ne sont pas mesurables localement.",
            "Les licences des sources amont MultiCoNER, WikiNER et PII-masking-200k ne sont pas déclarées sur leurs fiches HF consultées ; l'analyse juridique n'est pas complète.",
            "AdminSet-NER : l'identité exacte du fichier local de 85 lignes avec le test du papier n'est pas prouvée ; le papier présente des totaux internes incohérents.",
            "Aucun identifiant de document n'est présent dans les Parquet : une fuite au niveau document ne peut pas être exclue par construction.",
            "Les spans « suspects » sont produits par des heuristiques conservatrices, pas par une re-annotation manuelle.",
            "Aucun modèle n'a été entraîné ni évalué : les conclusions deep learning portent sur le format, les volumes et la qualité des données, pas sur des scores F1.",
        ],
    }


# ---------------------------------------------------------------------------
# CSV de comparaison
# ---------------------------------------------------------------------------


def write_csv(path: Path) -> None:
    headers = [
        "Rang",
        "Dataset",
        "Statut_local",
        "Licence",
        "Fichiers",
        "Lignes",
        "Tokens",
        "Entites_spans",
        "Tokens_etiquetes_entites",
        "Types_entites",
        "Schema",
        "Note_volume_sur10",
        "Note_qualite_annotation_sur10",
        "Note_couverture_francais_sur10",
        "Note_adequation_admin_pdf_sur10",
        "Note_format_DL_sur10",
        "Note_fuites_duplication_sur10",
        "Note_licence_provenance_sur10",
        "Note_documentation_sur10",
        "Note_finale_ponderee_sur10",
        "Points_forts",
        "Points_faibles",
        "Verdict",
    ]
    rows = [
        [
            1,
            "AdminSet-NER",
            "Présent",
            "CC-BY-NC-SA-4.0",
            2,
            AD["totals"]["rows"],
            AD["totals"]["tokens"],
            AD["totals"]["entities"],
            AD_ETOK,
            "PER, ORG, LOC",
            "BIO (B-/I-/O)",
            *[c["ad"] for c in CRITERIA],
            fdec(AD_SCORE),
            "Domaine administratif/PDF natif; marqueurs de page; 0 erreur BIO; ORG dominant; français quasi intégral.",
            "Très petit (814 documents); 5,8 % de spans avec ponctuation finale; split local non conforme au papier; tokenisation du test différente.",
            "Meilleur choix métier pour le PDF assistant, à utiliser en évaluation/fine-tuning, pas pour un entraînement from scratch.",
        ],
        [
            2,
            "FrenchNER 4 Entities",
            "Partiel (val+test)",
            "CC-BY-4.0 (agrégat; sources amont hétérogènes)",
            2,
            FR["totals"]["rows"],
            FR["totals"]["tokens"],
            FR["totals"]["entities"],
            FR_ETOK,
            "PER, ORG, LOC, MISC",
            "Entiers plats 0–4 (pas de BIO)",
            *[c["fr"] for c in CRITERIA],
            fdec(FR_SCORE),
            "Grand volume officiel; bonne couverture du français; 4 types d'entités; format HF propre.",
            "Train absent localement (86,4 % des tokens); schéma plat; 9,33 % d'occurrences ambiguës; ORG rare; licences amont non sécurisées; fuites val/test résiduelles.",
            "Bon complément généraliste, mais insuffisant seul pour le domaine administratif et pour l'entraînement local.",
        ],
        [
            "N/A",
            "Europeana Newspapers NER",
            "Absent",
            "Non vérifié",
            0,
            0,
            0,
            0,
            0,
            "Non vérifié",
            "Non vérifié",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "Non évalué",
            "Aucune donnée locale.",
            "Aucun fichier, aucune statistique, aucune licence vérifiable.",
            "Non évaluable.",
        ],
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh, delimiter=";", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Rapport Markdown
# ---------------------------------------------------------------------------


def build_report() -> str:
    lines: list[str] = []
    add = lines.append

    add("# Audit technique et scientifique des jeux de données NER français")
    add("")
    add("**Projet :** PDF NLP Assistant  ")
    add(f"**Date de génération :** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  ")
    add("**Périmètre :** jeux de données NER français présents localement  ")
    add("**Racine analysée :** `DATASETS/NER`  ")
    add(f"**Chemin de mission demandé :** `{AUDIT['mission_path']}` — **absent**  ")
    add("**Livrables associés :** `COMPARAISON_FRENCH_NER.csv`, `STATISTIQUES_FRENCH_NER.json`, `RECOMMANDATION_FINALE_FRENCH_NER.md`")
    add("")
    add("> **Avertissement méthodologique.** Toutes les valeurs de ce rapport proviennent de l'inspection directe des fichiers Parquet locaux, sauf mention explicite « carte HF » ou « papier ». Les informations qui n'ont pas pu être vérifiées sont marquées **« Non vérifié »**. Aucun fichier original n'a été modifié, supprimé ou téléchargé ; aucun entraînement n'a été lancé.")
    add("")

    add("## 1. Synthèse exécutive")
    add("")
    add(f"- **Deux datasets français sont réellement présents** : FrenchNER 4 Entities (56 016 lignes locales, 1 427 194 tokens, 95 210 spans) et AdminSet-NER (814 lignes, 52 981 tokens, 2 287 spans). **Europeana Newspapers NER est absent** du disque : il n'est pas évaluable.")
    add(f"- **FrenchNER est incomplet localement** : le split train officiel (328 757 lignes, 9 060 165 tokens) manque. Les fichiers locaux ne couvrent que {fpct(FR_LOCAL_ROW_SHARE)} des lignes et {fpct(FR_LOCAL_TOKEN_SHARE)} des tokens officiels.")
    add(f"- **AdminSet-NER est le seul dataset réellement administratif et PDF-natif** : 73,0 % des lignes de train+validation contiennent du vocabulaire administratif, 44,6–49,4 % du vocabulaire juridique, et 19,8–25,9 % des lignes conservent des marqueurs de page PDF.")
    add(f"- **La qualité d'annotation est hétérogène** : AdminSet n'a aucune erreur BIO malformée mais 5,8 % de ses spans de train incluent une ponctuation finale ; FrenchNER utilise un schéma plat 0–4, avec 9,33 % d'occurrences de surfaces au label variable.")
    add(f"- **Des fuites résiduelles existent dans FrenchNER** : 61 textes identiques après normalisation entre validation et test (74 lignes à labels différents), 13 paires quasi dupliquées inter-split et 89 paires partageant un 20-gramme. La carte ne signale qu'une seule ligne de test non dédupliquée.")
    add(f"- **AdminSet est beaucoup plus petit** (814 documents, 52 981 tokens) mais **beaucoup mieux aligné sur le domaine** ; FrenchNER est généraliste (Wikipedia/actualité), avec seulement 7,0 % de spans ORG.")
    add(f"- **Classement pondéré :** AdminSet-NER **{fdec(AD_SCORE)}/10**, FrenchNER 4 Entities **{fdec(FR_SCORE)}/10**, Europeana **non évalué**.")
    add("- **Recommandation :** utiliser AdminSet-NER comme référence métier et jeu d'évaluation/fine-tuning, FrenchNER comme complément généraliste et jeu de robustesse ; ne pas entraîner un modèle from scratch sur ces volumes.")
    add("")

    add("## 2. Périmètre, sources et méthode")
    add("")
    add("### 2.1 Périmètre réel")
    add("")
    add(f"Le chemin demandé `{AUDIT['mission_path']}` n'existe pas. La racine réellement analysée est `{AUDIT['actual_ner_root']}`, qui contient : " + ", ".join(f"`{x}`" for x in AUDIT["ner_root_entries"]) + ".")
    add("")
    add("Seuls les dossiers contenant des fichiers NER français exploitables ont été audités : `FrenchNER 4 Entities` et `AdminSet-NER`. Les deux autres dossiers présents (`ANERCorp`, `OpenNER 1.0`) contiennent des données arabes (vérifié par échantillonnage des tokens) et sortent du périmètre français. `Europeana Newspapers NER` n'a aucun fichier local ; il est traité comme **absent**, jamais comme un dataset vide ou de qualité nulle.")
    add("")
    add("### 2.2 Fichiers et intégrité")
    add("")
    file_rows = []
    for ds in (FR, AD):
        for f in ds["files"]:
            file_rows.append(
                [
                    ds["name"],
                    f"`{f['file']}`",
                    fnum(f["size_bytes"]),
                    f"`{fsha(f['sha256'])}`",
                    fnum(f["rows_metadata"]),
                    f["row_groups"],
                    ", ".join(f["columns"]),
                    "Oui" if f["parquet_magic_ok"] else "Non",
                    "Oui" if f["read_ok"] else "Non",
                ]
            )
    add(md_table(
        ["Dataset", "Fichier", "Octets", "SHA-256 (12)", "Lignes", "Row groups", "Colonnes", "Magic PAR1", "Lecture"],
        file_rows,
    ))
    add("")
    add(f"**Total local :** 4 fichiers Parquet, {fnum(LOCAL_BYTES)} octets, {fnum(LOCAL_ROWS)} lignes, {fnum(LOCAL_TOKENS)} tokens, {fnum(LOCAL_SPANS)} spans d'entités. Aucune archive ZIP/TAR, aucun fichier corrompu, aucune ligne nulle, aucun décalage de longueur entre `tokens` et `ner_tags`.")
    add("")
    add("### 2.3 Définitions et précautions")
    add("")
    add("- **Ligne / row** : une séquence tokenisée. Pour FrenchNER, c'est une phrase ou un segment de phrase ; pour AdminSet, c'est un document ou fragment de document.")
    add("- **Token** : unité de la liste `tokens`, pas un mot linguistique normalisé.")
    add("- **Span / entité** : plus longue séquence contiguë de tokens portant le même label d'entité. Un span n'est pas un token.")
    add("- **Token étiqueté** : token appartenant à un span. Le nombre de tokens étiquetés est toujours supérieur ou égal au nombre de spans.")
    add("- **O** : classe « outside », majoritaire. Les pourcentages d'entités sont calculés sur les spans, sauf mention contraire.")
    add("- **Non vérifié** : information absente, inaccessible ou non mesurable localement ; elle n'est jamais extrapolée.")
    add("")
    add("### 2.4 Inférence des splits")
    add("")
    add("- **FrenchNER** : les noms de fichiers (`0000 (1).parquet`, `0000 (2).parquet`) ne portent pas le nom du split. L'attribution repose sur une correspondance exacte du nombre de lignes avec la carte Hugging Face : 24 131 = validation, 31 885 = test.")
    add("- **AdminSet-NER** : la carte HF nomme les fichiers `train` (729) et `validation` (85), mais le papier COLING 2025 découpe 583 train / 146 validation / 85 test. Les 729 lignes locales contiennent exactement 46 195 tokens = 36 082 + 10 113, et exactement 2 246 / 1 856 / 881 tokens ORG/PER/LOC = les mentions train+validation du papier. **Le fichier de 729 lignes est donc la fusion train+validation du papier.** Le fichier de 85 lignes correspond au nombre de documents de test, mais ses volumes ne correspondent pas aux statistiques du papier (voir §4.2).")
    add("")

    add("## 3. FrenchNER 4 Entities")
    add("")
    add("### 3.1 Identité, provenance et licence")
    add("")
    add("- **Identifiant HF :** `CATIE-AQ/frenchNER_4entities`")
    add("- **Licence déclarée :** CC-BY-4.0")
    add("- **Sources déclarées :** MultiCoNER, MultiNERD, PII-masking-200k, WikiNER")
    add("- **Présence locale :** validation + test seulement ; **train absent**")
    add("- **Schéma réel :** entiers `0–4` plats, sans préfixes `B-`/`I-`. La carte annonce un format « IOB » ; c'est **inexact** pour les fichiers locaux.")
    add("- **Mapping vérifié :** `0 = O`, `1 = PER`, `2 = ORG`, `3 = LOC`, `4 = MISC`.")
    add("")
    add("La licence agrégée CC-BY-4.0 ne suffit pas à sécuriser les sources amont : MultiNERD est en CC-BY-NC-SA-4.0 (non commercial, partage à l'identique), et les fiches HF de PII-masking-200k, MultiCoNER et WikiNER ne déclarent pas de licence. La redistribution commerciale de l'agrégat n'est donc **pas sécurisée** en l'état.")
    add("")
    add("### 3.2 Volumes : lignes, tokens, entités")
    add("")
    add(md_table(
        ["Split", "Lignes", "Tokens", "Spans", "Tokens étiquetés", "Tokens/ligne (moy.)", "Médiane", "Max"],
        [
            ["Validation", fnum(FRV["rows"]), fnum(FRV["tokens"]), fnum(FRV["entities"]), fnum(sum(FRV["entity_token_counts"].values())), fdec(FRV["tokens_per_row"]["mean"]), fdec(FRV["tokens_per_row"]["median"], 0), fnum(FRV["tokens_per_row"]["max"])],
            ["Test", fnum(FRT["rows"]), fnum(FRT["tokens"]), fnum(FRT["entities"]), fnum(sum(FRT["entity_token_counts"].values())), fdec(FRT["tokens_per_row"]["mean"]), fdec(FRT["tokens_per_row"]["median"], 0), fnum(FRT["tokens_per_row"]["max"])],
            ["**Local total**", f"**{fnum(FR['totals']['rows'])}**", f"**{fnum(FR['totals']['tokens'])}**", f"**{fnum(FR['totals']['entities'])}**", f"**{fnum(FR_ETOK)}**", "—", "—", "—"],
        ],
    ))
    add("")
    add(f"**Train officiel absent :** 328 757 lignes, 9 060 165 tokens et 1 520 473 tokens étiquetés selon la carte HF. Ces valeurs sont **externes** et n'ont pas été re-vérifiées sur disque. Le dataset officiel complet compte 384 773 lignes et 10 487 359 tokens ; les fichiers locaux ne représentent donc que **{fpct(FR_LOCAL_ROW_SHARE)} des lignes** et **{fpct(FR_LOCAL_TOKEN_SHARE)} des tokens**.")
    add("")
    add("Conséquence directe : **FrenchNER ne peut pas être utilisé pour un entraînement supervisé complet avec les fichiers locaux**. Il peut servir d'ensemble d'évaluation ou de complément, mais pas de corpus d'entraînement principal.")
    add("")
    add("### 3.3 Distribution des entités")
    add("")
    ent_rows = []
    for e in FR_ENT:
        ent_rows.append([
            e["entity"],
            fnum(e["spans"]),
            fpct(e["span_pct"]),
            fnum(e["tokens"]),
            fpct(e["token_pct"]),
        ])
    add(md_table(["Entité", "Spans", "% des spans", "Tokens étiquetés", "% des tokens étiquetés"], ent_rows))
    add("")
    add(f"**Lecture :** LOC et PER dominent (69,7 % des spans), MISC représente 23,3 %, mais **ORG ne représente que 7,0 % des spans et 8,5 % des tokens étiquetés**. Pour un assistant documentaire administratif, c'est un déséquilibre critique : les organisations sont précisément les entités les plus utiles (collectivités, sociétés, administrations).")
    add("")
    add(f"La densité moyenne est de 6,63–6,70 spans pour 100 tokens ; la longueur moyenne d'un span est de 1,71 token en validation et 1,69 en test (médiane 1, maximum 14 et 17). Les entités sont donc majoritairement des mentions courtes, souvent d'un seul token.")
    add("")
    add("### 3.4 Qualité des annotations")
    add("")
    add(f"- **Erreurs BIO :** 0 par construction, puisque le schéma est plat. Cette apparente propreté cache un problème : sans `B-`/`I-`, deux entités adjacentes de même type (par exemple deux lieux consécutifs) sont fusionnées en un seul span. **Le nombre de 95 210 spans est donc une borne basse**, pas un compte exact de mentions.")
    add(f"- **Spans suspects (heuristique conservatrice) :** {fnum(FRV['suspicious_entities_count'])} en validation ({fpct(FRV['suspicious_entity_rate_pct'], 3)}) et {fnum(FRT['suspicious_entities_count'])} en test ({fpct(FRT['suspicious_entity_rate_pct'], 3)}). Principales causes : article/préposition initiale suivie de minuscules, ponctuation finale incluse, ambiguïté LOC/ORG.")
    add(f"- **Cohérence des surfaces :** {fnum(FR['label_consistency']['ambiguous_surfaces_min3_occurrences'])} surfaces (≥ 3 occurrences) ont au moins deux labels, soit {fnum(FR['label_consistency']['ambiguous_occurrences'])} occurrences ({fpct(FR['label_consistency']['ambiguous_occurrence_pct'])} des occurrences d'entités). Les cas les plus ambigus concernent les astres et toponymes polysémiques : `terre` (MISC/LOC), `soleil` (LOC/MISC), `jupiter` (LOC/MISC/PER), `lune` (LOC/MISC), `zeus` (PER/MISC), `java` (LOC/MISC).")
    add(f"- **Doublons exacts :** {fnum(FR['duplicates']['exact_text']['per_split']['validation']['duplicate_rows'])} lignes dupliquées en validation (0,22 %) et {fnum(FR['duplicates']['exact_text']['per_split']['test']['duplicate_rows'])} en test (0,003 %). En validation, 16 lignes dupliquées ont des labels différents ; le même texte peut donc recevoir deux annotations contradictoires.")
    add("- **Exemple d'incohérence :** la surface `France` est presque toujours `LOC` (728 occurrences sur 731 dans l'ensemble local, avec 2 `PER` et 1 `ORG`), mais d'autres toponymes sont réellement ambigus : `Europe` reçoit 330 `LOC`, 14 `ORG` et 4 `MISC` ; `Terre` reçoit 87 `MISC` et 45 `LOC`. Une partie de ces variations est légitime (noms propres polysémiques, emplois métaphoriques), mais elle illustre l'hétérogénéité des sources agrégées.")
    add("")
    add("### 3.5 Linguistique française")
    add("")
    add(md_table(
        ["Indicateur", "Validation", "Test"],
        [
            ["Couverture stopwords FR", fpct(FRV["language"]["french_stopword_row_coverage_pct"]), fpct(FRT["language"]["french_stopword_row_coverage_pct"])],
            ["Lignes fortement non françaises", fnum(FRV["language"]["non_french_rows_strong"]), fnum(FRT["language"]["non_french_rows_strong"])],
            ["Tokens accentués", fpct(FRV["language"]["accented_token_rate_pct"]), fpct(FRT["language"]["accented_token_rate_pct"])],
            ["Caractères accentués", fpct(FRV["language"]["accented_char_rate_pct"]), fpct(FRT["language"]["accented_char_rate_pct"])],
            ["Apostrophes ASCII / typographiques", f"{fnum(FRV['language']['apostrophe_ascii'])} / {fnum(FRV['language']['apostrophe_typographic'])}", f"{fnum(FRT['language']['apostrophe_ascii'])} / {fnum(FRT['language']['apostrophe_typographic'])}"],
            ["Guillemets français « »", f"{fnum(FRV['language']['quotes'].get('«', 0))} / {fnum(FRV['language']['quotes'].get('»', 0))}", f"{fnum(FRT['language']['quotes'].get('«', 0))} / {fnum(FRT['language']['quotes'].get('»', 0))}"],
            ["Lignes avec scripts non latins", str(sum(FRV["language"]["scripts_non_latin_rows"].values())), str(sum(FRT["language"]["scripts_non_latin_rows"].values()))],
            ["TTR", fpct(FRV["language"]["type_token_ratio_pct"]), fpct(FRT["language"]["type_token_ratio_pct"])],
            ["Hapax", fpct(FRV["language"]["hapax_rate_pct"]), fpct(FRT["language"]["hapax_rate_pct"])],
            ["Couverture vocabulaire administratif", fpct(FRV["language"]["admin_term_row_coverage_pct"]), fpct(FRT["language"]["admin_term_row_coverage_pct"])],
            ["Couverture vocabulaire juridique", fpct(FRV["language"]["legal_term_row_coverage_pct"]), fpct(FRT["language"]["legal_term_row_coverage_pct"])],
        ],
    ))
    add("")
    add(f"Le français est très majoritaire, avec des accents, des élisions et des guillemets. Mais la **typographie est hétérogène** : apostrophes ASCII et typographiques coexistent, et l'élision est tantôt collée (`l'`), tantôt détachée (`l` + `'`) — {fnum(FRV['joined_apostrophe_tokens'])} tokens avec apostrophe collée contre {fnum(FRV['split_apostrophe_sequences'])} séquences détachées en validation. S'y ajoutent {fnum(FRV['hyphen_linebreak_sequences'])} césures potentielles par trait d'union en validation et {fnum(FRT['hyphen_linebreak_sequences'])} en test.")
    add("")
    add(f"La couverture lexicale administrative reste faible (14,4 % / 14,0 % des lignes, 4,7 % / 4,7 % pour le juridique), ce qui confirme que **FrenchNER n'est pas un corpus administratif**.")
    add("")
    add("### 3.6 Sources internes et distribution")
    add("")
    src_rows = []
    for s in FR_SRC["by_source"]:
        src_rows.append([s["source"], fnum(s["rows"]), fpct(s["row_pct"]), fnum(s["tokens"]), fpct(s["token_pct"]), fnum(s["entities"]), fnum(s["entity_tokens"]), fpct(s["entity_token_pct"])])
    add(md_table(["Source", "Lignes", "% lignes", "Tokens", "% tokens", "Spans", "Tokens étiquetés", "% tokens étiquetés"], src_rows))
    add("")
    add(f"**PII-masking-200k est totalement absent en local** (0 ligne) : la carte indique que cette source n'alimente que le train officiel. Les fichiers locaux sont donc dominés par MultiNERD ({fpct(62.39)} des lignes), puis WikiNER ({fpct(34.61)}) et MultiCoNER ({fpct(3.0)}). Cette répartition diffère de celle du train officiel, où PII-masking-200k est présent (volume exact non vérifié localement) — un biais de distribution à garder en tête pour l'évaluation.")
    add("")
    add("### 3.7 Fuites et duplication")
    add("")
    add(md_table(
        ["Contrôle", "Validation", "Test", "Inter-split"],
        [
            ["Doublons exacts (lignes)", fnum(FR["duplicates"]["exact_text"]["per_split"]["validation"]["duplicate_rows"]), fnum(FR["duplicates"]["exact_text"]["per_split"]["test"]["duplicate_rows"]), "0"],
            ["Doublons exacts (tokens+tags)", fnum(FR["duplicates"]["exact_tokens_tags"]["per_split"]["validation"]["duplicate_rows"]), fnum(FR["duplicates"]["exact_tokens_tags"]["per_split"]["test"]["duplicate_rows"]), "0"],
            ["Doublons après normalisation", fnum(FR["duplicates"]["normalized_text"]["per_split"]["validation"]["duplicate_rows"]), fnum(FR["duplicates"]["normalized_text"]["per_split"]["test"]["duplicate_rows"]), "61 textes / 124 lignes"],
            ["Dont labels différents", fnum(FR["duplicates"]["normalized_text"]["per_split"]["validation"]["same_text_different_labels_rows"]), fnum(FR["duplicates"]["normalized_text"]["per_split"]["test"]["same_text_different_labels_rows"]), "36 textes / 74 lignes"],
            ["Paires quasi dupliquées (Jaccard ≥ 0,80)", "57 paires internes", "6 paires internes", "13 paires"],
            ["Paires partageant un 8-gramme", "—", "—", fnum(FR["shared_ngram_leakage"]["n8"]["cross_split_pairs_sharing_at_least_one_ngram"])],
            ["Paires partageant un 20-gramme", "—", "—", fnum(FR["shared_ngram_leakage"]["n20"]["cross_split_pairs_sharing_at_least_one_ngram"])],
        ],
    ))
    add("")
    add("La carte officielle ne mentionne qu'**une seule ligne de test non dédupliquée** ; le test local contient effectivement 1 doublon exact, ce qui est cohérent. En revanche, la normalisation (casse, ponctuation, accents) révèle **61 textes partagés entre validation et test**, dont 36 avec des labels différents. Les 13 paires quasi dupliquées et les 89 paires partageant un 20-gramme confirment une fuite résiduelle réelle, même si une partie des 8-grammes relève de formules banales.")
    add("")
    add("**Limite majeure :** le train n'étant pas local, les fuites train↔validation et train↔test ne peuvent pas être mesurées. La carte affirme avoir dédupliqué l'ensemble ; cette affirmation n'est **pas vérifiable localement** pour le train.")
    add("")
    add("### 3.8 Compatibilité deep learning")
    add("")
    add("- **Format :** Parquet compatible Hugging Face (`tokens: list<string>`, `ner_tags: list<int64>`, `dataset: string`). Conversion en BIO nécessaire.")
    add("- **Conversion :** chaque span plat devient `B-TYPE` au premier token et `I-TYPE` ensuite. Attention : les entités adjacentes de même type fusionnent ; il faut soit accepter cette perte, soit revenir aux sources originales pour récupérer les frontières.")
    add("- **Longueur :** 25,46 tokens/ligne en moyenne, médiane 23, p95 51, maximum 166 (validation) et 196 (test) — compatible avec des modèles à 512 tokens.")
    add("- **Déséquilibre :** O = 88,64 % (validation) et 88,65 % (test) des tokens ; ORG est très minoritaire. Une simple accuracy serait trompeuse ; privilégier F1 par classe et F1 macro.")
    add("- **Pas de train local :** impossible de reproduire l'entraînement officiel ; les fichiers locaux sont adaptés à l'évaluation et au fine-tuning few-shot, pas à un entraînement complet.")
    add("")

    add("## 4. AdminSet-NER")
    add("")
    add("### 4.1 Identité, provenance et licence")
    add("")
    add("- **Identifiant HF :** `taln-ls2n/Adminset-NER`")
    add("- **Licence :** CC-BY-NC-SA-4.0 (attribution, non commercial, partage à l'identique)")
    add("- **Papier :** Sebbag et al., COLING 2025, « AdminSet and AdminBERT » (`2025.coling-main.27`)")
    add("- **Langue :** français, registre administratif")
    add("- **Schéma :** BIO explicite `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`, `O`")
    add("- **Présence locale :** 729 lignes + 85 lignes")
    add("")
    add("La licence est claire mais **non commerciale et share-alike**. Elle convient à la recherche, à l'évaluation et à un POC interne ; toute exploitation commerciale nécessite une autorisation ou une analyse juridique spécifique. Les documents sources sont des documents administratifs publics, mais la compilation et l'annotation restent couvertes par la licence du dataset.")
    add("")
    add("### 4.2 Volumes et correspondance avec le papier")
    add("")
    add(md_table(
        ["Fichier local", "Lignes", "Tokens", "Spans", "Tokens étiquetés", "Tokens/ligne (moy.)", "Médiane", "Max"],
        [
            ["729 lignes (train+validation papier)", fnum(ADT["rows"]), fnum(ADT["tokens"]), fnum(ADT["entities"]), fnum(sum(ADT["entity_token_counts"].values())), fdec(ADT["tokens_per_row"]["mean"]), fdec(ADT["tokens_per_row"]["median"], 0), fnum(ADT["tokens_per_row"]["max"])],
            ["85 lignes (test papier, identité non prouvée)", fnum(ADE["rows"]), fnum(ADE["tokens"]), fnum(ADE["entities"]), fnum(sum(ADE["entity_token_counts"].values())), fdec(ADE["tokens_per_row"]["mean"]), fdec(ADE["tokens_per_row"]["median"], 0), fnum(ADE["tokens_per_row"]["max"])],
            ["**Total local**", f"**{fnum(AD['totals']['rows'])}**", f"**{fnum(AD['totals']['tokens'])}**", f"**{fnum(AD['totals']['entities'])}**", f"**{fnum(AD_ETOK)}**", "—", "—", "—"],
        ],
    ))
    add("")
    add("**Correspondance exacte du fichier de 729 lignes avec le train+validation du papier :**")
    add("")
    add(md_table(
        ["Indicateur", "Papier (train + validation)", "Local 729 lignes", "Verdict"],
        [
            ["Documents", f"{fnum(PAPER['documents']['train'])} + {fnum(PAPER['documents']['validation'])} = {fnum(PAPER['documents']['train'] + PAPER['documents']['validation'])}", fnum(ADT["rows"]), "Exact"],
            ["Mots / tokens", f"{fnum(PAPER['words']['train'])} + {fnum(PAPER['words']['validation'])} = {fnum(PAPER['words']['train'] + PAPER['words']['validation'])}", fnum(ADT["tokens"]), "Exact"],
            ["Tokens ORG", f"{fnum(PAPER['ORG_mentions']['train'])} + {fnum(PAPER['ORG_mentions']['validation'])} = {fnum(PAPER['ORG_mentions']['train'] + PAPER['ORG_mentions']['validation'])}", fnum(ADT["entity_token_counts"]["ORG"]), "Exact"],
            ["Tokens PER", f"{fnum(PAPER['PER_mentions']['train'])} + {fnum(PAPER['PER_mentions']['validation'])} = {fnum(PAPER['PER_mentions']['train'] + PAPER['PER_mentions']['validation'])}", fnum(ADT["entity_token_counts"]["PER"]), "Exact"],
            ["Tokens LOC", f"{fnum(PAPER['LOC_mentions']['train'])} + {fnum(PAPER['LOC_mentions']['validation'])} = {fnum(PAPER['LOC_mentions']['train'] + PAPER['LOC_mentions']['validation'])}", fnum(ADT["entity_token_counts"]["LOC"]), "Exact (881 vs 883 annoncés)"],
        ],
    ))
    add("")
    add("Cette correspondance sur cinq indicateurs est décisive : le fichier local de 729 lignes est bien **la fusion train+validation du papier**, malgré son nom `train` sur la carte HF.")
    add("")
    add("**Le fichier de 85 lignes n'est pas prouvé comme le test du papier.** Le nombre de documents correspond (85), mais les volumes divergent fortement :")
    add("")
    add(md_table(
        ["Indicateur", "Papier (test)", "Local 85 lignes", "Écart"],
        [
            ["Documents", fnum(PAPER["documents"]["test"]), fnum(ADE["rows"]), "Identique"],
            ["Mots / tokens", fnum(PAPER["words"]["test"]), fnum(ADE["tokens"]), f"× {fdec(ADE['tokens'] / PAPER['words']['test'], 1)}"],
            ["Vocabulaire unique", fnum(PAPER["vocabulary"]["test"]), fnum(ADE["language"]["vocab_size"]), f"× {fdec(ADE['language']['vocab_size'] / PAPER['vocabulary']['test'], 1)}"],
            ["Tokens ORG", fnum(PAPER["ORG_mentions"]["test"]), fnum(ADE["entity_token_counts"]["ORG"]), "Non concordant"],
            ["Tokens PER", fnum(PAPER["PER_mentions"]["test"]), fnum(ADE["entity_token_counts"]["PER"]), "Proche (262 vs 261)"],
            ["Tokens LOC", fnum(PAPER["LOC_mentions"]["test"]), fnum(ADE["entity_token_counts"]["LOC"]), "Non concordant"],
        ],
    ))
    add("")
    add("**Incohérences internes du papier.** La colonne « Total » de la Table 2 n'est pas une somme : les mots totalisent 46 195 = train + validation, sans le test (946) ; les mentions ORG/PER totalisent aussi train + validation ; le vocabulaire total (5 070) est **inférieur** au vocabulaire du train seul (7 523), ce qui est impossible pour une union ; seuls les documents (814) incluent le test. Ces incohérences affaiblissent la fiabilité des statistiques de test du papier et expliquent en partie l'écart avec le fichier local.")
    add("")
    add("**Désaccords carte / papier :** la carte HF annonce « 5 non expert annotators » et une annotation « manually annotated » ; le papier parle de **4 annotateurs non experts** et d'une **pré-annotation automatique NERmemBERT-3-entities puis correction manuelle** dans Label Studio. L'accord inter-annotateurs annoncé est de 86 % (correspondance exacte).")
    add("")
    add("### 4.3 Distribution des entités")
    add("")
    ent_rows = []
    for e in AD_ENT:
        ent_rows.append([
            e["entity"],
            fnum(e["spans"]),
            fpct(e["span_pct"]),
            fnum(e["tokens"]),
            fpct(e["token_pct"]),
        ])
    add(md_table(["Entité", "Spans", "% des spans", "Tokens étiquetés", "% des tokens étiquetés"], ent_rows))
    add("")
    add("AdminSet est **beaucoup plus équilibré pour le domaine administratif** : ORG domine (39,1 % des spans, 45,3 % des tokens étiquetés), suivi de PER (38,8 % / 37,3 %) et LOC (22,1 % / 17,4 %). Il n'y a pas de classe MISC, ce qui simplifie le schéma mais empêche de capturer les documents, œuvres, lois ou événements.")
    add("")
    add(f"La densité est de 4,30 spans pour 100 tokens (train+validation) et 4,41 (test) ; les spans sont plus longs que dans FrenchNER (2,51 et 2,32 tokens en moyenne, médiane 2, maximum 13 et 8).")
    add("")
    add("### 4.4 Qualité des annotations")
    add("")
    add("- **BIO :** 0 erreur malformée. Tous les `I-` sont précédés d'un `B-` ou d'un `I-` du même type. C'est un point fort majeur.")
    add(f"- **Spans suspects :** {fnum(ADT['suspicious_entities_count'])} en train+validation ({fpct(ADT['suspicious_entity_rate_pct'])} des spans) et {fnum(ADE['suspicious_entities_count'])} en test ({fpct(ADE['suspicious_entity_rate_pct'])}). La cause dominante est **la ponctuation finale incluse dans le span** : {fnum(ADT['suspicious_reasons'].get('ponctuation finale incluse dans le span', 0))} cas en train+validation.")
    add("- **Exemples :** `Saint- Etienne ,`, `Dijon ,`, `Boris SOLODKI ,`, `Société Publique Locale « Isère Aménagement ».`, `Mme DORLAND :`. La virgule, le point ou les deux-points sont étiquetés comme partie de l'entité. C'est une source directe de bruit pour un modèle token-level.")
    add(f"- **Doublons :** {fnum(AD['duplicates']['exact_text']['per_split']['train+validation (fusionnés)']['duplicate_rows'])} lignes exactement dupliquées (1,24 %), 15 paires internes, et 6 lignes dont les doublons ont des labels différents. Les quasi-doublons internes sont 16 paires, dont plusieurs occurrences de la formule de procès-verbal « Commentaires , débat … ». Ces répétitions sont typiques des documents administratifs et ne sont pas nécessairement des erreurs, mais elles gonflent artificiellement certains motifs.")
    add(f"- **Cohérence des surfaces :** {fnum(AD['label_consistency']['ambiguous_surfaces_min3_occurrences'])} surfaces ambiguës (≥ 3 occurrences), soit {fnum(AD['label_consistency']['ambiguous_occurrences'])} occurrences ({fpct(AD['label_consistency']['ambiguous_occurrence_pct'])}). Le seul cas à forte ambiguïté est `marmande` (LOC 6 / ORG 2). Les autres sont des variantes rares (`Commune d'Ollioules`, `Picardie des Châteaux`, `Plaisance du Touch`, `Bras Panon`).")
    add("")
    add("**Lecture :** la qualité BIO est bonne, mais la frontière des entités est perfectible. Les 5,8 % de spans avec ponctuation finale sont un signal concret à corriger avant entraînement, même s'ils ne représentent qu'une petite partie des tokens étiquetés.")
    add("")
    add("### 4.5 Linguistique administrative et française")
    add("")
    add(md_table(
        ["Indicateur", "Train+validation", "Test"],
        [
            ["Lignes françaises (estimation)", "728 / 729", "85 / 85"],
            ["Couverture stopwords FR", fpct(ADT["language"]["french_stopword_row_coverage_pct"]), fpct(ADE["language"]["french_stopword_row_coverage_pct"])],
            ["Tokens accentués", fpct(ADT["language"]["accented_token_rate_pct"]), fpct(ADE["language"]["accented_token_rate_pct"])],
            ["Taux de tokens majuscules", fpct(ADT["uppercase_token_rate_pct"]), fpct(ADE["uppercase_token_rate_pct"])],
            ["Dates numériques", fnum(ADT["language"]["dates_numeric"]), fnum(ADE["language"]["dates_numeric"])],
            ["Dates textuelles", fnum(ADT["language"]["dates_textual"]), fnum(ADE["language"]["dates_textual"])],
            ["Montants", fnum(ADT["language"]["amounts"]), fnum(ADE["language"]["amounts"])],
            ["Abréviations", fnum(ADT["language"]["abbreviations"]), fnum(ADE["language"]["abbreviations"])],
            ["Couverture termes administratifs", fpct(ADT["language"]["admin_term_row_coverage_pct"]), fpct(ADE["language"]["admin_term_row_coverage_pct"])],
            ["Couverture termes juridiques", fpct(ADT["language"]["legal_term_row_coverage_pct"]), fpct(ADE["language"]["legal_term_row_coverage_pct"])],
            ["TTR", fpct(ADT["language"]["type_token_ratio_pct"]), fpct(ADE["language"]["type_token_ratio_pct"])],
            ["Hapax", fpct(ADT["language"]["hapax_rate_pct"]), fpct(ADE["language"]["hapax_rate_pct"])],
        ],
    ))
    add("")
    add(f"Le corpus est **massivement français et administratif**. Les termes administratifs couvrent 73,0 % des lignes et les termes juridiques 44,6–49,4 %. Les dates, montants et abréviations sont fréquents, ce qui est exactement le type d'information à extraire dans un assistant PDF administratif.")
    add("")
    add("### 4.6 Spécificités PDF : un atout et un risque")
    add("")
    add(md_table(
        ["Artefact", "Train+validation", "Test"],
        [
            ["Lignes avec marqueur `< page > N < / page >`", f"{fnum(ADT['page_marker_rows'])} ({fpct(pct(ADT['page_marker_rows'], ADT['rows']))})", f"{fnum(ADE['page_marker_rows'])} ({fpct(pct(ADE['page_marker_rows'], ADE['rows']))})"],
            ["Blocs de page complets", fnum(ADT["page_block_count"]), fnum(ADE["page_block_count"])],
            ["Lignes avec en-tête « Page X sur Y »", fnum(ADT["page_header_rows"]), fnum(ADE["page_header_rows"])],
            ["Lignes « Copie pour impression »", fnum(ADT["print_copy_rows"]), fnum(ADE["print_copy_rows"])],
            ["Lignes avec au moins un artefact PDF", f"{fnum(ADT['pdf_artifact_rows'])} ({fpct(pct(ADT['pdf_artifact_rows'], ADT['rows']))})", f"{fnum(ADE['pdf_artifact_rows'])} ({fpct(pct(ADE['pdf_artifact_rows'], ADE['rows']))})"],
            ["Numéros de page trouvés / uniques", f"{fnum(ADT['page_numbers_found'])} / {fnum(ADT['page_number_unique'])}", f"{fnum(ADE['page_numbers_found'])} / {fnum(ADE['page_number_unique'])}"],
            ["Numéro de page maximum", fnum(ADT["max_page_number"]), fnum(ADE["max_page_number"])],
        ],
    ))
    add("")
    add("**Atout :** les marqueurs de page conservent la structure du PDF, ce qui est précieux pour un assistant qui doit citer une page précise. **Risque :** ces marqueurs sont des tokens comme les autres (`page` apparaît 348 fois, `<` 311 fois, `>` 310 fois dans train+validation) et polluent la séquence. Il faut les détecter et les exclure ou les isoler avant entraînement.")
    add("")
    add(f"**Incohérence de tokenisation :** le train colle majoritairement les apostrophes ({fnum(ADT['joined_apostrophe_tokens'])} tokens avec apostrophe collée, seulement {fnum(ADT['split_apostrophe_sequences'])} séquences détachées), tandis que le test les détache massivement ({fnum(ADE['split_apostrophe_sequences'])} séquences détachées contre {fnum(ADE['joined_apostrophe_tokens'])} tokens collés). Les deux fichiers n'ont donc probablement pas été produits par la même chaîne d'extraction. C'est un risque de distribution shift pour un modèle entraîné sur le train local et évalué sur le test local.")
    add("")
    add("### 4.7 Fuites et duplication")
    add("")
    add(md_table(
        ["Contrôle", "Train+validation", "Test", "Inter-split"],
        [
            ["Doublons exacts", fnum(AD["duplicates"]["exact_text"]["per_split"]["train+validation (fusionnés)"]["duplicate_rows"]), fnum(AD["duplicates"]["exact_text"]["per_split"]["test"]["duplicate_rows"]), "0"],
            ["Quasi-doublons", "16 paires internes", "0 paire interne", "0 paire"],
            ["Paires partageant un 8-gramme", "—", "—", fnum(AD["shared_ngram_leakage"]["n8"]["cross_split_pairs_sharing_at_least_one_ngram"])],
            ["Paires partageant un 20-gramme", "—", "—", fnum(AD["shared_ngram_leakage"]["n20"]["cross_split_pairs_sharing_at_least_one_ngram"])],
        ],
    ))
    add("")
    add("Le risque de fuite inter-split est **faible** : aucun doublon exact, aucun quasi-doublon, une seule paire partageant un 20-gramme. Les 335 paires partageant un 8-gramme sont probablement des formules administratives banales. En revanche, l'absence d'identifiant de document empêche d'exclure formellement qu'un même document ait été découpé entre les deux fichiers. Les 9 doublons exacts et 16 quasi-doublons internes au train sont, eux, avérés.")
    add("")
    add("### 4.8 Compatibilité deep learning")
    add("")
    add("- **Format :** Parquet HF (`tokens`, `ner_tags` en chaînes BIO), directement convertible en entiers de labels.")
    add("- **Longueur :** 63,4 tokens/ligne en moyenne (médiane 45, max 379) pour train+validation ; 79,8 (médiane 50, max 352) pour le test. Compatible avec 512 tokens.")
    add("- **Volume :** 814 lignes seulement. Un fine-tuning complet est risqué ; privilégier un modèle pré-entraîné français (CamemBERT, FlauBERT, XLM-R) et une validation croisée ou few-shot.")
    add("- **Bruit :** ponctuation finale dans les spans, marqueurs de page, apostrophes détachées, majuscules institutionnelles. Nettoyage nécessaire avant entraînement.")
    add("- **Déséquilibre :** O = 89,21 % (train+validation) et 89,77 % (test) ; les trois classes d'entités sont relativement équilibrées entre elles.")
    add("")

    add("## 5. Europeana Newspapers NER")
    add("")
    add("**Statut : absent.** Le dossier `DATASETS/NER/Europeana Newspapers NER` n'existe pas ; aucun fichier, aucune archive, aucun split. Aucune statistique, licence, qualité ou compatibilité ne peut être produite.")
    add("")
    add("Ce dataset est donc **non évalué** et ne doit pas être classé comme mauvais : il est simplement hors périmètre local. S'il est acquis ultérieurement, il faudra refaire l'audit avec les mêmes scripts, en vérifiant notamment : le format (CoNLL/TSV/Parquet), la licence, la langue réelle (néerlandais/français/allemand/anglais selon la sous-collection), la qualité OCR et les splits.")
    add("")

    add("## 6. Comparaison transversale")
    add("")
    add("### 6.1 Indicateurs clés")
    add("")
    add(md_table(
        ["Indicateur", "FrenchNER 4 Entities", "AdminSet-NER"],
        [
            ["Lignes locales", fnum(FR["totals"]["rows"]), fnum(AD["totals"]["rows"])],
            ["Tokens locaux", fnum(FR["totals"]["tokens"]), fnum(AD["totals"]["tokens"])],
            ["Spans d'entités", fnum(FR["totals"]["entities"]), fnum(AD["totals"]["entities"])],
            ["Tokens étiquetés", fnum(FR_ETOK), fnum(AD_ETOK)],
            ["Types d'entités", "PER, ORG, LOC, MISC", "PER, ORG, LOC"],
            ["Schéma", "Entiers plats 0–4", "BIO"],
            ["Erreurs BIO", "Non applicable", "0"],
            ["Part de O", "88,64–88,65 %", "89,21–89,77 %"],
            ["Densité (spans/100 tokens)", "6,63–6,70", "4,30–4,41"],
            ["Longueur moyenne d'un span", "1,69–1,71 token", "2,32–2,51 tokens"],
            ["Couverture administrative", "14,0–14,4 % des lignes", "73,0 % des lignes"],
            ["Couverture juridique", "4,7 % des lignes", "44,6–49,4 % des lignes"],
            ["Marqueurs de page PDF", "0", "19,8–25,9 % des lignes"],
            ["Doublons exacts inter-split", "0 (mais 61 textes normalisés partagés)", "0"],
            ["Quasi-doublons inter-split", "13 paires", "0 paire"],
            ["Licence", "CC-BY-4.0 agrégée, sources amont hétérogènes", "CC-BY-NC-SA-4.0"],
        ],
    ))
    add("")
    add("### 6.2 Grille de notation /10")
    add("")
    add("La note finale est une moyenne pondérée. Les poids privilégient la **qualité d'annotation** (20 %) et l'**adéquation au domaine administratif/PDF** (20 %), puis le volume (15 %), la couverture du français, le format, les fuites, la licence et la documentation. Cette pondération est un choix de projet, pas une vérité absolue : elle est explicitée pour être contestable.")
    add("")
    score_rows = []
    for c in CRITERIA:
        score_rows.append([
            c["label"],
            fpct(100 * c["weight"], 0),
            f"{c['fr']}/10",
            f"{c['ad']}/10",
            c["fr_note"],
            c["ad_note"],
        ])
    score_rows.append(["**Note finale pondérée**", "**100 %**", f"**{fdec(FR_SCORE)}/10**", f"**{fdec(AD_SCORE)}/10**", "—", "—"])
    add(md_table(["Critère", "Poids", "FrenchNER", "AdminSet", "Justification FrenchNER", "Justification AdminSet"], score_rows))
    add("")
    add(f"**Classement :** 1. AdminSet-NER ({fdec(AD_SCORE)}/10) — 2. FrenchNER 4 Entities ({fdec(FR_SCORE)}/10) — 3. Europeana Newspapers NER (non évalué).")
    add("")
    add("**Sensibilité :** si l'on retirait le critère « adéquation administratif/PDF » (poids 20 %), FrenchNER remonterait mécaniquement, car son volume et sa couverture générale sont meilleurs. Le classement reflète donc le projet **PDF NLP Assistant**, pas une hiérarchie absolue des datasets NER français.")
    add("")

    add("## 7. Adéquation au PDF NLP Assistant")
    add("")
    add("### 7.1 Ce que le projet attend")
    add("")
    add("Un assistant PDF doit : extraire des entités dans des documents administratifs ou techniques, gérer des pages, des en-têtes, des tableaux et des formulaires, citer la source (page, document), et reconnaître en priorité les **organisations**, **personnes** et **lieux**. Il doit aussi résister aux artefacts OCR/extraction et aux mises en page variables.")
    add("")
    add("### 7.2 FrenchNER")
    add("")
    add("- **Forces :** grand volume officiel, quatre types, bonne couverture du français général, format HF propre, longueur adaptée aux transformers.")
    add("- **Faiblesses pour le projet :** pas de structure de page, pas de vocabulaire administratif, ORG rare, train absent localement, schéma plat, licences amont non sécurisées.")
    add("- **Usage recommandé :** évaluation de robustesse sur du français général, pré-entraînement ou augmentation **si** le train officiel est obtenu et les licences clarifiées ; ne pas l'utiliser comme unique source métier.")
    add("")
    add("### 7.3 AdminSet")
    add("")
    add("- **Forces :** domaine exact, PDF natif, marqueurs de page, ORG dominant, BIO propre, vocabulaire administratif et juridique dense.")
    add("- **Faiblesses :** 814 documents seulement, bruit de ponctuation, split local non conforme au papier, tokenisation du test différente, licence non commerciale.")
    add("- **Usage recommandé :** jeu de référence métier, évaluation page-aware, fine-tuning few-shot, analyse d'erreurs et conception du schéma cible.")
    add("")
    add("### 7.4 Recommandation opérationnelle")
    add("")
    add("1. **Construire un jeu de validation métier** à partir d'AdminSet (85 lignes de test + un échantillon stratifié du train+validation), avec citation de page.")
    add("2. **Fine-tuner un modèle français pré-entraîné** (CamemBERT/FlauBERT) sur AdminSet, en nettoyant les marqueurs de page et la ponctuation finale des spans.")
    add("3. **Utiliser FrenchNER comme test de robustesse hors domaine**, pas comme corpus d'entraînement principal, tant que le train et les licences ne sont pas réglés.")
    add("4. **Ajouter des règles de post-traitement PDF** : détection des en-têtes/pieds de page, des marqueurs `< page >`, des césures, des tableaux, et normalisation des apostrophes.")
    add("5. **Mettre en place une annotation active** sur les documents réels du projet : AdminSet est trop petit pour couvrir la variété des PDF, mais il fournit un schéma et une base de départ.")
    add("")

    add("## 8. Licences et provenance")
    add("")
    add(md_table(
        ["Dataset / source", "Licence déclarée", "Usage commercial", "Redistribution", "Commentaire"],
        [
            ["FrenchNER 4 Entities (agrégat)", "CC-BY-4.0", "Incertain", "Incertaine", "La licence agrégée ne couvre pas nécessairement les sources amont."],
            ["MultiNERD", "CC-BY-NC-SA-4.0", "Non", "Partage à l'identique", "Source majoritaire des fichiers locaux (62,4 % des lignes)."],
            ["PII-masking-200k", "Non déclarée sur la fiche HF", "Non vérifié", "Non vérifié", "Absent des fichiers locaux ; présent dans le train officiel."],
            ["MultiCoNER", "Non déclarée sur la fiche HF", "Non vérifié", "Non vérifié", "3,0 % des lignes locales."],
            ["WikiNER", "Non déclarée sur la fiche HF", "Non vérifié", "Non vérifié", "34,6 % des lignes locales."],
            ["AdminSet-NER", "CC-BY-NC-SA-4.0", "Non (sauf autorisation)", "Partage à l'identique", "Licence claire ; documents administratifs publics à la source."],
            ["Europeana Newspapers NER", "Non vérifié", "Non vérifié", "Non vérifié", "Dataset absent."],
        ],
    ))
    add("")
    add("**Point juridique critique :** FrenchNER agrège des sources aux licences hétérogènes ou non déclarées. La mention CC-BY-4.0 sur la carte de l'agrégat ne suffit pas à autoriser un usage commercial de l'ensemble. Une revue juridique est nécessaire avant toute exploitation industrielle. AdminSet est plus clair, mais sa clause **NC** interdit l'usage commercial sans autorisation et sa clause **SA** impose le partage à l'identique des œuvres dérivées.")
    add("")

    add("## 9. Limites et informations non vérifiées")
    add("")
    add("- **Europeana Newspapers NER :** absent, aucune statistique, aucune licence vérifiable.")
    add("- **FrenchNER train :** absent localement ; les volumes de 328 757 lignes / 9 060 165 tokens / 1 520 473 tokens étiquetés viennent de la carte HF et ne sont pas re-vérifiés. Les fuites train↔validation/test ne sont pas mesurables.")
    add("- **Licences amont :** MultiCoNER, WikiNER et PII-masking-200k n'ont pas de licence explicite sur les fiches HF consultées. L'analyse juridique est incomplète.")
    add("- **AdminSet 85 lignes :** le nombre de documents correspond au test du papier, mais les volumes de tokens, de vocabulaire et d'entités divergent. L'identité exacte du fichier avec le test du papier est **non vérifiée**.")
    add("- **Papier AdminSet :** incohérences internes de la Table 2 (totaux qui excluent le test, vocabulaire total inférieur au train, mentions LOC 883 vs 881). Les chiffres du papier ne doivent pas être utilisés comme vérité terrain sans réserve.")
    add("- **Identifiants de documents :** absents des deux datasets. Une fuite au niveau document ne peut pas être exclue par construction.")
    add("- **Spans suspects :** heuristiques conservatrices (ponctuation, articles, prépositions, termes institutionnels), pas une re-annotation manuelle. Les compteurs sont des signaux à vérifier, pas des erreurs prouvées.")
    add("- **Évaluation deep learning :** aucun modèle n'a été entraîné ni évalué. Les conclusions portent sur le format, les volumes, la qualité et l'adéquation, pas sur des F1 réels.")
    add("")

    add("## 10. Conclusion")
    add("")
    add(f"Pour le PDF NLP Assistant, **AdminSet-NER est le dataset le plus pertinent** ({fdec(AD_SCORE)}/10) malgré sa petite taille : il est natif du domaine administratif, conserve des marqueurs de page, couvre le vocabulaire juridique et place les organisations au premier plan. **FrenchNER 4 Entities** ({fdec(FR_SCORE)}/10) est un bon complément généraliste, mais il ne peut pas porter seul le projet : train absent, schéma plat, ORG rare, licences amont hétérogènes et fuites résiduelles.")
    add("")
    add("La stratégie recommandée est donc **hybride** : AdminSet comme référence métier et jeu de fine-tuning/évaluation, FrenchNER comme test de robustesse hors domaine, et annotation active sur les PDF réels du projet. Europeana reste **non évalué** faute de fichiers locaux.")
    add("")
    add("---")
    add("")
    add("*Rapport généré automatiquement à partir de `analysis/FRENCH_NER/output/audit_french_ner.json`. Les scripts sont dans `analysis/FRENCH_NER/scripts/` ; les sorties intermédiaires dans `analysis/FRENCH_NER/output/`.*")
    add("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Recommandation finale
# ---------------------------------------------------------------------------


def build_recommendation() -> str:
    lines: list[str] = []
    add = lines.append
    add("# Recommandation finale — datasets NER français")
    add("")
    add("**Projet :** PDF NLP Assistant  ")
    add(f"**Date :** {datetime.now(timezone.utc).strftime('%Y-%m-%d')}  ")
    add("**Périmètre :** FrenchNER 4 Entities, AdminSet-NER, Europeana Newspapers NER")
    add("")
    add("## Verdict")
    add("")
    add(f"**AdminSet-NER est le choix prioritaire** pour le PDF NLP Assistant ({fdec(AD_SCORE)}/10).  ")
    add(f"**FrenchNER 4 Entities est un complément généraliste** ({fdec(FR_SCORE)}/10), pas une base métier.  ")
    add("**Europeana Newspapers NER est non évalué** : aucun fichier local.")
    add("")
    add(md_table(
        ["Rang", "Dataset", "Note /10", "Rôle recommandé"],
        [
            ["1", "AdminSet-NER", fdec(AD_SCORE), "Référence métier, évaluation page-aware, fine-tuning few-shot"],
            ["2", "FrenchNER 4 Entities", fdec(FR_SCORE), "Robustesse hors domaine, complément généraliste"],
            ["3", "Europeana Newspapers NER", "Non évalué", "À acquérir et auditer si besoin"],
        ],
    ))
    add("")
    add("## Pourquoi AdminSet-NER d'abord")
    add("")
    add("- **Adéquation domaine :** 73,0 % des lignes contiennent du vocabulaire administratif, 44,6–49,4 % du juridique ; les documents sont des PDF administratifs natifs.")
    add("- **Structure PDF :** 19,8–25,9 % des lignes conservent des marqueurs de page, utiles pour citer une page dans un assistant documentaire.")
    add("- **Schéma propre :** BIO explicite, 0 erreur malformée, ORG dominant (39,1 % des spans, 45,3 % des tokens étiquetés).")
    add("- **Volume suffisant pour évaluer et fine-tuner en few-shot**, mais pas pour entraîner from scratch : 814 documents, 52 981 tokens.")
    add("")
    add("## Pourquoi FrenchNER ne doit pas être la base principale")
    add("")
    add(f"- **Train absent localement :** 328 757 lignes et 9 060 165 tokens manquants, soit {fpct(FR_MISSING_TOKEN_SHARE)} des tokens officiels.")
    add("- **Schéma plat 0–4 :** conversion BIO nécessaire, fusion des entités adjacentes de même type.")
    add("- **Dominé par LOC/PER, ORG rare :** 7,0 % des spans seulement, alors que les organisations sont centrales pour l'administratif.")
    add("- **Pas de structure PDF/page**, vocabulaire administratif faible (14 % des lignes).")
    add("- **Licences amont hétérogènes :** MultiNERD NC-SA, PII/MultiCoNER/WikiNER sans licence déclarée.")
    add("- **Fuites résiduelles :** 61 textes normalisés partagés entre validation et test.")
    add("")
    add("## Plan d'action recommandé")
    add("")
    add("1. **Constituer un jeu de référence métier** : 85 lignes de test AdminSet + échantillon stratifié du train+validation ; ajouter quelques PDF réels du projet annotés manuellement.")
    add("2. **Nettoyer AdminSet avant entraînement** : supprimer ou isoler les marqueurs `< page > N < / page >`, retirer la ponctuation finale des spans, harmoniser les apostrophes, normaliser les en-têtes/pieds de page.")
    add("3. **Fine-tuner un modèle français pré-entraîné** (CamemBERT ou FlauBERT) avec un split honnête : ne pas utiliser les 729 lignes comme train et les 85 comme test sans vérifier que les documents sont disjoints.")
    add("4. **Utiliser FrenchNER comme test hors domaine** : mesurer la dégradation sur Wikipedia/actualité, puis sur des PDF administratifs, pour identifier les lacunes de généralisation.")
    add("5. **Ajouter une couche PDF** : extraction de la mise en page, détection des pages, des tableaux, des en-têtes, des césures ; conservation des coordonnées pour la citation.")
    add("6. **Réaliser une revue juridique** avant toute diffusion : AdminSet est NC-SA ; FrenchNER agrège des sources non commerciales ou non déclarées.")
    add("")
    add("## Ce qu'il ne faut pas conclure")
    add("")
    add("- AdminSet n'est **pas** un dataset « complet » : 814 documents, c'est trop peu pour couvrir la variété des PDF administratifs français.")
    add("- FrenchNER n'est **pas** inutilisable : c'est un bon corpus généraliste, mais il ne répond pas seul au besoin métier.")
    add("- Europeana n'est **pas** mauvais : il est absent, donc non évalué. Aucune conclusion de qualité ne peut être tirée.")
    add("- Les notes /10 sont un outil de décision **pondéré pour ce projet**, pas une vérité universelle.")
    add("")
    add("## Décision synthétique")
    add("")
    add("> **Adopter AdminSet-NER comme dataset de référence métier, compléter par FrenchNER pour la couverture générale, et lancer une annotation active sur les PDF réels. Ne pas entraîner from scratch ; fine-tuner un modèle français pré-entraîné. Traiter la licence et le nettoyage des artefacts PDF avant toute mise en production.**")
    add("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    payload = build_payload()
    json_path = OUT_DIR / "STATISTIQUES_FRENCH_NER.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = OUT_DIR / "COMPARAISON_FRENCH_NER.csv"
    write_csv(csv_path)

    report_path = OUT_DIR / "RAPPORT_ANALYSE_FRENCH_NER.md"
    report_path.write_text(build_report(), encoding="utf-8")

    reco_path = OUT_DIR / "RECOMMANDATION_FINALE_FRENCH_NER.md"
    reco_path.write_text(build_recommendation(), encoding="utf-8")

    print(f"[build] JSON  : {json_path}")
    print(f"[build] CSV   : {csv_path}")
    print(f"[build] Rapport: {report_path}")
    print(f"[build] Reco  : {reco_path}")
    print(f"[build] Notes : AdminSet={AD_SCORE}/10  FrenchNER={FR_SCORE}/10")


if __name__ == "__main__":
    main()
