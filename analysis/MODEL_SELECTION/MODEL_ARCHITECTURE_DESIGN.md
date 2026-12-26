# MODEL_ARCHITECTURE_DESIGN
## PDF NLP Assistant — architecture logique proposée

**Date :** 12/12/2026
**Portée :** conception logique uniquement. Aucune implémentation, aucun entraînement.

---

## 1. Vue d'ensemble

```
PDF Upload
   ↓
[1] PDF Extraction / OCR
   ↓
[2] Text Cleaning & Preprocessing
   ↓
[3] Language Detection
   ↓
[4] Task Router
   ↓
[5] NLP Modules
   ├─ Summarization
   ├─ Translation
   ├─ NER
   ├─ Classification
   ├─ Embeddings / Semantic Search
   ├─ POS Tagging
   └─ Dependency Parsing
   ↓
[6] Speech Integration (ASR en entrée, TTS en sortie optionnelle)
   ↓
[7] Results & PDF Export
```

---

## 2. Modules, modèles et interfaces

### [1] PDF Extraction / OCR
| Élément | Choix |
|---|---|
| Extraction texte | **pypdf** (BSD probable) par défaut ; **pdfplumber** pour tables ; **PyMuPDF** seulement si AGPL accepté |
| OCR | **Tesseract** (Apache-2.0, ar/fr/en vérifiés) ; **PaddleOCR** en option (arabe partiel vérifié) |
| Structure | **Docling** (MIT) pour la lecture d'ordre, tables et formats ; **Table Transformer** (MIT) pour les tables |
| Entrée | Chemin PDF, options `{ocr: auto\|always\|never, lang_hint: ar\|fr\|en, max_pages}` |
| Sortie | JSON normalisé : `{doc_id, pages:[{page_no, width, height, blocks:[{type, bbox, text}], tables:[...], images:[...]}], text_full, metadata}` |
| Erreurs | PDF chiffré → signaler et ignorer la page ; page sans texte → OCR ; fichier corrompu → erreur contrôlée avec code |

### [2] Text Cleaning & Preprocessing
- Normalisation Unicode (NFC), espaces, caractères de contrôle ; suppression U+FFFD signalée.
- Normalisation arabe : alef/hamza, tatweel, diacritiques (option), digits arabes.
- Français : espaces insécables, apostrophes.
- Sortie : texte normalisé + traces des transformations appliquées.

### [3] Language Detection
- Détection par script Unicode d'abord (arabe/latin), puis modèle de langue (fastText lid.176 ou lingua).
- **Aucun modèle de détection de langue n'est présent sur disque → Non vérifié.**
- Darija : script arabe, donc impossible à distinguer de l'arabe par script seul ; nécessite un modèle dédié ou une heuristique lexicale (Non vérifié).
- Sortie : `{lang: ar\|fr\|en\|ary, confidence, script}`.

### [4] Task Router
- Routage par requête utilisateur ou par défaut : toutes les tâches d'analyse.
- Si `lang=ary` → modules speech/lexique darija ; si `ar` → CAMeLBERT/UD PADT ; `fr` → CamemBERT/GSD ; `en` → EWT.
- Le routeur doit permettre de remplacer un modèle par un autre (interface commune).

### [5] NLP Modules
| Module | Modèle de production proposé | Entrée | Sortie |
|---|---|---|---|
| Summarization | BART-CNN (en), mT5-base fine-tuné (ar) | texte | résumé + ratio |
| Translation | mBART-50 (permissif) ; NLLB-600M en comparaison | texte + `src_lang`/`tgt_lang` | texte traduit |
| NER | XLM-R-base (multilingue) ; CAMeLBERT/CamemBERT par langue en alternative | texte | liste `{start, end, label, text}` |
| Classification | XLM-R-base (document type/domain) ; SVM linéaire sur CPU | texte | labels + scores |
| Embeddings / Search | bge-m3 (GPU) ; MiniLM (CPU) | passages | vecteurs 1024/384 + index + top-k |
| POS Tagging | Stanza | phrase | liste `(token, UPOS, XPOS, FEATS)` |
| Dependency Parsing | Stanza | phrase | `(token, head, deprel)` + UAS interne |

### [6] Speech Integration
- Entrée : commande vocale → **Whisper-small** → texte → router.
- Sortie : **XTTS-v2** (démonstration non commerciale) ou **MMS-TTS** (non commercial) → audio.
- **Pas de modèle TTS entraîné sur nos données** ; ASR ≠ TTS.
- Darija : **MMS ASR ou Whisper** avec support darija **Non vérifié**.

### [7] Results & PDF Export
- Rapport HTML/Markdown → PDF via pypdf/ReportLab (Non vérifié) ou impression.
- Chaque module renvoie un bloc JSON identifié, horodaté, avec le nom du modèle et sa version.

---

## 3. Contrats d'interface (schéma commun)

```json
{
  "doc_id": "string",
  "language": "ar|fr|en|ary",
  "module": "ner|pos|parsing|classification|summary|translation|embeddings|asr|tts",
  "model": {"name": "string", "version": "string", "license": "string"},
  "input_ref": "page/paragraph id",
  "output": {},
  "warnings": ["..."],
  "latency_ms": 0
}
```

Chaque module est un adaptateur derrière la même interface (`analyze(input) -> output`) pour permettre le remplacement et la comparaison des modèles.

---

## 4. Gestion des erreurs

| Cas | Traitement |
|---|---|
| PDF chiffré / corrompu | Message clair, passage au fichier suivant |
| Page scannée sans texte | OCR automatique |
| Langue non détectée | Repli `en` + avertissement |
| Texte trop long | Chunking (section 5) |
| Modèle indisponible (poids absents) | Désactivation du module + avertissement |
| OOM | Réduction du batch, quantization, repli CPU |
| Caractères U+FFFD | Signalés dans `warnings` |

## 5. Gestion des documents longs

- Découpage par pages puis par paragraphes.
- Chevauchement de 10-20 % entre chunks pour le NER et le POS.
- Résumé hiérarchique : résumé par section → résumé final.
- Embeddings : index par chunk, recherche top-k avec agrégation par document.
- Limite de contexte : BART ~1 024 tokens, mT5 ~512-1 024, bge-m3 8 192 (vérifié), Whisper 30 s par fenêtre.

## 6. Gestion multilingue

- Un code langue canonique interne : `ar`, `ary`, `fr`, `en`.
- Correspondances : NLLB `arb_Arab/ary_Arab/fra_Latn/eng_Latn` ; mBART `ar_AR/fr_XX/en_XX`.
- Ne jamais confondre arabe MSA, arabe égyptien et darija.
- FLEURS `ar_eg` = arabe égyptien, pas MSA ni darija.

## 7. Contraintes mémoire

- Machine actuelle : 15,81 Go RAM, CPU seulement.
- Un seul grand modèle chargé à la fois ; déchargement explicite.
- Modèles ≤ 600 M en fp32 pour l'inférence CPU.
- Quantification int8 en CPU si nécessaire (Non vérifié).
- fp16 seulement sur GPU (T4).

## 8. Fonctionnement CPU / GPU

| Mode | Modèles chargés | Usage |
|---|---|---|
| CPU local | sklearn, petits modèles académiques, MiniLM, Stanza, Whisper-small (lent) | Développement, expériences classiques |
| GPU Colab | XLM-R, mT5, bge-m3, Whisper-small/medium, NLLB/mBART | Fine-tuning et inférence rapide |
| Détection automatique | `torch.cuda.is_available()` | L'application choisit CPU par défaut, GPU si présent |

## 9. Modularité et remplacement des modèles

- Registre de modèles (`registry.json`) : nom, tâche, langue, licence, dimensions, chemin des poids.
- Deux implémentations par module au minimum (baseline académique + modèle pré-entraîné).
- Évaluation comparative via un banc d'essai interne (à créer plus tard).

## 10. Ce qui n'est pas implémenté dans cette phase

Aucun code d'application, aucun pipeline exécutable, aucun poids téléchargé. Cette conception sera implémentée après validation de la matrice de modèles.
