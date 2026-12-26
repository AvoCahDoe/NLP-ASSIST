# MODEL_BENCHMARK_COMPARISON
## PDF NLP Assistant — résultats publiés et comparaisons vérifiables

**Date :** 12/12/2026
**Règle :** seuls des chiffres publiés sur les cartes modèles ou dans des articles officiels sont repris. Ils sont **publiés, non mesurés localement**. Aucun benchmark n'a été exécuté (interdit dans cette phase).

---

## 1. Ce qui est vérifié

| Modèle | Benchmark | Score publié | Source | Interprétation |
|---|---|---|---|---|
| Helsinki-NLP/opus-mt-ar-fr | Tatoeba.ar.fr (ar→fr) | **BLEU 43,5 ; chrF 0,602** | Carte modèle HF | Petit modèle spécialisé ar→fr ; bon score sur un test de phrases courtes et faciles ; ne mesure pas les documents longs |
| MMS (poids) vs Whisper | WER (%) sur des langues multilingues | **Arabe : Whisper medium 20,4 ; Whisper large-v2 16,0 ; MMS L-1107+LM 23,4 ; MMS L-61+LM 19,6** | Article MMS, arXiv:2305.13516, tableau C | Sur l'arabe, Whisper large-v2 est meilleur que MMS dans ce tableau ; à contexte égal |
| MMS (poids) vs Whisper | WER (%) | **Français : Whisper medium 8,7 ; Whisper large-v2 8,3 ; MMS L-61+LM 13,7 ; MMS L-1107+LM 15,4** | Même source | Whisper est meilleur en français dans ce tableau |
| paraphrase-multilingual-MiniLM-L12-v2 | MTEB-French (moyenne) | **0,60** | Rapport arXiv:2405.20468 (tableau D.2) | Performance multilingue moyenne, petite taille (118 M) |

**Avertissement :** ces chiffres proviennent de tests différents (phrases courtes pour OPUS-MT, audio de domaines variés pour MMS) et **ne sont pas directement comparables entre eux**.

## 2. Ce qui n'est PAS vérifié

| Modèle | Pourquoi |
|---|---|
| BART-large-CNN | Aucun score ROUGE chiffré confirmé dans la recherche de cette phase. Carte modèle à consulter. **Non vérifié.** |
| mT5-small / mT5-base | Scores de résumé arabe Non vérifiés. |
| mBART-50 M2M | Scores BLEU multi-directions Non vérifiés. |
| NLLB-600M | Scores publiés dans l'article NLLB, non récupérés ici → **Non vérifié**. |
| bge-m3 / e5-large / LaBSE | Scores MTEB/MIRACL non récupérés → **Non vérifié**. |
| XLM-R-base NER | Scores dans les articles XLM-R, non récupérés → **Non vérifié**. |
| CAMeLBERT / AraBERT / CamemBERT | Scores NER/classification non récupérés → **Non vérifié**. |
| Whisper-small | WER exact par langue non vérifié dans cette étude. |
| XTTS-v2, MMS-TTS, SpeechT5 | MOS et intelligibilité Non vérifiés. |
| LayoutLMv3 / Table Transformer | mAP/F1 publiés non récupérés → **Non vérifié**. |

## 3. Pourquoi ne pas classer les modèles sur ces chiffres

1. Les benchmarks disponibles ici sont **hétérogènes** : WER audio, BLEU traduction, MTEB embeddings.
2. Aucun ne porte sur les mêmes données que celles du projet (PDF administratifs, arabe MSA, français juridique).
3. Un score publié sur FLEURS ou Tatoeba ne garantit pas la performance sur les documents PDF de l'utilisateur.
4. Les scores non vérifiés ne doivent pas être inventés ni extrapolés.

## 4. Ce qu'il faudra mesurer plus tard (hors de cette phase)

| Tâche | Métrique | Sur quelles données |
|---|---|---|
| Summarization | ROUGE-1/2/L, BERTScore, faithfulness (NLI) | XSum test, XL-Sum test |
| Translation | BLEU, chrF++, COMET | FLORES devtest, MultiUN test interne |
| NER | P/R/F1 entité, macro-F1 | OpenNER test, AdminSet, ANERCorp |
| Classification | Accuracy, macro-F1, matrice de confusion | Splits à construire |
| Embeddings | Recall@K, MRR, nDCG@K, Spearman/Pearson | STS17 ; paires MIRACL |
| POS | Token accuracy, UPOS/XPOS accuracy, macro-F1 | UD test |
| Parsing | UAS, LAS, root accuracy, invalid tree rate | UD test |
| ASR | WER, CER, RTF | FLEURS, LibriSpeech, DVOICE |
| TTS | MOS, intelligibilité, similarité de locuteur | Démonstration subjective |

## 5. Règle de comparaison

Lorsque plusieurs scores existeront, il faudra toujours préciser : même dataset de test, même prétraitement, même métrique, même langue. Sinon, les scores seront marqués « non comparables ».
