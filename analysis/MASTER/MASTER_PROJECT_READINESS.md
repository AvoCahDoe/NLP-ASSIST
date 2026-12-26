# MASTER_PROJECT_READINESS
## PDF NLP Assistant — le projet est-il prêt pour la phase « Model Selection & Architecture Design » ?

**Date :** 12/12/2026
**Verdict global : READY WITH LIMITATIONS**

---

## 1. Tableau de préparation

| Domaine | État des données | Problèmes | Prêt pour la phase suivante ? |
|---|---|---|---|
| 1. Sélection des modèles | POS, parsing, NER, ASR, summarization, traduction, embeddings couverts ; TTS et constituency absents | Pas de dataset TTS ni de constituency ; NER français hétérogène | READY WITH LIMITATIONS |
| 2. Architecture globale de l'application | Toutes les tâches NLP principales ont au moins un dataset (sauf TTS/constituency) | Pas d'OCR annoté, pas de layout supervisé | READY WITH LIMITATIONS |
| 3. Expériences classiques (règles, n-grams, HMM, CRF, TF-IDF) | UD, NER, classification, texte brut | Pas de splits officiels pour classification/embeddings | READY |
| 4. Expériences Machine Learning | Arabic News, Multilingual, UD, OpenNER | Labels auto-probables dans Multilingual | READY |
| 5. Expériences Deep Learning (CNN/RNN/LSTM/GRU/Seq2Seq/attention) | Texte et séquences disponibles dans toutes les langues cibles | Volume arabe/français plus faible ; GPU étudiant | READY WITH LIMITATIONS |
| 6. Expériences Transformers (BERT/GPT/T5) | Données de fine-tuning disponibles | **Poids pré-entraînés non fournis** : les datasets ne les contiennent pas | READY WITH LIMITATIONS |
| 7. Développement de l'application PDF | 81 473 PDF DocLayNet + 5 000 PDF GovDocs1 | Pas d'annotations de layout, pas d'OCR supervisé, langue non vérifiée | READY WITH LIMITATIONS |
| 8. Intégration du Speech | FLEURS 31,605 h + LibriSpeech 111,382 h + DVOICE 13,504 h | Pas de TTS ; DVOICE fuit ; arabe ASR = égyptien | READY WITH LIMITATIONS |
| 9. Évaluation scientifique | Splits officiels UD ; benchmarks FLORES/STS17 | Pas de splits officiels pour la classification, MIRACL, AdminSet, FrenchNER | READY WITH LIMITATIONS |

## 2. Réponse claire par question du projet

| Question | Réponse mesurée |
|---|---|
| Tous les datasets sont-ils adaptés ? | **Non.** XSum/CNN/XL-Sum/UD/MultiUN/FLORES/MIRACL/WikiMatrix/STS17/OpenNER/ANERCorp/AdminSet/FrenchNER/FLEURS/LibriSpeech/DVOICE/DocLayNet/GovDocs1 sont exploitables pour leurs tâches. Silent Witness, WikiANN, Tatoeba, arXiv, Arabic Summarization et Europeana sont absents. PubLayNet est vide. |
| Les trois langues sont-elles suffisamment couvertes ? | **Partiellement.** L'arabe et l'anglais sont bien couverts en POS/parsing/NER/embeddings/ASR ; le français est bien couvert en POS/parsing/NER/ASR mais faible en classification/embeddings et absent en summarization. |
| Les données permettent-elles toutes les expériences du programme ? | **Non, pas toutes.** 86 techniques évaluées : 63 COVERED, 11 PARTIALLY COVERED, 9 DATASET NOT REQUIRED, 2 NOT COVERED (Speech Synthesis, Constituency Parsing), 1 NEEDS VALIDATION (Pragmatics). |
| Quelles expériences peuvent être réalisées directement ? | POS, dependency parsing, NER (3 langues), classification TF-IDF/CNN (ar/fr partiel), embeddings (Word2Vec/GloVe/FastText sur texte brut), retrieval (MIRACL), similarité (STS17), summarization (en/ar), traduction (ar-en/ar-fr), ASR (FLEURS/LibriSpeech/DVOICE). |
| Quelles expériences nécessitent des modèles pré-entraînés ? | BERT, GPT, T5, et les Transformers en général : les datasets fournissent le texte mais **pas les poids**. Il faut des modèles pré-entraînés externes pour le fine-tuning. |
| Quelles expériences nécessitent des annotations ou données supplémentaires ? | TTS (données TTS), constituency parsing (treebank), layout analysis (annotations de catégories), OCR (paires image→texte), classification administrative (factures/contrats/formulaires), summarization française. |

## 3. Conditions pour passer à la phase suivante

1. **Décider des splits** pour les datasets qui n'en ont pas (classification, MIRACL, NER français) et les documenter.
2. **Re-splitter DVOICE** par clip de base avant toute évaluation.
3. **Fixer les licences** : vérifier les termes des datasets non UD ; UD English-EWT et French-GSD sont CC BY-SA 4.0.
4. **Choisir la stratégie des modèles pré-entraînés** : externe pour BERT/GPT/T5, from scratch seulement pour les petites expériences comparatives.
5. **Assumer les lacunes** : TTS et constituency ne seront pas des expériences d'entraînement avec les données actuelles ; ils peuvent rester des études théoriques ou des démonstrations avec modèles pré-entraînés.

## 4. Ce qui empêcherait un « READY » complet

- Aucun dataset de synthèse vocale.
- Aucun treebank de constituency.
- Aucune annotation de layout/document intelligence.
- Pas d'OCR annoté.
- Pas de français en summarization.
- Pas d'anglais natif en classification.
- MultiUN local incomplet.
- Fuite DVOICE.
