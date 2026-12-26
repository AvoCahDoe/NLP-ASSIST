# Phase 2 — Correction des bugs

**But :** corriger ce qui fausse les résultats, sans refaire l'architecture.

Tous les bugs ci-dessous ont été vus dans le code actuel, sauf mention contraire.

## 2.1 Sentiment RNN / LSTM / GRU (priorité 1)

Fichier : `src/pdf_nlp_assistant/services/rnn_sentiment_service.py`

**Bug A — les mots sont mal encodés.** `keras.datasets.imdb.load_data()` décale les index de 3 : 0 = padding, 1 = début, 2 = mot inconnu, puis index + 3. La fonction `_encode_text` utilise l'index brut. Le modèle reçoit donc d'autres mots que ceux du texte.

- [ ] Ajouter le décalage de 3, commencer par 1, utiliser 2 pour les mots inconnus ou hors du vocabulaire de 10 000.
- [ ] Séparer la ponctuation : aujourd'hui « great! » est un mot inconnu.
- [ ] Test : prendre une critique IMDB déjà encodée, la décoder en texte, la réencoder, et retrouver les mêmes index.

**Bug B — scores contradictoires.** Le commentaire du service annonce environ 85 % (LSTM, GRU) et 71 % (SimpleRNN). `configs/models.yaml` annonce 56,11 %, 50,61 % et 50,07 %. Sur deux classes équilibrées, 50 % équivaut au hasard : ces modèles n'ont presque rien appris.

- [ ] Cause probable, à vérifier : padding à la fin (`post`) sans masque. Le réseau lit beaucoup de zéros après le texte et oublie le début.
- [ ] Réentraîner avec `mask_zero=True` ou `padding="pre"`. **Demander l'accord avant.** Les checkpoints sont de toute façon absents de cette machine.
- [ ] Remplacer les chiffres contradictoires par les scores mesurés.

Garder l'ancien résultat : expliquer pourquoi le modèle était à 50 % est un très bon point pour l'oral.

**Nettoyage.** Trois classes presque identiques pour LSTM, GRU et SimpleRNN : une seule suffit. Le fichier `adapters/rnn_sentiment_adapter.py` cité dans le prompt n'existe pas dans cette version.

## 2.2 Classification

Fichier : `src/pdf_nlp_assistant/modules/m06_classification/classifier.py`

- [ ] **Fuite de données :** garder le texte original et sa traduction dans le même groupe avec `GroupShuffleSplit` (ou `StratifiedGroupKFold`). Comparer le score avant et après.
- [ ] **Mauvaises métriques affichées :** les évaluations sont rangées par tâche et non par (tâche, modèle). Une prédiction Naive Bayes peut donc afficher les scores du SVM. Utiliser la clé (tâche, modèle).
- [ ] Changer la version des fichiers sauvegardés (`_v3` → `_v4`) pour ne pas recharger les anciens.

## 2.3 Tests qui échouent

Relevé avec Python 3.11, sans datasets ni modèles : **280 réussis, 33 échoués**.

| Groupe | Cause | Action |
|---|---|---|
| `test_license_gate.py` (2 tests) | Le comportement ne correspond plus au test | Comparer le code et le test, corriger celui qui a tort |
| `test_model_manager.py` (1 test) | L'erreur attendue sans GPU n'est pas levée | Idem |
| NER, POS, parsing, classification, Word2Vec, parole | Surtout données, modèles ou bibliothèques absents | Relancer après les phases 0 et 1 |
| Interface OCR et PyMuPDF (2 tests) | Cause non vérifiée | À examiner |

- [ ] Refaire ce relevé avec Python 3.12 et les datasets installés, avant toute correction.
- [ ] Un test qui dépend d'un fichier absent doit être ignoré avec un message (`pytest.skip`), pas échouer.
- [ ] Ne jamais modifier un test juste pour qu'il passe.

## 2.4 Statut des modèles

`configs/models.yaml` indique `available` pour des modèles absents du disque. Trois statuts suffisent :

| Statut | Sens |
|---|---|
| `ABSENT` | Poids ou bibliothèque manquants |
| `PRESENT` | Fichiers trouvés, pas encore testés |
| `VERIFIE` | Chargé et une vraie prédiction a réussi |

- [ ] Calculer le statut au lancement au lieu de le lire dans le YAML.
- [ ] Utiliser la même fonction dans l'API et dans Streamlit.

## Terminé quand

- [ ] L'encodage IMDB est testé et une critique clairement positive est bien classée.
- [ ] Les trois tests de licence et de GPU sont expliqués et corrigés.
- [ ] Chaque score affiché vient d'une mesure.
