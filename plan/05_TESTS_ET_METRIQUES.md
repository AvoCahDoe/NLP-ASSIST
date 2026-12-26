# Phase 5 — Tests et métriques

**But :** prouver que les résultats sont justes, avec peu de tests mais utiles.

## 5.1 Tests automatiques

Les exemples du cours donnent des réponses connues : ce sont les meilleurs tests.

| Test | Résultat attendu |
|---|---|
| Bag-of-Words, corpus des 5 phrases | Matrice calculée à la main |
| N-grams, « Le chat mange une souris » | 4 bigrammes, 3 trigrammes |
| TF, « Le chat dort. Le chat mange. Le chien dort. » | « le » : 3/9 |
| IDF, 3 documents (log base 10) | 0,176 et 0,477 |
| CBOW, exemple numérique du cours | u = [0,015 ; 0,010 ; 0,040] |
| Co-occurrences GloVe, « Un réseau neuronal... » | Matrice du cours |
| Cosinus | 1 pour deux vecteurs identiques, 0 pour deux vecteurs orthogonaux |
| BIO | `O I-LOC` refusé, `O B-LOC I-LOC` accepté |
| Encodage IMDB | Décoder puis réencoder redonne les mêmes index |

Pour GloVe, le code du cours pondère par 1/distance alors que son exemple compte 1 par co-occurrence. Prévoir une option et tester la version de l'exemple.

- [ ] Garder les tests existants et les relancer après chaque phase.
- [ ] Lancer les groupes de tests en parallèle : la suite complète prend presque 3 minutes d'un seul bloc.
- [ ] Marquer les tests qui demandent un modèle, pour pouvoir les lancer à part.

## 5.2 Métriques

| Tâche | Métriques |
|---|---|
| Classification, SPAM | Accuracy, précision, rappel, F1, matrice de confusion |
| Sentiment (4 modèles) | Accuracy, F1, durée d'entraînement |
| NER | Précision, rappel, F1 **par entité**, pas par mot |
| Seq2Seq, génération | Exemples commentés. BLEU facultatif pour Seq2Seq |
| Word2Vec, GloVe, FastText | Voisins les plus proches, commentés |

Pour le SPAM, regarder surtout le F1 et la matrice de confusion : si les classes sont déséquilibrées, l'accuracy seule est trompeuse.

## 5.3 Fuite de données

- [ ] Aucun texte commun entre train et test.
- [ ] Vocabulaire et TF-IDF appris sur le train uniquement (`Pipeline` scikit-learn, déjà le cas pour la classification).
- [ ] Le test n'est utilisé qu'une fois, à la fin. Les réglages se font sur la validation.
- [ ] Bonus : comparer hold-out et Stratified K-Fold (k = 5) sur le SPAM, avec moyenne et écart-type.

## 5.4 Essai réel

Avec trois PDF (français, anglais, arabe), parcourir tous les onglets et noter ce qui ne va pas. Vérifier en particulier l'ordre des mots en arabe.

## Terminé quand

- [ ] Les tests du tableau 5.1 passent.
- [ ] Aucun test en échec sans explication ; les tests ignorés affichent leur raison.
- [ ] Tous les scores du rapport peuvent être recalculés avec une commande et une seed.
