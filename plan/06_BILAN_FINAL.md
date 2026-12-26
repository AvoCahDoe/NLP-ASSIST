# Phase 6 — Bilan final

**But :** un rendu clair, facile à lancer et facile à défendre à l'oral.

## 6.1 Trois documents au lieu de dix

| Document | Contenu |
|---|---|
| `README.md` | Installation, lancement, structure, où placer les données |
| `docs/DATASETS.md` | Description des datasets, découpages, pourquoi aucune fusion |
| `docs/RAPPORT.md` | Notions couvertes, bugs corrigés, scores, limites |

`docs/RAPPORT.md` remplace les rapports d'audit, de modèles, d'intégration, de tests et de bugs du prompt. Si le prof exige des fichiers séparés, le découper à la fin.

Plan du rapport :
1. Sujet et lien avec le cours
2. Tableau de couverture : notion → fichier → onglet
3. Bugs trouvés et corrigés, avec avant / après
4. Tableau des scores
5. Ce qui ne marche pas ou reste limité
6. Ce qui a été ajouté en plus du cours

## 6.2 Vérifications

- [ ] Installation complète sur un autre ordinateur en suivant seulement le README.
- [ ] Aucun chemin absolu personnel dans `src/`, `configs/` et `scripts/`.
- [ ] Aucun dataset, poids, environnement virtuel ou fichier personnel dans Git.
- [ ] Chaque modèle présenté a le statut `VERIFIE`.
- [ ] `STARTUP_INSTRUCTIONS.md` est supprimé dans cette version : le garder ainsi et tout mettre dans le README.

## 6.3 Sécurité : le minimum

- [ ] L'API écoute seulement sur `127.0.0.1`.
- [ ] Limite de taille sur les fichiers importés (vérifier qu'elle est active).
- [ ] Pas de trace d'erreur Python montrée à l'utilisateur.
- [ ] Ne charger que nos propres fichiers `.pt` et `.joblib`, car ils peuvent exécuter du code.

Pas d'authentification : application locale. L'indiquer dans les limites.

## 6.4 Préparer l'oral

- [ ] Une démonstration courte avec un seul PDF : chapitre 2 → 3 → 4.
- [ ] Tester la démonstration sans connexion internet.
- [ ] Savoir répondre aux six questions de révision du chapitre 4, par exemple :
  - Pourquoi la largeur d'un filtre CNN est-elle égale à la dimension des embeddings ?
  - Pourquoi ajouter un CRF après un Bi-LSTM ?
- [ ] Savoir raconter le bug IMDB : symptôme, cause, correction, nouveau score.

## Terminé quand

- [ ] Une personne extérieure au groupe peut installer et lancer le projet.
- [ ] Les trois documents sont à jour et ne contiennent que des résultats mesurés.
